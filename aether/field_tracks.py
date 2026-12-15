"""Causal multi-object tracks for crossing review, in camera-stabilized coordinates."""
from collections import deque
from dataclasses import dataclass
import math
import cv2
import numpy as np

from .engine import Detection, Track, match, overlap
from .field_site import project_many


def role(label):
    if label == 0:
        return "person"
    return "cycle" if label in (1, 3) else "vehicle"


def consolidate(raw):
    """Merge conflicting COCO labels for one vehicle. Preserve people and their bikes."""
    if len(raw) < 2:
        return raw
    ordered = sorted(raw, key=lambda d: -d[5])
    boxes = [(x, y, r-x, b-y) for _, x, y, r, b, *_ in ordered]
    duplicates = np.triu(overlap(boxes,boxes) >= .67, k=1)
    ignored = set()
    for i, j in zip(*np.nonzero(duplicates)):
        if i not in ignored and role(ordered[i][0]) == role(ordered[j][0]):
            ignored.add(j)
    return [d for i, d in enumerate(ordered) if i not in ignored]


def on_bike(person, bikes):
    """Distinguish an overlapping seated rider from a neighbouring walker."""
    a, b, c, d = person
    w, h = c-a, d-b
    for x, y, u, v in bikes:
        width = min(c, u)-max(a, x)
        side = abs((a+c-x-u)/2) / max(1., u-x)
        if (width > .48*w and side < .48 and y-.18*h < d < v+.16*h
                and b < (y+v)/2 and .34 < h/(v-y) < 2.6 and d-y > .10*h):
            return True
    return False


def smooth(history):
    """Weighted straight-line fit over recent measured positions only."""
    n = len(history)
    t0, p = history[-1][:2]
    if n < 3 or t0-history[0][0] < .11:
        return p, np.array([0., 0.]), 1.
    sw = sx = sxx = sy = syy = sxy = sxz = sz = szz = 0.
    for t, (x, y), score in history:
        dt = t-t0
        w = (.4+score)*math.exp(1.7*dt)
        sw += w
        sx += w*dt
        sxx += w*dt*dt
        sy += w*x
        sxy += w*x*dt
        syy += w*x*x
        sz += w*y
        sxz += w*y*dt
        szz += w*y*y
    den = max(sw*sxx-sx*sx, 1.e-9)
    vx = (sw*sxy-sx*sy)/den
    vy = (sw*sxz-sx*sz)/den
    x = (sy-sx*vx)/sw
    y = (sz-sx*vy)/sw
    error = max(0., (syy+szz-x*sy-y*sz-vx*sxy-vy*sxz)/sw)
    return np.array([x, y]), np.array([vx, vy]), math.sqrt(error)


@dataclass
class State:
    id: int
    label: int
    box: tuple
    score: float
    poly: list
    pos: np.ndarray
    vel: np.ndarray
    span: float
    residual: float
    observed: int
    age: float
    inside: bool
    rider: bool
    length: float | None = None
    heading: tuple | None = None

    @property
    def category(self):
        return "rider" if self.rider else role(self.label)

    @property
    def speed(self):
        return math.hypot(*self.vel)

    def record(self):
        return dict(id=self.id, label=self.label, kind=self.category, box=self.box,
                    score=self.score, mask=self.poly, road=self.pos.round(5).tolist(),
                    velocity=self.vel.round(5).tolist(), width=round(self.span, 5),
                    fit=round(self.residual, 5), age=round(self.age, 3),
                    observed=self.observed, inside=self.inside)


class Identity(Track):
    def __init__(self, identifier, detection):
        super().__init__(identifier, detection)
        self.history = deque()
        self.riding = deque()
        self.last = -1.
        self.last_ride = -1.
        self.rider_since = -1.

    def measure(self, t, point, score, riding):
        if self.last >= 0 and t-self.last > .20:
            self.history.clear()
            self.riding.clear()
            self.last_ride = -1.
            self.rider_since = -1.
        self.last = t
        self.history.append((t, point, score))
        self.riding.append((t, int(riding)))
        while t-self.history[0][0] > .58:
            self.history.popleft()
        while t-self.riding[0][0] > .42:
            self.riding.popleft()
        evidence = sum(v for _, v in self.riding)
        ride = evidence >= .42*len(self.riding)
        if ride:
            if self.rider_since < 0:
                self.rider_since = t
            if evidence >= 3 and t-self.rider_since >= .15:
                self.last_ride = t
        else:
            self.rider_since = -1.
        return (*smooth(self.history), ride or (self.last_ride >= 0 and t-self.last_ride <= .8),
                t-self.history[0][0])


class CameraTracks:
    def __init__(self, site, start_score=.39, depth_factor=1., max_gap=.20):
        if not 0 < start_score <= 1 or not .05 <= max_gap <= .50:
            raise ValueError("Invalid tracking threshold or gap")
        self.active = []
        self.next_id = 1
        self.start_score = start_score
        self.max_gap = max_gap
        self.last_time = None
        self.shape = site.shape
        self.ground = site.projection(depth_factor)
        self.area = site.area()

    def update(self, t, raw, registration):
        if not math.isfinite(t) or self.last_time is not None and t <= self.last_time:
            raise ValueError("Camera time must increase")
        if self.last_time is not None and t-self.last_time > .25 or registration is None:
            self.active = []
        self.last_time = t
        if registration is None:
            return []
        matrix = np.asarray(registration, dtype=float)
        if matrix.shape != (3, 3) or not np.isfinite(matrix).all():
            raise ValueError("Invalid image transformation")
        self.active = [a for a in self.active if t-a.last <= self.max_gap+1e-7]
        for item in self.active:
            item.predict()
        if not raw:
            self.active = [a for a in self.active if t-a.last <= self.max_gap+1e-7]
            return []
        raw = consolidate(raw)
        # Preserve detected size while compensating slight camera motion at the box centre.
        boxes = np.array([v[1:5] for v in raw], dtype=float)
        centers = (boxes[:, :2]+boxes[:, 2:])*.5
        wh = boxes[:, 2:]-boxes[:, :2]
        stable = project_many(matrix, centers)
        detection = [Detection(role(k), tuple([*(xy-size*.5), *size]), p)
                     for (k, *_, p, poly), xy, size in zip(raw, stable, wh)]
        strong = [i for i, d in enumerate(detection) if d.score >= self.start_score]
        weak = [i for i, d in enumerate(detection) if d.score < self.start_score]
        remaining = self.active[:]
        mapping = {}
        for ids, low in ((strong, False), (weak, True)):
            candidates = [detection[i] for i in ids]
            pairs = match(remaining, candidates, weak=low)
            for i, j in pairs:
                remaining[i].correct(candidates[j])
                mapping[ids[j]] = remaining[i]
            remaining = [item for item in remaining if item.gap > 0]
        for i in strong:
            if i in mapping:
                continue
            track = Identity(self.next_id, detection[i])
            self.next_id += 1
            self.active.append(track)
            mapping[i] = track
        self.active = [item for item in self.active if item.gap == 0
                       or (item.observations >= 2 and t-item.last <= self.max_gap+1e-7)]
        bikes = [boxes[i] for i, row in enumerate(raw)
                 if row[0] in (1, 3) and row[5] >= .25]
        # The road anchor is an estimate. A vehicle centre sits above its tyre contact patch.
        feet = centers.copy()
        feet[:, 1] += wh[:, 1]*np.array([.47 if row[0] == 0 else .32 if row[0] in (1, 3)
                                          else .255 for row in raw])
        world = self.ground @ matrix
        loc = project_many(world, feet)
        extent = project_many(world, feet+wh*[.5, 0])
        spans = np.linalg.norm(extent-loc, axis=1)*2
        pixels = project_many(matrix, feet)
        results = []
        for ix, item in mapping.items():
            k, a, b, c, d, prob, poly = raw[ix]
            close = cv2.pointPolygonTest(self.area, tuple(pixels[ix]), False) >= 0
            riding = k == 0 and on_bike(boxes[ix], bikes)
            pos, vel, error, ride, age = item.measure(t, loc[ix], prob, riding)
            if (not np.isfinite(loc[ix]).all() or max(abs(pos)) > 10
                    or not np.isfinite(spans[ix])):
                continue
            width = (.062 if k == 0 else
                     min(.12, max(.055, spans[ix]*.72)) if k in (1, 3) else
                     min(.30 if k in (5, 7) else .225, max(.105, spans[ix]*.76)))
            results.append(State(item.id, int(k), (a, b, c, d), float(prob), poly, pos, vel,
                                 float(width), error, item.observations, age, bool(close), bool(ride)))
        return results
