"""Sparse region selection, box association, motion filtering and proximity graphs."""
from collections import defaultdict
from dataclasses import dataclass
from math import hypot

import numpy as np
from scipy.optimize import linear_sum_assignment


def rectangles(boxes):
    return np.asarray(boxes, dtype=float).reshape(-1, 4)


def overlap(first, second, *, coverage=False):
    a, b = rectangles(first), rectangles(second)
    lower = np.maximum(a[:, None, :2], b[None, :, :2])
    upper = np.minimum((a[:, :2]+a[:, 2:])[:, None], (b[:, :2]+b[:, 2:])[None])
    inter = np.maximum(0, upper-lower).prod(axis=-1)
    area = a[:, 2:].prod(axis=1)[:, None]
    denominator = area if coverage else area + b[:, 2:].prod(axis=1)[None] - inter
    return inter / np.maximum(denominator, 1e-9)


@dataclass(frozen=True)
class Detection:
    kind: int
    box: tuple
    score: float


def fuse(detections, threshold=0.48):
    """Cluster duplicates by class and confidence-weight their coordinates."""
    merged = []
    by_class = defaultdict(list)
    for d in detections:
        by_class[d.kind].append(d)
    for kind, entries in by_class.items():
        if len(entries) == 1:
            merged.extend(entries)
            continue
        scores = np.array([d.score for d in entries])
        boxes = rectangles([d.box for d in entries])
        order = np.argsort(-scores, kind="stable")
        while order.size:
            first = order[0]
            if order.size == 1:
                merged.append(entries[first])
                break
            keep = overlap(boxes[first:first+1], boxes[order])[0] >= threshold
            keep[0] = True
            group = order[keep]
            if len(group) > 1:
                box = np.average(boxes[group], axis=0, weights=scores[group] ** 2)
                merged.append(Detection(kind, tuple(box), float(scores[first])))
            else:
                merged.append(entries[first])
            order = order[~keep]
    return merged


class Grid:
    cols, rows = 3, 2

    def __init__(self, width, height):
        self.width, self.height = width, height
        self.tiles = []
        self.crops = []
        dx, dy = width / self.cols, height / self.rows
        for row in range(self.rows):
            for col in range(self.cols):
                x, y = round(col*dx), round(row*dy)
                a, b = round((col+1)*dx), round((row+1)*dy)
                self.tiles.append((x, y, a, b))
                self.crops.append((max(0, x-round(dx*.12)), max(0, y-round(dy*.12)),
                                   min(width, a+round(dx*.12)), min(height, b+round(dy*.12))))

    def cell(self, x, y):
        col = min(self.cols-1, max(0, int(x*self.cols/self.width)))
        row = min(self.rows-1, max(0, int(y*self.rows/self.height)))
        return row*self.cols + col


@dataclass(frozen=True)
class Scan:
    global_pass: bool
    cells: tuple
    scores: tuple
    ages: tuple = ()
    components: tuple = ()
    reasons: tuple = ()

    @property
    def calls(self):
        return len(self.cells) + int(self.global_pass)


MODES = ("full", "fixed", "rotating", "adaptive")


class Scheduler:
    def __init__(self, grid, mode, budget=2, refresh=10):
        if mode not in MODES or not 1 <= budget <= len(grid.tiles) or refresh < 1:
            raise ValueError("Invalid scheduler configuration")
        self.mode, self.grid, self.budget, self.refresh = mode, grid, budget, refresh
        self.last = np.full(len(grid.tiles), -1, dtype=int)
        self.deadline = int(np.ceil(len(grid.tiles) / budget))*2

    def plan(self, frame, tracks, motion):
        if self.mode == "full":
            return Scan(True, (), ())
        ages = frame - self.last
        scheduled = np.arange(len(ages))
        scores = ()
        components = ()
        reasons = ("fixed",)*len(ages)
        if self.mode == "rotating" and frame > 0:
            scheduled = (np.arange(self.budget) + (frame-1)*self.budget) % len(ages)
            reasons = ("rotation",)*len(ages)
        if self.mode == "adaptive":
            density, uncertainty = np.zeros(len(ages)), np.zeros(len(ages))
            for track in tracks:
                tile = self.grid.cell(*track.xy)
                density[tile] += 1
                uncertainty[tile] += track.uncertainty
            uncertainty /= np.maximum(1, density)
            density = 1.0 - np.exp(-density / 10)
            freshness = np.minimum(1, ages/self.deadline)
            components = np.array([density,np.clip(motion,0,1),uncertainty,freshness]).T
            score = components @ np.array([.28,.22,.26,.24])
            scores = tuple(np.round(score, 3).tolist())
            components = tuple(np.round(components,3).tolist())
            reasons = tuple("deadline" if a >= self.deadline else "priority" for a in ages)
            if frame > 0:
                # Deadline priority prevents a busy intersection from starving quiet cells.
                priority = np.where(ages >= self.deadline, 2 + ages, score)
                scheduled = np.argsort(-priority, kind="stable")[:self.budget]
        self.last[scheduled] = frame
        if frame == 0:
            reasons = ("initial coverage",)*len(ages)
        return Scan(frame % self.refresh == 0,tuple(scheduled.tolist()),scores,
                    tuple(ages.tolist()),components,reasons)


class Track:
    def __init__(self, identifier, detection):
        self.id, self.kind = identifier, detection.kind
        self.size = np.array(detection.box[2:], dtype=float)
        self.xy = np.array(detection.box[:2], dtype=float) + self.size / 2
        self.velocity = np.zeros(2)
        self.score = detection.score
        self.gap = self.misses = 0
        self.observations = 1
        self.var, self.cross, self.vvar = 9., 0., 64.

    @property
    def box(self):
        return (*tuple(self.xy-self.size/2), *tuple(self.size))

    @property
    def uncertainty(self):
        scale = max(5., min(self.size))
        return min(1., .45*self.var**.5 / scale + .13*self.gap + .35*(1-self.score))

    def predict(self):
        self.xy += self.velocity
        # Independent x/y filters share the covariance of the constant-velocity model.
        self.var += 2*self.cross + self.vvar + 1
        self.cross += self.vvar + 2
        self.vvar += 4
        self.gap += 1

    def correct(self, d):
        size = np.array(d.box[2:])
        residual = np.array(d.box[:2]) + size/2 - self.xy
        noise = max(2., min(size)*.04)**2 / max(.1, d.score)
        inv = 1/(self.var + noise)
        kp, kv = self.var*inv, self.cross*inv
        self.xy += kp * residual
        self.velocity += kv * residual
        self.vvar -= kv * self.cross
        self.var *= 1-kp
        self.cross *= 1-kp
        self.size = .35*self.size + .65*size
        self.gap = self.misses = 0
        self.observations += 1
        self.score = d.score

    def record(self, grid):
        x,y,w,h = self.box
        x0,y0 = max(0, round(x)), max(0, round(y))
        x1,y1 = min(grid.width, round(x+w)), min(grid.height, round(y+h))
        return [self.id, self.kind, x0, y0, max(1,x1-x0), max(1,y1-y0),
                round(self.score*1000), self.gap]


def match(tracks, detections, weak=False):
    if not tracks or not detections:
        return []
    a = rectangles([t.box for t in tracks])
    b = rectangles([d.box for d in detections])
    iou = overlap(a,b)
    ac, bc = a[:,:2]+a[:,2:]/2, b[:,:2]+b[:,2:]/2
    sigma = np.sqrt([t.var for t in tracks])[:,None]
    scale = np.linalg.norm(a[:,2:], axis=1)[:,None]*.5 + sigma
    distance = np.linalg.norm(ac[:,None] - bc[None], axis=-1) / np.maximum(1, scale)
    shape = np.minimum(a[:,None,2:] / b[None,:,2:], b[None,:,2:] / a[:,None,2:]).min(axis=2)
    kinds = np.array([t.kind for t in tracks])[:,None] == np.array([d.kind for d in detections])[None]
    valid = kinds & (shape > .35) & ((iou >= (.2 if weak else .10)) |
                                     (distance < (.48 if weak else .85)))
    cost = 1 - .65*iou + .25*distance - .1*shape
    # Invalid assignments must not displace valid pairs before gating.
    rows, cols = linear_sum_assignment(np.where(valid, cost, 1e6))
    return [(int(i),int(j)) for i,j in zip(rows,cols) if valid[i,j]]


class Tracker:
    def __init__(self, grid, threshold=.28, max_gap=9):
        self.grid, self.threshold, self.max_gap = grid, threshold, max_gap
        self.tracks = []
        self.next_id = 1

    def predict(self, shift=(0.,0.)):
        for t in self.tracks:
            t.predict()
            t.xy += shift

    def update(self, detections, scan):
        high = [d for d in detections if d.score >= self.threshold]
        low = [d for d in detections if d.score < self.threshold]
        remaining = self.tracks[:]
        new = []
        for weak, candidates in [(False,high),(True,low)]:
            pairs = match(remaining, candidates, weak)
            matched, used = set(), set()
            for i,j in pairs:
                remaining[i].correct(candidates[j])
                matched.add(i)
                used.add(j)
            if not weak:
                new = [d for j,d in enumerate(candidates) if j not in used]
            remaining = [t for i,t in enumerate(remaining) if i not in matched]
        for t in remaining:
            if scan.global_pass or self.grid.cell(*t.xy) in scan.cells:
                t.misses += 1
        self.tracks = [t for t in self.tracks
                       if t.gap <= self.max_gap and t.misses <= (2 if t.observations > 1 else 1)
                       and 0 <= t.xy[0] < self.grid.width and 0 <= t.xy[1] < self.grid.height]
        for d in new:
            self.tracks.append(Track(self.next_id,d))
            self.next_id += 1
        return [t.record(self.grid) for t in self.tracks]


def neighbors(tracks, radius):
    """Compute local links and relative motion in image coordinates."""
    cells = defaultdict(list)
    edges = []
    for t in tracks:
        x,y = t.xy
        col,row = int(x//radius),int(y//radius)
        for dx in (-1,0,1):
            for dy in (-1,0,1):
                for other in cells.get((col+dx,row+dy), ()):
                    rx, ry = x-other.xy[0], y-other.xy[1]
                    dist = hypot(rx,ry)
                    if dist <= radius:
                        vx, vy = t.velocity-other.velocity
                        speed = (vx*rx + vy*ry) / max(1., dist)
                        edges.append([other.id,t.id,round(dist),round(float(speed),1)])
        cells[col,row].append(t)
    return edges
