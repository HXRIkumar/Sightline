"""Causal crossing review. A cue requests review of the pair, never a vehicle command."""
from collections import deque
from dataclasses import dataclass
from math import hypot, isfinite


@dataclass(frozen=True)
class Policy:
    horizon: float = 2.5
    min_age: float = .32
    persistence: float = .16
    hold_gap: float = .23
    min_walk: float = .038
    min_drive: float = .105
    max_walk: float = .60
    max_drive: float = 2.80
    max_fit: float = .040
    buffer: float = .046
    min_score: float = .23
    min_observations: int = 3

    def __post_init__(self):
        if (not all(isfinite(x) and x > 0 for x in vars(self).values())
                or self.min_score > 1 or self.min_walk >= self.max_walk
                or self.min_drive >= self.max_drive or self.persistence >= self.horizon):
            raise ValueError("Invalid review policy")


def screen(walker, vehicle, blockers):
    """Return a possible intervening vehicle using a conservative circular footprint."""
    ray = walker.pos-vehicle.pos
    length2 = float(ray @ ray)
    if length2 < .01:
        return None
    choices = []
    for other in blockers:
        if other.id in (vehicle.id, walker.id):
            continue
        off = other.pos-vehicle.pos
        along = float(off @ ray)/length2
        if not .12 < along < .88:
            continue
        normal = hypot(*(off-along*ray))
        radius = other.span*.5
        if normal < radius and hypot(*off) > .37*(vehicle.span+other.span):
            choices.append((normal/radius, other.id, other.speed, radius-normal))
    if not choices:
        return None
    _, ident, speed, margin = min(choices)
    return dict(id=ident, margin=round(margin, 4), motion="slow" if speed < .065 else "moving")


def eligible(walker, vehicle, policy):
    if (walker.category != "person" or vehicle.category not in ("cycle", "vehicle")
            or not (walker.inside and vehicle.inside)
            or min(walker.score, vehicle.score) < policy.min_score
            or min(walker.age, vehicle.age) < policy.min_age
            or min(walker.observed, vehicle.observed) < policy.min_observations
            or max(walker.residual, vehicle.residual) > policy.max_fit):
        return False
    return True


def forecast(walker, vehicle, obstacles=(), policy=Policy()):
    if not eligible(walker, vehicle, policy):
        return None
    u, v = walker.vel, vehicle.vel
    ws, vs = walker.speed, vehicle.speed
    if not (policy.min_walk <= ws <= policy.max_walk and policy.min_drive <= vs <= policy.max_drive):
        return None
    # A same-direction queue and a pedestrian alongside a vehicle are poor crossing evidence.
    if abs(float(u @ v)) > .88*ws*vs:
        return None
    relative = walker.pos-vehicle.pos
    du = u-v
    close = -float(relative @ du)
    if close <= 0 or float(relative @ v) < .04*vs:
        return None
    t = close/max(1e-9, float(du @ du))
    if not .12 <= t <= policy.horizon:
        return None
    gap = hypot(*(relative+du*t))
    radius = .5*vehicle.span + policy.buffer
    if gap > radius or hypot(*relative) <= gap+.025:
        return None
    # For display and later scoring only. The live decision has no access to future frames.
    a = walker.pos + u*t
    b = vehicle.pos + v*t
    obstacle = screen(walker, vehicle, obstacles)
    return dict(walker=walker.id, vehicle=vehicle.id, eta=round(t, 4),
                gap=round(gap, 5), radius=round(radius, 5),
                path_a=a.round(5).tolist(), path_b=b.round(5).tolist(),
                target=((a+b)*.5).round(5).tolist(), screen=obstacle)


def footprint_forecast(walker, vehicle, obstacles=(), policy=Policy()):
    """First predicted entry into the translating vehicle footprint, including paused walkers."""
    if not eligible(walker,vehicle,policy):
        return None
    ws,vs = walker.speed,vehicle.speed
    if not (ws <= policy.max_walk and policy.min_drive <= vs <= policy.max_drive):
        return None
    if ws >= policy.min_walk and abs(float(walker.vel @ vehicle.vel)) > .88*ws*vs:
        return None
    relative = walker.pos-vehicle.pos
    du = walker.vel-vehicle.vel
    if float(relative @ du) >= 0 or float(relative @ vehicle.vel) < .04*vs:
        return None
    # A camera does not give body dimensions. Treat the motion axis and aspect ratio as estimates.
    x,y = vehicle.heading if vehicle.heading is not None else vehicle.vel/vs
    scale = hypot(x,y)
    length = vehicle.length if vehicle.length is not None else vehicle.span*2
    if not (isfinite(scale) and scale > 1e-6 and isfinite(length) and length > 0
            and vehicle.span > 0 and walker.span > 0):
        return None
    x,y = x/scale,y/scale
    margin = max(policy.buffer, .5*walker.span)
    enter,exit_time = 0.,policy.horizon
    for ax,ay,half in ((x,y,.5*length+margin),(-y,x,.5*vehicle.span+margin)):
        pos = float(relative[0]*ax + relative[1]*ay)
        speed = float(du[0]*ax + du[1]*ay)
        if abs(speed) < 1.e-8:
            if abs(pos)>half:
                return None
            continue
        lo,hi = sorted(((-half-pos)/speed,(half-pos)/speed))
        enter,exit_time = max(enter,lo),min(exit_time,hi)
        if enter > exit_time:
            return None
    if enter < .12:
        return None
    a,b = walker.pos + walker.vel*enter,vehicle.pos + vehicle.vel*enter
    return dict(walker=walker.id,vehicle=vehicle.id,eta=round(enter,4),
                gap=round(hypot(*(a-b)),5),radius=round(hypot(.5*length+margin,.5*vehicle.span+margin),5),
                path_a=a.round(5).tolist(),path_b=b.round(5).tolist(),target=a.round(5).tolist(),
                screen=screen(walker,vehicle,obstacles),motion="footprint",
                measured_body=vehicle.length is not None and vehicle.heading is not None)


PREDICTORS = {"centre":forecast,"footprint":footprint_forecast}


class PassHistory:
    """Earlier vehicle passages near a projected crossing, including turning traffic."""
    def __init__(self):
        self.history = {}

    def add(self, frame, t, vehicles, policy):
        for v in vehicles:
            if (v.age >= .23 and v.score >= policy.min_score and v.residual <= policy.max_fit
                    and .065 <= v.speed <= policy.max_drive):
                self.history.setdefault(v.id, deque()).append((frame,t,v))
        for key, path in list(self.history.items()):
            while path and path[0][1] < t-3.:
                path.popleft()
            if not path:
                del self.history[key]

    def preceding(self, follower, point, t, policy):
        choices = []
        for ident, path in self.history.items():
            if ident == follower.id or len(path)<4:
                continue
            _, last_t, last = path[-1]
            if last_t < t-.35 or float((last.pos-point) @ follower.vel) < .055*follower.speed:
                continue
            for n, time, state in path:
                if t-time < .12 or last_t-time < .10:
                    break
                if float(state.vel @ follower.vel) < .60*state.speed*follower.speed:
                    continue
                radius = state.span*.5+policy.buffer
                offset = state.pos-point
                distance = hypot(*offset)
                if distance > radius or hypot(*(last.pos-state.pos)) < .045:
                    continue
                choices.append((distance/radius, -time, ident, n, distance))
        if not choices:
            return None
        _, neg_t, ident, n, distance = min(choices)
        return dict(id=ident, frame=n, time=round(-neg_t,5), seconds_ago=round(t+neg_t,3),
                    offset=round(distance,5))


class Monitor:
    """Debounce approaches and report event lifecycle with a stable identity."""
    def __init__(self, policy=Policy(), *, motion="centre"):
        self.policy = policy
        self.predict = PREDICTORS[motion]
        self.candidates = {}
        self.events = []
        self.last = None
        self.recent = {}
        self.passages = PassHistory()

    def finish(self, key, t, frame, reason):
        entry = self.candidates.pop(key)
        event = entry["event"]
        if event:
            event.update(end=frame, end_s=round(t, 5), release=reason)
            self.recent[key] = event

    def update(self, frame, t, states, reliable=True):
        if not isfinite(t) or t < 0 or self.last is not None and t <= self.last:
            raise ValueError("Frame times must increase")
        lost = self.last is not None and t-self.last > .25
        self.last = t
        if not reliable or lost:
            for key in list(self.candidates):
                self.finish(key, t, frame, "unobserved")
            self.passages.history.clear()
            return []
        self.recent = {k:e for k,e in self.recent.items() if t-e["last_s"] <= self.policy.horizon}
        by_id = {s.id:s for s in states}
        people = [s for s in states if s.category == "person" and s.inside]
        vehicles = [s for s in states if s.category in ("cycle", "vehicle") and s.inside]
        self.passages.add(frame,t,vehicles,self.policy)
        blockers = [s for s in vehicles if s.category == "vehicle" and s.score >= .35
                    and s.age >= .24 and s.residual < .055]
        current = {}
        for person in people:
            for actor in vehicles:
                result = self.predict(person, actor, blockers, self.policy)
                if result is not None:
                    current[(person.id, actor.id)] = result
        for key, entry in list(self.candidates.items()):
            if key in current:
                continue
            actor, person = by_id.get(key[1]), by_id.get(key[0])
            if entry["event"] is None:
                self.candidates.pop(key)
            elif t-entry["seen"] > self.policy.hold_gap:
                if actor is None or person is None:
                    reason = "unobserved"
                elif actor.speed < self.policy.min_drive:
                    reason = "vehicle_slow"
                elif person.rider:
                    reason = "rider"
                elif not person.inside or not actor.inside:
                    reason = "outside"
                else:
                    reason = "paths_changed"
                self.finish(key, t, frame, reason)
        cues = []
        for key, result in current.items():
            record = self.candidates.setdefault(key, dict(start=t, first=frame, count=0,
                                                event=None, blocked=None, blocked_since=None))
            record["seen"] = t
            record["count"] += 1
            obstruction = result["screen"]
            screen_id = obstruction["id"] if obstruction else None
            if record["blocked"] != screen_id:
                record.update(blocked=screen_id, blocked_since=t)
            if not obstruction or t-record["blocked_since"] < .10-1e-8:
                result["screen"] = None
            if record["event"] is None:
                if t-record["start"] < self.policy.persistence-1e-8 or record["count"] < 3:
                    continue
                event = self.recent.pop(key, None)
                if not event:
                    ident = f"E{len(self.events)+1:03}"
                    event = dict(id=ident, walker=key[0], vehicle=key[1],
                                 first_candidate=record["first"], frame=frame, time=round(t, 5),
                                 obstruction=None, preceding=None, end=None, release=None)
                    self.events.append(event)
                else:
                    event.update(end=None,end_s=None,release=None)
                record["event"] = event
            event = record["event"]
            result["preceding"] = self.passages.preceding(
                by_id[key[1]], result["target"], t, self.policy)
            if "forecast" not in event:
                event["forecast"] = result.copy()
            if result["preceding"] and event["preceding"] is None:
                event["preceding"] = dict(seen=frame, seen_s=round(t,5), **result["preceding"])
            if result["screen"] and event["obstruction"] is None:
                event["obstruction"] = dict(frame=frame, time=round(t, 5), **result["screen"])
            event.update(last=frame, last_s=round(t, 5))
            cues.append(dict(id=event["id"], new=frame == event["frame"], **result))
        return sorted(cues, key=lambda c: (c["screen"] is None, c["gap"]/c["radius"], c["eta"]))

    def close(self, frame, t):
        for key in list(self.candidates):
            self.finish(key, t, frame, "clip_end")
