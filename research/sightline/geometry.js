/* Metres, seconds, world axes x along the road, y up, z across the lanes. */
(function (root) {
  'use strict';
  const modes = Object.freeze({
    yield: { x: -29, z: 5.25, y: 1.26, speed: 7, title: 'No signal', viewer: 'Car camera' },
    red: { x: -9.2, z: 5.25, y: 1.26, speed: 0, title: 'Both stopped', viewer: 'Stopped car' },
    bike: { x: -24, z: 4.1, y: 1.56, speed: 6, title: 'Two-wheeler', viewer: 'Rider camera' }
  });
  const van = { width: 2.2, length: 4.8, height: 2.55, z: 1.75 };
  const duration = 2.5, base = 2, pace = 1.4;
  const clamp = (n, a, b) => Math.max(a, Math.min(n, b));

  function bounds(gap, offset = 0) {
    return [[-gap - van.length, 0, van.z - van.width / 2 + offset],
            [-gap, van.height, van.z + van.width / 2 + offset]];
  }

  function intersection(a, b, lower, upper) {
    let near = 0, far = 1;
    for (let i=0; i<3; i++) {
      const d = b[i] - a[i];
      if (Math.abs(d) < 1e-10) {
        if (a[i] < lower[i] || a[i] > upper[i]) return null;
        continue;
      }
      const u = (lower[i] - a[i]) / d, v = (upper[i] - a[i]) / d;
      near = Math.max(near, Math.min(u,v));
      far = Math.min(far, Math.max(u,v));
      if (near > far) return null;
    }
    return [near, far];
  }

  function scene(t, gap, mode = 'yield', offset = 0) {
    if (!Object.hasOwn(modes, mode) || ![t, gap, offset].every(Number.isFinite) ||
        t < 0 || t > duration || gap < base || gap > 12 || Math.abs(offset) > .45) {
      throw new RangeError('Invalid crossing parameters');
    }
    const m = modes[mode];
    const eye = [m.x + m.speed*t, m.y, m.z];
    const point = [0, 1.18, t*pace];
    const box = bounds(gap, offset);
    const cut = intersection(eye, point, ...box);
    const hidden = cut !== null;
    const moving = m.speed > 0;
    return { t, gap, mode, eye, point, box, cut, hidden, moving, speed: m.speed,
             candidate: moving && hidden && t > 0, x:eye[0], z:point[2] };
  }

  function firstClear(gap, mode = 'yield', offset = 0) {
    if (!scene(0,gap,mode,offset).hidden) return 0;
    if (scene(duration,gap,mode,offset).hidden) return null;
    // Each preset has a forward-moving or stationary observer and a single rectangular blocker.
    let a=0, b=duration;
    for (let i=0; i<34; i++) {
      const mid=(a+b)/2;
      if (scene(mid,gap,mode,offset).hidden) a=mid;
      else b=mid;
    }
    return b;
  }

  function compare(gap, mode='yield') {
    const baseline = firstClear(base,mode);
    const current = firstClear(gap,mode);
    const earlier = baseline - current;
    return { baseline, current, earlier, metres: earlier*modes[mode].speed,
      sensitivity:[firstClear(gap,mode,-.2),firstClear(gap,mode,.2)] };
  }

  function region(s) {
    const [left, right] = s.box;
    const x0 = Math.max(s.x + .0001, left[0]);
    if (x0 >= right[0]) return [];
    const at = (x, z) => s.eye[2] + (z-s.eye[2])*(x-s.x)/(right[0]-s.x);
    const polygon = [[x0,left[2]],[right[0],left[2]],[right[0],right[2]]];
    if (s.x < left[0]) {
      const lower = s.x - s.eye[2]*(left[0]-s.x)/(left[2]-s.eye[2]);
      const end = Math.min(3.2,s.x-s.eye[2]*(right[0]-s.x)/(right[2]-s.eye[2]));
      polygon.push([end,Math.max(0,at(end,right[2]))]);
      if (lower < end) polygon.push([end,0],[lower,0]);
      else polygon.push([end,s.eye[2]+(left[2]-s.eye[2])*(end-s.x)/(left[0]-s.x)]);
    } else {
      const end = Math.min(3.2,s.x-s.eye[2]*(right[0]-s.x)/(right[2]-s.eye[2]));
      polygon.push([end,Math.max(0,at(end,right[2]))],[end,0],[x0,0]);
    }
    return polygon;
  }

  const api={modes, van, duration, base, pace, clamp, bounds, intersection, scene, firstClear, compare, region};
  if (typeof module !== 'undefined') module.exports=api;
  else root.SightlineGeometry = api;
})(globalThis);
