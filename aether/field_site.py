"""Camera registration and approximate road coordinates for crossing audits."""
from dataclasses import dataclass
from pathlib import Path
import json

import cv2
import numpy as np


@dataclass(frozen=True)
class Site:
    name: str
    shape: tuple
    corners: tuple
    depth: float
    review: tuple
    anchors: tuple
    scale: float = 1.

    @classmethod
    def read(cls, path):
        return cls(**json.loads(Path(path).read_text()))

    def __post_init__(self):
        hull = np.asarray(self.corners, np.float32)
        if (hull.shape != (4, 2) or not np.isfinite(hull).all()
                or not cv2.isContourConvex(hull) or cv2.contourArea(hull) < 200):
            raise ValueError("Need four ordered corners of a visible road rectangle")
        if (not np.isfinite([self.depth, self.scale]).all() or self.depth <= 0 or self.scale <= 0
                or len(self.shape) != 2 or min(self.shape) < 64 or len(self.review) < 3):
            raise ValueError("Invalid site dimensions")

    def projection(self, depth_factor=1.):
        # Ground coordinates use road widths because these sites have no survey measurements.
        dst = np.float32([[0, 0], [1, 0], [1, self.depth*depth_factor], [0, self.depth*depth_factor]])
        src = np.float32(self.corners)*self.scale
        return cv2.getPerspectiveTransform(src, dst)

    def area(self):
        return np.float32(self.review)*self.scale


MARKET = Site(
    "Subedar Chatram Road", (1080, 1920),
    ((134, 352), (344, 373), (868, 994), (202, 921)), 3.2,
    ((145, 405), (365, 431), (576, 668), (647, 759), (647, 925),
     (213, 864), (128, 679), (57, 517), (139, 487)),
    ((0, 0, 645, 180), (2, 202, 127, 420), (399, 180, 640, 350),
     (32, 601, 140, 807), (15, 820, 162, 1063), (15, 399, 114, 470)),
    1/.60)
MURCIA = Site(
    "Murcia staged crossing", (960, 540),
    ((307, -62), (-139, 194), (452, 666), (793, 110)), 1.3,
    ((0, 0), (520, 0), (868, 114), (587, 539), (0, 539)),
    ((302, 70, 482, 182), (27, 183, 204, 397), (844, 119, 955, 527), (481, 1, 904, 59)))
HUELVA = Site(
    "Huelva campus", (1280, 720),
    ((323, 39), (134, 181), (788, 447), (1020, 236)), 1.75,
    ((26, 143), (362, 41), (1279, 287), (1279, 633), (647, 405)),
    ((0, 537, 1210, 707), (1094, 12, 1272, 224), (524, 8, 915, 96), (0, 53, 90, 145)))


def presets(key):
    if key in ("blr3", "blr15"):
        return MARKET
    if key in ("h2", "h230", "h700"):
        return HUELVA
    if key == "murcia":
        return MURCIA
    raise ValueError("New cameras need a Site configuration")


def project(matrix, xy):
    x, y = xy
    w = matrix[2, 0]*x + matrix[2, 1]*y + matrix[2, 2]
    if abs(w) < 1e-8:
        raise ValueError("Point at the projective horizon")
    return np.array(((matrix[0, 0]*x + matrix[0, 1]*y + matrix[0, 2])/w,
                     (matrix[1, 0]*x + matrix[1, 1]*y + matrix[1, 2])/w))


def project_many(matrix, points):
    return cv2.perspectiveTransform(np.asarray(points, dtype="float64").reshape(-1, 1, 2),
                                    np.asarray(matrix, dtype="float64")).reshape(-1, 2)


class Registration:
    """Match the current image directly to background features in a fixed reference."""
    def __init__(self, site, reference, *, compact=False):
        self.site = site
        self.compact = compact
        w, h = site.shape
        self.ratio = min(1., 360/w, 640/h) if compact else min(1., 550/w, 870/h)
        self.shape = (round(w*self.ratio), round(h*self.ratio))
        self.scale = np.diag([self.shape[0]/w, self.shape[1]/h, 1.])
        self.unscale = np.linalg.inv(self.scale)
        self.ref = self.gray(reference)
        mask = np.zeros_like(self.ref)
        for rect in site.anchors:
            x, y, x2, y2 = np.rint(np.array(rect)*site.scale*self.ratio).astype(int)
            cv2.rectangle(mask, (x, y), (x2, y2), 255, -1)
        self.mask = mask
        self.points = cv2.goodFeaturesToTrack(self.ref, 120 if compact else 285, .008,
                                            10 if compact else 12, mask=mask, blockSize=5)
        if self.points is None or len(self.points) < 20:
            raise ValueError("Not enough stationary background landmarks")
        self.matcher = cv2.ORB_create(nfeatures=2300, fastThreshold=10, edgeThreshold=18)
        self.kpts, self.desc = self.matcher.detectAndCompute(self.ref, mask)
        self.initial = np.eye(3)
        self.good = False

    def gray(self, image):
        if image is None or tuple(image.shape[:2]) != tuple(self.site.shape[::-1]):
            raise ValueError("Incorrect dimensions for this site")
        if self.compact:
            gray = cv2.cvtColor(image,cv2.COLOR_BGR2GRAY)
            return cv2.resize(gray,self.shape,interpolation=cv2.INTER_AREA)
        return cv2.cvtColor(cv2.resize(image, self.shape, interpolation=cv2.INTER_AREA),
                            cv2.COLOR_BGR2GRAY)

    def _align(self, current):
        points, desc = self.matcher.detectAndCompute(current, None)
        if desc is None or len(points) < 20 or self.desc is None:
            return None
        matches = cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(self.desc, desc, k=2)
        pairs = [p for p, q in matches if p.distance < .74*q.distance]
        if len(pairs) < 16:
            return None
        a = np.float32([self.kpts[p.queryIdx].pt for p in pairs])
        b = np.float32([points[p.trainIdx].pt for p in pairs])
        affine, inliers = cv2.estimateAffinePartial2D(a, b, method=cv2.RANSAC, ransacReprojThreshold=3)
        if affine is None or inliers.sum() < 13:
            return None
        return np.vstack([affine, (0., 0., 1.)])

    def __call__(self, frame):
        image = self.gray(frame)
        if not self.good:
            coarse = self._align(image)
            if coarse is not None:
                self.initial = coarse
        guess = cv2.perspectiveTransform(self.points, self.initial)
        opts = dict(winSize=(15,15) if self.compact else (21,21), maxLevel=1 if self.compact else 2,
                    flags=cv2.OPTFLOW_USE_INITIAL_FLOW,
                    criteria=(cv2.TERM_CRITERIA_COUNT|cv2.TERM_CRITERIA_EPS, 18, .035))
        q, status, err = cv2.calcOpticalFlowPyrLK(self.ref, image, self.points, guess, **opts)
        rev, valid, _ = cv2.calcOpticalFlowPyrLK(image, self.ref, q, self.points.copy(), **opts)
        use = ((status[:, 0] != 0) & (valid[:, 0] != 0) & (err[:, 0] < 24.)
               & (np.linalg.norm(rev[:, 0]-self.points[:, 0], axis=1) < 1.4))
        self.good = False
        if use.sum() < 18:
            return None
        src, dst = self.points[use, 0], q[use, 0]
        matrix, inliers = cv2.estimateAffinePartial2D(src, dst, method=cv2.RANSAC, ransacReprojThreshold=2.6)
        if matrix is None:
            return None
        ids = inliers[:, 0].astype(bool)
        n = int(ids.sum())
        if n < 16 or n < .47*len(src):
            return None
        covered = cv2.contourArea(cv2.convexHull(src[ids])) / np.prod(self.shape)
        if covered < .08 or abs(np.linalg.det(matrix[:, :2])-1.) > .16:
            return None
        current = np.vstack([matrix, (0., 0., 1.)])
        residual = np.linalg.norm(project_many(current, src[ids])-dst[ids], axis=1)
        error = float(np.median(residual)/self.ratio)
        if error > 4.0:
            return None
        self.good = True
        self.initial = current
        return self.unscale @ np.linalg.inv(current) @ self.scale, n, round(error, 3)


def register(path, reference_path, site, indices, total):
    cv2.setNumThreads(1)
    cv2.setRNGSeed(848)
    def open_capture(p):
        return cv2.VideoCapture(str(p), cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 2])
    first = open_capture(reference_path)
    _, ref = first.read()
    first.release()
    registration = Registration(site, ref)
    cap = open_capture(path)
    output = {}
    try:
        for i in range(total):
            if not cap.grab():
                raise ValueError(f"Camera ended early on frame {i}")
            if i not in indices:
                continue
            fit = registration(cap.retrieve()[1])
            if fit is None:
                output[i] = None
            else:
                matrix, count, error = fit
                output[i] = [matrix.round(10).tolist(), count, error]
    finally:
        cap.release()
    return output
