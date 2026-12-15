"""Class-aware assignment on the original frame coordinates."""
from collections import Counter
import numpy as np
from scipy.optimize import linear_sum_assignment

from .engine import overlap


def compare_frame(truth, predictions, ignored):
    boxes = [p[2:6] for p in predictions]
    iou = overlap([g[2:6] for g in truth], boxes)
    same = np.equal.outer([g[1] for g in truth], [p[1] for p in predictions])
    iou *= same
    keep = np.ones(len(predictions), dtype=bool)
    if ignored:
        ignore = overlap(boxes, ignored, coverage=True)
        keep = (ignore.max(axis=1) < .5) | (iou >= .5).any(axis=0)
    return iou[:, keep], [p for j,p in enumerate(predictions) if keep[j]]


def matched_count(iou):
    valid = iou >= .5
    rows, cols = linear_sum_assignment(-np.where(valid, iou + max(iou.shape) + 1, 0))
    return int(valid[rows,cols].sum())


def ratio(a,b):
    return round(float(a)/b,6) if b else None


def evaluate(truth, predictions, ignored, *, identity=True):
    if not len(predictions) == len(truth) == len(ignored):
        raise ValueError("Evaluation requires the same frames in every input")
    ntrue = nout = correct = 0
    pairs = Counter()
    for gt, output, masks in zip(truth, predictions, ignored):
        iou, considered = compare_frame(gt, output, masks)
        ntrue += len(gt)
        nout += len(considered)
        correct += matched_count(iou)
        if identity:
            for i,j in zip(*np.nonzero(iou >= .5)):
                pairs[gt[i][0], considered[j][0]] += 1
    result = dict(tp=correct, fp=nout-correct, fn=ntrue-correct,
                  precision=ratio(correct,nout), recall=ratio(correct,ntrue))
    if identity:
        # IDF1 uses one global pairing over all eligible identity co-occurrences.
        source = {key:i for i,key in enumerate(sorted({pair[0] for pair in pairs}))}
        target = {key:i for i,key in enumerate(sorted({pair[1] for pair in pairs}))}
        counts = np.zeros((len(source),len(target)), dtype=np.int64)
        for (left, right), count in pairs.items():
            counts[source[left],target[right]] = count
        rows,cols = linear_sum_assignment(-counts)
        idtp = int(counts[rows,cols].sum())
        result.update(idtp=idtp, idf1=ratio(2*idtp, ntrue+nout))
    return result
