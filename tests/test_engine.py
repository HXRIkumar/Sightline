import json
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

from aether.engine import Detection, Grid, MODES, Scan, Scheduler, Tracker, fuse, neighbors
from aether.metrics import evaluate
from aether.motion import CameraMotion, SIZE
from aether.pipeline import process


def box(tid, offset=0, kind=4):
    return [tid,kind,100+offset,100,24,20]


class RegionTest(unittest.TestCase):
    def test_call_counts_and_starvation_deadline(self):
        grid=Grid(2688,1512)
        for mode,calls in zip(MODES,(233,1422,494,494)):
            scheduler=Scheduler(grid,mode,2)
            scans=[scheduler.plan(i,[],np.array([1,1,0,0,0,0])) for i in range(233)]
            self.assertEqual(sum(s.calls for s in scans),calls)
            if mode == "adaptive":
                self.assertEqual(scans[0].cells,tuple(range(6)))
                window=scheduler.deadline+2
                for i in range(1,len(scans)-window+1):
                    self.assertEqual(set().union(*(s.cells for s in scans[i:i+window])),set(range(6)))

    def test_camera_phase_sign_and_scale(self):
        grid=Grid(2688,1512)
        motion=CameraMotion(grid)
        w,h=SIZE
        image=np.random.default_rng(4).integers(0,256,(h,w),dtype=np.uint8)
        motion.measure(image)
        shift,residual=motion.measure(np.roll(image,(-2,3),axis=(0,1)))
        np.testing.assert_allclose(shift,(21,-14),atol=1)
        self.assertTrue((residual<.1).all())

    def test_phase_shift_across_crossing_pan(self):
        root=Path(__file__).resolve().parents[1]/"web/data"
        report=root/"crossing.replay.json"
        if not report.exists():
            self.skipTest("Local sample is missing")
        item=json.loads(report.read_text())
        shifts=[s["shift"][0] for s in item["steps"][200:211]]
        self.assertGreater(max(shifts),35)
        self.assertGreater(item["metrics"]["idf1"],.9)


class TrackingTest(unittest.TestCase):
    def test_prediction_gap_correction_and_expiration(self):
        tracker=Tracker(Grid(900,600))
        detected=Detection(4,(100,100,24,20),.9)
        initial=tracker.update([detected],Scan(True,(),()))[0]
        for gap in range(1,5):
            tracker.predict((2,0))
            r,=tracker.update([],Scan(False,(),()))
            self.assertEqual((r[0],r[2],r[7]),(initial[0],100+2*gap,gap))
        seen=tracker.update([Detection(4,(108,100,24,20),.95)],Scan(True,(),()))
        self.assertEqual([(r[0],r[7]) for r in seen],[(initial[0],0)])
        for _ in range(10):
            tracker.predict()
            final=tracker.update([],Scan(False,(),()))
        self.assertEqual(final,[])

    def test_fusion_class_awareness(self):
        items=[Detection(4,(10,10,20,20),.9), Detection(4,(11,9,19,21),.7),
               Detection(5,(10,10,20,20),.8),Detection(4,(80,80,19,19),.8)]
        result=fuse(items)
        self.assertEqual(len(result),3)
        self.assertTrue(any(r.kind==5 for r in result))
        self.assertEqual(result[0].score,.9)
        self.assertGreater(result[0].box[0],10)

    def test_spatial_hash_matches_brute_force(self):
        tracker=Tracker(Grid(800,600))
        rng=np.random.default_rng(21)
        detections=[Detection(4,(*xy,13,13),.9) for xy in rng.integers(40,400,(80,2))]
        tracker.update(detections,Scan(True,(),()))
        tracks=tracker.tracks
        brute={(a.id,b.id) for i,a in enumerate(tracks) for b in tracks[i+1:]
               if np.linalg.norm(a.xy-b.xy)<=42}
        self.assertEqual({(a,b) for a,b,*_ in neighbors(tracks,42)},brute)


class MetricsTest(unittest.TestCase):
    def test_perfect_missed_fragmented_duplicate_and_wrong_class(self):
        gt=[[box(1)],[box(1)]]
        scenarios=[
            ([[box(9)],[box(9)]],(2,0,0,1.)),
            ([[box(9)],[]],(1,0,1,.666667)),
            ([[box(9)],[box(8)]],(2,0,0,.5)),
            ([[box(9),box(8)],[box(9)]],(2,1,0,.8)),
            ([[box(9,kind=5)],[box(9,kind=5)]],(0,2,2,0.)),
        ]
        for predictions,expected in scenarios:
            result=evaluate(gt,predictions,[[],[]])
            self.assertEqual(tuple(result[k] for k in ("tp","fp","fn","idf1")),expected)

    def test_id_switch_on_a_crossing(self):
        gt=[[box(1),box(2,80)],[box(1),box(2,80)]]
        output=[[box(101),box(102,80)],[box(102),box(101,80)]]
        result=evaluate(gt,output,[[],[]])
        self.assertEqual((result["tp"],result["idf1"]),(4,.5))

    def test_ignore_regions_and_undefined_values(self):
        result=evaluate([[]],[[box(1)]],[[[90,90,70,60]]])
        self.assertIsNone(result["idf1"])
        self.assertIsNone(result["precision"])
        self.assertEqual(result["fp"],0)
        result=evaluate([[box(1)]],[[box(2)]],[[[90,90,70,60]]])
        self.assertEqual(result["tp"],1)


class InferenceIndependenceTest(unittest.TestCase):
    def test_reference_labels_only_change_scoring(self):
        import sys
        from types import SimpleNamespace

        class StubDetector:
            def __init__(self):
                self.calls=0
                self.phase_ms={}

            def frame(self):
                return None

            def detect(self, frame, grid, scan):
                self.calls += scan.calls
                return [Detection(4,(100,100,24,20),.99)]

        shim=SimpleNamespace(resize=lambda *args,**kwargs:None,
                             cvtColor=lambda *args:np.zeros(SIZE[::-1],dtype=np.uint8),
                             INTER_AREA=0,COLOR_BGR2GRAY=0)
        meta=dict(width=900,height=600,ignore=[[],[],[]])
        with patch.dict(sys.modules,{"cv2":shim}):
            good=process(dict(meta,frames=[[box(1)]]*3),"adaptive",2,3,StubDetector())
            changed=process(dict(meta,frames=[[box(4,70,3)]]*3),"adaptive",2,3,StubDetector())
        self.assertEqual(good["frames"],changed["frames"])
        self.assertEqual(good["steps"],changed["steps"])
        self.assertGreater(good["metrics"]["recall"],changed["metrics"]["recall"])
