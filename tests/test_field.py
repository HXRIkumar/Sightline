from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import unittest
import numpy as np

from aether.field_site import Site
from aether.field_tracks import CameraTracks, Identity, State
from aether.engine import Detection
from aether.field_monitor import Monitor, forecast, footprint_forecast
from aether.field_isc import monitor_reference, scores, timestamps
from aether.field_decision import interval, passages, scan, counts
from aether.field_packet import episodes, episode_edges
from aether.field_flow import pair_outcome, Trail
from aether.field_external import road_users, infer
from aether.field_speed import recorded_fits, registration_evidence, transform_digest
from aether.field_validation import exact_pairs


TEST_SITE = Site("Test gate", (1000, 1000), ((0, 0), (999, 0), (999, 999), (0, 999)), 1.,
                 ((0, 0), (999, 0), (999, 999), (0, 999)), ((0, 0, 999, 999),))


def subject(ident, pos, velocity, label=2):
    return State(ident, label, (0, 0, 50, 60), .86, [], np.array(pos, float),
                 np.array(velocity, float), .18, .004, 16, .50, True, False)


def crossing(t=0.):
    return [subject(1, (.25+.18*t, .5), (.18, 0), 0),
            subject(2, (.52, .95-.3*t), (0, -.3))]


def replay(length):
    monitor = Monitor()
    output = []
    for n in range(length):
        t = n/30
        output.append(json.dumps(monitor.update(n, t, crossing(t)), sort_keys=True))
    return output


class CausalTests(unittest.TestCase):
    def test_vehicle_reaches_paused_walker_front_first(self):
        w,v = crossing()
        w = replace(w,pos=np.array([.52,.25]),vel=np.zeros(2),span=.06)
        v = replace(v,length=.4,heading=(0.,-1.))
        self.assertIsNone(forecast(w,v))
        cue = footprint_forecast(w,v)
        self.assertAlmostEqual(cue["eta"],(.7-.2-.046)/.3,places=4)
        self.assertEqual(cue["target"],[.52,.25])
        self.assertIsNone(footprint_forecast(w,replace(v,vel=-v.vel)))
        self.assertIsNone(footprint_forecast(w,replace(v,vel=np.zeros(2))))
        self.assertIsNone(footprint_forecast(w,replace(v,pos=np.array([.52,.45]))))
        self.assertIsNone(footprint_forecast(replace(w,pos=np.array([.75,.25])),v))
        self.assertIsNone(footprint_forecast(replace(w,rider=True),v))
        self.assertIsNone(footprint_forecast(replace(w,vel=np.array([0.,-.1])),v))
        paths = {i:Trail("person" if i==1 else "vehicle", list(range(8)), [n*.1 for n in range(8)],
                        [[0.,(i-1)*abs(n-3)*.1] for n in range(8)]) for i in (1,2)}
        later=pair_outcome(dict(walker=1,vehicle=2,time=0.,forecast=cue),paths,2.5)
        self.assertEqual(later["status"],"centre_distance_only")
        self.assertIsNone(later["forecast_error_s"])

    def test_reference_motion_requires_observations_and_uses_only_prefix(self):
        times = np.arange(0.,2.6,.1)
        poses = np.zeros((len(times),2,9))
        poses[:,0,1] = .95-times*.3
        poses[:,0,3:6] = [.18,.40,.16]
        poses[:,1,1] = .25
        poses[:,1,3:6] = [.06,.065,.18]
        def run(n):
            return monitor_reference(["Passenger_Vehicle","VRU_Adult"],times[:n],poses[:n],
                                     width=1.,motion="footprint")
        self.assertFalse(run(5))
        self.assertEqual(run(9)[0]["forecast"],run(26)[0]["forecast"])
        poses[2:10,1] = np.nan
        self.assertFalse(run(14))

    def test_trial_and_time_accounting(self):
        self.assertIsNone(scores([dict(truth=False,flagged=False)])["recall"])
        self.assertEqual(scores([dict(truth=True,flagged=False)])["fn"],1)
        with TemporaryDirectory() as folder:
            path=Path(folder)/"cam.csv"
            header="Image_number,Timestamp\n0,2024-07-20-14-12-02_000000\n"
            path.write_text(header+"1,2024-07-20-14-12-02_033333\n")
            t=timestamps(path)
            self.assertAlmostEqual(t[1]-t[0],.033333,places=6)
            for rec in ("2,2024-07-20-14-12-02_033333","1,2024-07-20-14-12-02_000000"):
                path.write_text(header+rec+"\n")
                with self.assertRaises(ValueError):
                    timestamps(path)

    def test_prefix_is_identical_and_debounce(self):
        data = replay(75)
        self.assertEqual(data[:31], replay(31))
        self.assertFalse(any(map(json.loads, data[:5])))
        self.assertEqual([i for i,s in enumerate(data) if any(c["new"] for c in json.loads(s))], [5])

    def test_parallel_diverge_stopped_rider_stale_outside(self):
        w,v = crossing()
        self.assertIsNotNone(forecast(w,v))
        for v1 in (replace(v, vel=np.zeros(2)), replace(v, vel=-v.vel),
                   replace(v, vel=w.vel*1.5), replace(v, age=.05), replace(v, inside=False),
                   replace(v, residual=.1), replace(v, observed=1), replace(v, score=.17)):
            self.assertIsNone(forecast(w,v1))
        self.assertIsNone(forecast(replace(w, rider=True),v))

    def test_obstruction_requires_intervening_position_and_persistence(self):
        monitor = Monitor()
        w,v = crossing()
        outside = subject(4, (.85, .6), (0, 0))
        self.assertIsNone(forecast(w,v,[outside])["screen"])
        for i in range(13):
            t = i/30
            w,v = crossing(t)
            screen = subject(3, (w.pos+v.pos)/2, (0., 0.))
            cues = monitor.update(i,t,[w,v]+([screen] if i>=7 else []))
            if i==7:
                self.assertIsNone(cues[0]["screen"])
        self.assertEqual(cues[0]["screen"]["id"],3)
        self.assertEqual(monitor.events[0]["obstruction"]["frame"],10)

    def test_loss_abstains_and_new_observations_reconfirm(self):
        mon = Monitor()
        for i in range(8):
            rows = mon.update(i,i/30,crossing(i/30))
        self.assertTrue(rows)
        self.assertFalse(mon.update(8,8/30,[],False))
        self.assertEqual(mon.events[0]["release"],"unobserved")
        self.assertFalse(mon.update(9,9/30,crossing(.3)))
        self.assertFalse(mon.update(19,19/30,crossing(.633)))
        with self.assertRaises(ValueError):
            mon.update(20,19/30,[])

    def test_same_pair_not_renotified_after_short_dropout(self):
        mon = Monitor()
        signals = []
        for i in range(34):
            states = [] if 10<=i<19 else crossing(i/30)
            signals.extend(c for c in mon.update(i,i/30,states) if c["new"])
        self.assertEqual(len(signals),1)

    def test_gap_requires_prior_observed_pass_and_direction(self):
        for direction in (-1., 1.):
            mon = Monitor()
            for i in range(23):
                t = i/30
                previous = subject(3,(.52,.5+direction*(t-.25)*.48), (0,direction*.48))
                pair = crossing(t) if i>=15 else []
                signals = mon.update(i,t,[*pair,previous])
            lead = signals[0]["preceding"]
            if direction<0:
                self.assertEqual(lead["id"],3)
                self.assertLess(lead["frame"],i)
            else:
                self.assertIsNone(lead)

    def test_no_false_claim_from_transient_actor(self):
        mon = Monitor()
        for i in range(15):
            nearby = [subject(3,(.52,.50),(0,-.42))] if i==1 else []
            cues = mon.update(i,i/30,[*crossing(i/30),*nearby])
        self.assertIsNone(cues[0]["preceding"])


class TrackingTests(unittest.TestCase):
    def test_confirmed_rider_survives_brief_bike_detection_loss(self):
        rider = Identity(1, Detection("person", (0, 0, 40, 80), .8))
        for n in range(5):
            _, _, _, held, _ = rider.measure(n*.1, np.array([n*.01, .5]), .8, n < 3)
        self.assertTrue(held)
        for n in range(5, 11):
            _, _, _, held, _ = rider.measure(n*.1, np.array([n*.01, .5]), .8, False)
        self.assertTrue(held)
        for n in range(11, 14):
            _, _, _, held, _ = rider.measure(n*.1, np.array([n*.01, .5]), .8, False)
        self.assertFalse(held)

    def test_one_frame_bike_overlap_does_not_hold_walker_as_rider(self):
        walker = Identity(2, Detection("person", (0, 0, 40, 80), .8))
        for n in range(18):
            _, _, _, held, _ = walker.measure(n*.1, np.array([n*.01, .5]), .8, n == 8)
            if n == 10:
                self.assertFalse(held)
        self.assertFalse(held)

    def test_camera_motion_and_invalid_registration(self):
        tracks = CameraTracks(TEST_SITE)
        for i in range(18):
            frame = [[0,165+i,280,205+i,404,.9,[]]]
            mat = np.eye(3)
            mat[0,2] = -i
            actor, = tracks.update(i/30, frame, mat)
        self.assertAlmostEqual(actor.speed,0.,places=7)
        self.assertEqual(tracks.update(.6,frame,None),[])
        b, = tracks.update(.64,frame,mat)
        self.assertNotEqual(actor.id,b.id)
        self.assertEqual(b.age,0.)
        self.assertEqual(tracks.update(.68,[],mat),[])

    def test_aliases_merge_but_rider_is_separate(self):
        rows = [[2,110,230,267,414,.64,[]],[7,112,235,263,414,.55,[]],
                [5,108,233,268,415,.40,[]],[3,292,340,360,452,.84,[]],
                [0,301,279,350,414,.8,[]]]
        states = CameraTracks(TEST_SITE).update(0, rows, np.eye(3))
        self.assertCountEqual([s.category for s in states], ["vehicle","cycle","rider"])
        self.assertEqual(max(s.score for s in states if s.category=="vehicle"), .64)


class PassageTests(unittest.TestCase):
    def test_exported_registration_roundtrip_and_corruption(self):
        camera=np.array([[1.,.01,-1.00367810001],[-.01,1.,9.4],[0.,0.,1.]])
        poses=[registration_evidence((camera,23,1.3)),registration_evidence(None)]
        job=json.loads(json.dumps(dict(registration=poses,frames=2,unregistered=1,
                                      registration_sha256=transform_digest(poses))))
        self.assertEqual(recorded_fits(job),{0:poses[0],1:None})
        job["registration"][0][0][0][2]+=1.
        with self.assertRaises(ValueError):
            recorded_fits(job)
        job["registration_sha256"]=transform_digest(job["registration"])
        job["unregistered"]=0
        with self.assertRaises(ValueError):
            recorded_fits(job)

    def test_one_new_cue_cannot_keep_two_earlier_pairs(self):
        event=dict(id="A",walker=1,vehicle=4,time=1.4)
        original=dict(source_sha256="video",detector_weights="model",side=960,
                      events=[event,dict(event,id="B",time=1.1)])
        new=dict(original,events=[dict(event,id="C",time=1.0)])
        self.assertEqual(exact_pairs(original,new),{"B":"C"})
        with self.assertRaises(ValueError):
            exact_pairs(original,dict(new,detector_weights="other"))

    @staticmethod
    def route(start,stop,depth):
        return dict(id=4,first=start,last=stop,direction="increasing_x",midpoint=[.5,depth],
                    start=[.1,depth],end=[.7,depth])

    def test_link_only_during_the_matching_segment(self):
        report=dict(recording="a",crossing_traces=[self.route(0,10,.4),self.route(25,40,.6)],
                    events=[dict(id=str(n),walker=4,vehicle=8,frame=n) for n in [10,20,25,27]])
        rows,unknown=passages(report)
        self.assertEqual([r["events"] for r in rows],[["10"],["25","27"]])
        self.assertEqual(unknown,["20"])
        self.assertEqual((counts(rows)["flagged"],counts(rows)["pairs"]),(2,1))
        report["crossing_traces"].append(self.route(23,29,.5))
        with self.assertRaises(ValueError):
            passages(report)

    def test_repeat_required_in_each_model_and_recording(self):
        a=dict(recording="a",walker=4,depth=.5,events=["e1","e2"],
               vehicles=[6,9],direction="increasing_x")
        b=dict(a,recording="b")
        other=dict(b,events=[],vehicles=[])
        data={"m1":[a,b],"m2":[a,other]}
        self.assertEqual(scan(data,["a","b"],1,stride=.5)["status"],"no_repetition")
        data["m2"]=[a,b,other]
        result=scan(data,["a","b"],1,stride=.5)
        self.assertEqual(result["leaders"],[[.5,1.]])
        self.assertEqual(result["windows"][0]["minimum_flagged"],2)
        self.assertEqual(counts([a,b])["pairs"],4)
        self.assertEqual(scan(data,["a","b"],1,stride=.125)["status"],"tied")
        self.assertIsNone(interval(0,0))
        self.assertEqual(interval(6,15),[.1982,.6425])

    def test_interleaved_walkers_do_not_merge_unrelated_encounters(self):
        events=[dict(id=str(n),case=str(n),walker=w,vehicle=v,frame=n,
                     first_candidate=n-2,last=n+2) for n,w,v in [(10,1,4),(14,2,5),(22,1,6)]]
        r=dict(step=1,events=events,recording="a",source_sha256="s",evidence_id="e",
               fps=10,policy={"horizon":2.5},totals={"sampled":45})
        rows=[dict(n=n,states=[dict(id=i,road=[i,.5],inside=True) for i in range(1,7)])
              for n in range(45)]
        jobs=episodes(r,rows)
        self.assertEqual([j["events"] for j in jobs],[["10","22"],["14"]])
        self.assertEqual((jobs[0]["start"],jobs[0]["stop"]),(3,45))
        self.assertEqual(len(episodes(r,rows,max_seconds=3.5)),3)
        with self.assertRaises(ValueError):
            episodes(r,rows,max_seconds=1)
        rows[10]["states"]=[]
        with self.assertRaises(ValueError):
            episodes(r,rows)

    def test_shared_location_needs_both_pairs_observed_not_just_forecasts(self):
        events=[dict(walker=w,vehicle=w+1,frame=n,forecast={"target":[0.,0.]})
                for w,n in [(1,10),(3,30)]]
        spans=[(4,36),(24,50)]
        tracks={1:{n:(.15,0.) for n in range(4,20)},2:{n:(0.,.15) for n in range(4,20)},
                3:{n:(-.15,0.) for n in range(24,50)},4:{n:(0.,-.15) for n in range(24,50)}}
        self.assertFalse(episode_edges(events,spans,tracks,30))
        def edges():
            return episode_edges(events,spans,tracks,30,spatial=True)
        self.assertEqual(edges(),{(0,1):"same_observed_area"})
        tracks[4]={n:(0.,-.9) for n in range(24,50)}
        self.assertFalse(edges())
        for n in range(24,29):
            tracks[2][n]=(-.15,.05)
        self.assertEqual(edges(),{(0,1):"shared_passing_space"})
        del tracks[2][26]
        self.assertFalse(edges())
        spans[1]=(36,50)
        self.assertFalse(edges())

    def test_track_break_is_linked_without_asserting_identity(self):
        r=dict(step=1,recording="a",source_sha256="s",evidence_id="e",
               fps=10,policy={"horizon":2.5},totals={"sampled":50},
               events=[dict(id=str(n),case=str(n),walker=w,vehicle=w+2,frame=n,
                            first_candidate=n-2,last=n) for n,w in [(10,1),(16,2)]])
        rows=[dict(n=n,states=[dict(id=i,road=[.1+.02*n,.5],inside=True)
                               for i in ([1,3] if n<=12 else [2,4])]) for n in range(50)]
        self.assertEqual(episodes(r,rows)[0]["links"],[["10","16","adjacent_track_ends"]])
        for row in rows[13:]:
            row["states"][0]["road"][1]=1.6
        self.assertEqual(len(episodes(r,rows)),2)

    def test_rider_grouping_is_separate_from_walker_detections(self):
        rows=[[3,292,340,360,452,.84,[]],[0,301,279,350,414,.8,[]],[0,30,30,60,100,.9,[]]]
        grouped=road_users(rows)
        self.assertEqual(len(grouped),2)
        self.assertEqual(grouped[0][1:5],[292,279,360,452])
        self.assertEqual(rows[0][2],340)
        with self.assertRaises(ValueError):
            infer(None,None,"unsupported")
