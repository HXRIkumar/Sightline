import unittest

from aether.field_compare import associations, decide, gate, pairing, passages
from aether.field_comparison_reel import changes
from aether.field_passage_audit import votes


def path(offsets, fraction=.5):
    rows = []
    for n, distance in enumerate(offsets):
        start, end, normal = gate("junction", n)
        if distance is None:
            rows.append([])
            continue
        x, y = 4.2*(start+(end-start)*fraction+normal*distance)
        rows.append([[9, 0, x-6, y-30, 12, 30]])
    return rows


class PassageTests(unittest.TestCase):
    def test_moving_line_needs_stable_sides(self):
        motion = [-8,-7,-6,0,5,6,7,1,-5,-6,-7]
        observed = passages("junction", path(motion))
        self.assertEqual([(r["frame"], r["direction"]) for r in observed], [(3, 1), (7, -1)])
        for offsets in ([-7]*9, [-5,-5,6,6,6], [-5,-5,-5,1,-1,1,1], [-5]*3+[None]*4+[6]*3):
            self.assertEqual(passages("junction", path(offsets)), [])
        self.assertEqual(passages("junction", path(motion, 1.2)), [])
        self.assertIsNone(gate("junction", 193))

    def test_pairing_requires_time_direction_identity_and_unique_match(self):
        ref = dict(id=2, frame=20, direction=1)
        one = dict(id=7, frame=21, direction=1)
        links = {2: [(19,7), (20,7), (21,7)]}
        events = [dict(one, direction=-1), dict(one, frame=31), dict(one, id=8), one, one]
        result = pairing([ref], events, links)
        self.assertEqual((result["tp"], result["extra"], result["missed"]), (1,4,0))
        self.assertEqual(pairing([ref, ref], [one], links)["tp"], 1)
        self.assertEqual(pairing([ref], [one], {2: links[2][:2]})["tp"], 0)
        self.assertIsNone(pairing([], [one], links)["recall"])
        self.assertIsNone(pairing([ref], [], links)["precision"])

    def test_gap_is_counted_only_when_id_changes(self):
        gt = [[1,0,0,0,40,60]]
        exact = [[6,0,0,0,40,60]]
        links = associations([gt]*4, [exact, [], exact, [[8,0,0,0,40,60]]], [[]]*4)
        self.assertEqual(changes(links[1]), [3])

    def test_category_votes_are_causal_and_expire(self):
        person = [30,1,0,0,20,40,900]
        other = [30,2,0,0,20,40,900]
        bike = [42,3,-10,20,40,40,800]
        frame = [[1,0,0,0,20,40]]
        raw = [[other, bike], [other, bike], [person]]+[[]]*8+[[person]]
        output = [frame]*3+[[]]*8+[frame]
        flags = votes(raw, output)
        self.assertEqual(flags[:3], votes(raw[:3], output[:3]))
        self.assertEqual(flags[2][1], {"native": False, "geometry": False})
        self.assertEqual(flags[-1][1], {"native": True, "geometry": True})
        with self.assertRaises(ValueError):
            votes([[]], [frame])

    def test_improving_one_scene_or_trading_recall_for_precision_fails(self):
        def scores(quality, switches, misses):
            return dict(idf1=quality, changes=switches, recall=.7,
                        passages={"0": dict(missed=misses, extra=3)})
        samples = {s:dict(results=dict(current=scores(.5, 10, 2), alt=scores(.6, 9, 1)))
                   for s in ("junction", "crossing")}
        self.assertTrue(decide(samples, "alt")["development_candidate"])
        second = samples["crossing"]["results"]["alt"]
        second["changes"] = 11
        self.assertFalse(decide(samples, "alt")["development_candidate"])
        second.update(changes=9, recall=.69)
        self.assertFalse(decide(samples, "alt")["development_candidate"])
        second.update(recall=.7)
        second["passages"]["0"]["extra"] = 4
        self.assertFalse(decide(samples, "alt")["development_candidate"])
        with self.assertRaises(ValueError):
            decide({"crossing":samples["crossing"]}, "alt")
