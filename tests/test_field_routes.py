import unittest
import numpy as np
from aether.field_waterloo import fit_road, traces, peak, score

def motion(a,b,seconds=8):
    return np.column_stack([np.linspace(a,b,81),np.linspace(0,seconds,81)])

class Routes(unittest.TestCase):
    def setUp(self):
        self.cars = [motion([2,-16],[2,16]),motion([-2,16],[-2,-16])]*6
        self.people={7:motion([-5,8],[5,8]),8:motion([2,-4],[2,12]),
                     9:motion([5,9],[-5,9]),10:motion([-5,-2],[-2,1])}

    def test_geometry_has_no_reference_inputs(self):
        road=fit_road(self.cars)
        self.assertAlmostEqual(road.width,8)
        routes=traces(self.people,road)
        self.assertEqual(set(routes),{7,9})
        p=peak({1:routes},road)
        self.assertAlmostEqual(p["centre_m"][1],8.5)
        self.assertEqual(score(set(routes),{7,8})["tp"],1)
        self.assertEqual(score(set(routes),{7,8})["fp"],1)
        self.assertEqual(score(set(routes),{7,8})["fn"],1)

    def test_rotation_and_translation(self):
        def move(path):
            angle=-2.8
            transform=np.array([[np.cos(angle),np.sin(angle)],[-np.sin(angle),np.cos(angle)]])
            return np.column_stack([path[:,:2]@transform+[535000,4810000],path[:,2]])
        road=fit_road([move(v) for v in self.cars])
        p=peak({1:traces({k:move(r) for k,r in self.people.items()},road)},road)
        self.assertLess(np.linalg.norm(p["centre_m"]-move(np.array([[0,8.5,0]]))[0,:2]),.01)

    def test_gaps_and_ambiguous_sites(self):
        road=fit_road(self.cars)
        split=np.delete(self.people[7],np.s_[33:47],axis=0)
        self.assertEqual(traces({7:split},road),{})
        with self.assertRaises(ValueError):
            fit_road(self.cars[::2])
        self.assertEqual(peak({},road)["status"],"empty")
        left=traces({7:motion([5,-9],[-5,-9])},road)
        right=traces({9:motion([5,9],[-5,9])},road)
        self.assertEqual(peak({1:left,2:right},road)["status"],"ambiguous")

    def test_absent_denominator(self):
        self.assertIsNone(score(set(),{7})["precision"])
        self.assertIsNone(score({7},set())["recall"])
