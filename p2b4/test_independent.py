"""Synthetic tests for the independent checks. No inputs or device runtime required."""
import unittest
import numpy as np

from p2b4.independent import integrate, exposure, intervals, paired_endpoint


class Independent(unittest.TestCase):
    def test_early_late_endpoint(self):
        events = [
            dict(t=32, y=1, d=[0]),
            dict(t=48, y=0, d=[-1]),
            dict(t=64, y=0, d=[2]),
            dict(t=128, y=1, d=[3]),
        ]
        # Correct at t=32 and t=128, but not t=64 or t=96.
        self.assertEqual(integrate(events, 0), [.25, .3125, .1875, .5, 1])
        self.assertEqual(integrate([], 0), [0]*5)
        events[0]['d'][0] = 2
        with self.assertRaises(ValueError):
            integrate(events, 0)

    def test_attribution(self):
        events = [
            {'t': 17, 'i': 0, 'v': 0, 'y': 1, 'in': True, 'd': [0,0,0,0]},
            {'t': 33, 'i': 1, 'v': 1, 'y': 0, 'in': True, 'd': [1,1,1,-1]},
            {'t': 49, 'i': 2, 'v': -1, 'y': 0, 'in': True, 'd': [-1,-1,-1,-1]},
            {'t': 65, 'i': 3, 'v': 2, 'y': 0, 'in': True, 'd': [3,3,3,3]},
            {'t': 81, 'i': 4, 'v': 3, 'y': 0, 'in': False, 'd': [4,4,4,0]},
            {'t': 97, 'i': 5, 'v': 0, 'y': 1, 'in': False, 'd': [5,5,5,1]},
            {'t': 105, 'i': -1, 'v': 0, 'y': 1, 'in': False, 'd': [6,6,6,6]},
        ]
        self.assertEqual(dict(exposure(events)), dict(inside_hold_saved=32.,
                         outside_restore_saved=16., outside_restore_lost=8.))
        self.assertEqual(integrate(events, 3)[0]-integrate(events, 0)[0], 40/128)
        events[-1]['d'][-1] = -1
        with self.assertRaises(ValueError):
            exposure(events)

    def test_bootstrap_and_mcnemar(self):
        self.assertTrue(np.array_equal(intervals([[7, -1]]*4, [12,9,4,1]),
                                       [[7,7],[-1,-1]]))
        self.assertEqual(paired_endpoint([0,0], [0,0]), (0,0,1.))
        self.assertEqual(paired_endpoint([1,1,1,1,0], [0]*5), (4,0,.125))
        self.assertEqual(paired_endpoint([1,1,1,1,0], [0,0,0,0,1]), (4,1,.375))


if __name__ == '__main__':
    unittest.main()
