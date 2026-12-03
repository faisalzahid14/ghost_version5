import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src/faisal_ghost_stage3'))
from faisal_ghost_stage3.core import LearnedLap, PracticeMemory, LocalPlanner

class CoreTests(unittest.TestCase):
    def loop(self):
        t=np.linspace(0,2*np.pi,500,endpoint=False)
        return np.column_stack([10*np.cos(t),10*np.sin(t)])

    def test_practice_atomic_complete_and_race_readonly(self):
        with tempfile.TemporaryDirectory() as directory:
            p=PracticeMemory('practice',directory); p.begin()
            for i,xy in enumerate(self.loop()): p.observe(xy,float(i)*.05)
            p.finish()
            self.assertTrue(p.saved)
            r=PracticeMemory('race',directory)
            before={f.name:f.read_bytes() for f in Path(directory).iterdir()}
            self.assertIsNotNone(r.load())
            r.begin(); r.observe([0,0],200); r.save(True)
            self.assertEqual(before,{f.name:f.read_bytes() for f in Path(directory).iterdir()})
            self.assertLess(sum(f.stat().st_size for f in Path(directory).iterdir()),1000000)

    def test_interrupted_practice_does_not_load_partial(self):
        with tempfile.TemporaryDirectory() as directory:
            p=PracticeMemory('practice',directory); p.begin()
            for i,xy in enumerate(self.loop()[:150]): p.observe(xy,i*.05)
            self.assertTrue((Path(directory)/'partial_lap.npz').exists())
            self.assertIsNone(PracticeMemory('race',directory).load())

    def test_missing_mode_is_race_empty(self):
        with patch.dict(os.environ, {'F1TENTH_DATA_DIR':'unused'}, clear=True):
            m=PracticeMemory(); self.assertIsNone(m.directory); self.assertFalse(m.practice)

    def test_bad_missing_and_tainted_data(self):
        with tempfile.TemporaryDirectory() as directory:
            m=PracticeMemory('race',directory); self.assertIsNone(m.load())
            (Path(directory)/'learned_lap.npz').write_bytes(b'bad file')
            self.assertIsNone(m.load())
            p=PracticeMemory('practice',directory);p.begin();p.points=list(self.loop());p.tainted=True;p.finish()
            self.assertFalse(p.saved)

    def test_lidar_blocks_and_recovers(self):
        a=np.linspace(-2.35,2.35,819)
        p=LocalPlanner()
        r=np.full(819,25.)
        for _ in range(20): steer,speed,_=p.step(r,a[0],a[1]-a[0],25,0)
        self.assertGreater(speed,1)
        self.assertLess(abs(steer),.05)
        r[:]=.15
        _,speed,_=p.step(r,a[0],a[1]-a[0],25,1)
        self.assertEqual(speed,0.)
        r[:]=25.
        _,speed,_=p.step(r,a[0],a[1]-a[0],25,0)
        self.assertGreater(speed,0)

    def test_invalid_scan_and_steering_bounds(self):
        a=np.linspace(-2.35,2.35,819);p=LocalPlanner()
        self.assertEqual(p.step(np.full(819,np.nan),a[0],a[1]-a[0],25,0)[1],0)
        r=np.full(819,25.)
        for _ in range(10):
            steer,speed,_=p.step(r,a[0],a[1]-a[0],25,1,preferred=100)
            self.assertLessEqual(abs(steer),.4189)
            self.assertLessEqual(speed,6)

    def test_straight_arc_actually_advances_toward_wall(self):
        a=np.linspace(-2.35,2.35,819);p=LocalPlanner()
        r=np.full(819,25.)
        front=np.cos(a)>.1
        r[front]=np.minimum(25.,2./np.cos(a[front]))
        p.step(r,a[0],a[1]-a[0],25,0,preferred=0.)
        self.assertLess(p.debug['free'],2.)

if __name__=='__main__': unittest.main(verbosity=2)
