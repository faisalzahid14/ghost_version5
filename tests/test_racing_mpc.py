import sys,unittest
from pathlib import Path
from types import SimpleNamespace as NS
import numpy as np
from scipy.spatial import cKDTree
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src/faisal_ghost_stage3'))
from faisal_ghost_stage3.racing_mpc import DynamicShootingMPC,RacingMPC,steering_feedforward


class RacingMPCTests(unittest.TestCase):
    def scan(self,distance=25.):
        a=np.linspace(-2.35,2.35,819)
        return NS(ranges=np.full(819,distance),angle_min=a[0],angle_increment=a[1]-a[0],range_max=25.)

    @staticmethod
    def reference(distance):return np.column_stack([distance,np.zeros_like(distance)])

    def test_feedforward_has_dynamic_speed_compensation(self):
        slow=steering_feedforward(.05,2.)
        fast=steering_feedforward(.05,10.)
        self.assertGreater(fast,slow)
        self.assertAlmostEqual(float(steering_feedforward(-.05,10.)),-float(fast))

    def test_dynamic_solver_tracks_straight_within_command_limits(self):
        m=DynamicShootingMPC(horizon=.8,samples=16)
        s=np.arange(1,m.steps+1)*m.dt*5
        steer,speed,margin,cost=m.solve((5.,0.,0.),0.,self.reference(s),np.full(m.steps,6.),cKDTree([[100.,100.]]))
        self.assertTrue(m.last_feasible)
        self.assertTrue(np.isfinite([steer,speed,margin,cost]).all())
        self.assertLess(abs(steer),.05)
        self.assertGreater(speed,4)
        self.assertLessEqual(speed,6.)

    def test_global_braking_cap_is_hard_even_when_scan_is_clear(self):
        p=RacingMPC(max_speed=8.)
        _,speed,_=p.step(self.scan(),(5.,0.,0.),self.reference,lambda s:np.full_like(s,8.),profile_cap=2.)
        self.assertLessEqual(speed,2.)

    def test_close_obstacle_overrides_race_speed(self):
        p=RacingMPC(max_speed=8.)
        _,speed,_=p.step(self.scan(.4),(4.,0.,0.),self.reference,lambda s:np.full_like(s,8.))
        self.assertEqual(speed,0.)

    def test_invalid_scan_does_not_command_acceleration(self):
        p=RacingMPC(max_speed=8.)
        _,speed,reason=p.step(self.scan(float('nan')),(4.,0.,0.),self.reference,lambda s:np.full_like(s,8.))
        self.assertEqual(speed,0.)
        self.assertIn('invalid_scan',reason)

if __name__=='__main__':unittest.main(verbosity=2)
