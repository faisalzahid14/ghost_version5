import sys,unittest
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src/faisal_ghost_stage3'))
from faisal_ghost_stage3.mpc import ShootingMPC,PredictivePlanner

class MPCTests(unittest.TestCase):
 def test_horizon_and_inputs_are_bounded(self):
  self.assertEqual(ShootingMPC(99).steps,30)
  self.assertAlmostEqual(ShootingMPC(.01).steps*ShootingMPC(.01).dt,.5)
  with self.assertRaises(ValueError): ShootingMPC(float('nan'))
 def test_straight_reference_clear_space(self):
  p=ShootingMPC(1.)
  ref=np.column_stack([np.linspace(.15,3,20),np.zeros(20)])
  steer,speed,margin,cost=p.solve(3.,0.,ref,cKDTree([[100.,100.]]),4.)
  self.assertLess(abs(steer),.08);self.assertGreater(speed,0.)
  self.assertLessEqual(speed,4.);self.assertGreater(margin,1.)
  self.assertTrue(np.isfinite(cost))
 def test_guard_stops_even_with_warm_solution(self):
  p=PredictivePlanner()
  a=np.linspace(-2.35,2.35,819)
  for _ in range(10): p.step(np.full(819,25.),a[0],a[1]-a[0],25,1.)
  self.assertGreater(p.command_speed,0)
  _,speed,_=p.step(np.full(819,.15),a[0],a[1]-a[0],25,1.)
  self.assertEqual(speed,0.)
 def test_curved_reference_solver_checks_obstacles(self):
  p=ShootingMPC(.8)
  t=np.linspace(.05,.8,p.steps)
  ref=np.column_stack([3*t,.2*(3*t)**2])
  angles=np.linspace(-2.35,2.35,819)
  points=np.column_stack([2*np.cos(angles),2*np.sin(angles)])
  result=p.solve(2.,0.,ref,cKDTree(points),3.)
  self.assertTrue(np.isfinite(result).all())
  self.assertLessEqual(abs(result[0]),.4189)
  self.assertGreaterEqual(result[1],0)
 def test_conflicting_learned_path_cannot_force_clear_scan_to_stop(self):
  p=PredictivePlanner(use_mpc=False)
  a=np.linspace(-2.35,2.35,819)
  _,speed,reason=p.step(np.full(819,25.),a[0],a[1]-a[0],25,0.,preferred=.3,speed_cap=0.)
  self.assertGreater(speed,0.)
  self.assertIn('fallback',reason)
 def test_external_caution_cap_survives_mpc_and_cooldown(self):
  p=PredictivePlanner(use_mpc=False)
  p.cooldown=2.;p.command_speed=4.
  a=np.linspace(-2.35,2.35,819)
  _,speed,_=p.step(np.full(819,25.),a[0],a[1]-a[0],25,4.,preferred=None,speed_cap=.8)
  self.assertLessEqual(speed,.8)
if __name__=='__main__':unittest.main(verbosity=2)
