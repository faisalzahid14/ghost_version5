"""Synthetic, course-independent regression tests for first-lap planning."""
import sys
import unittest
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src/faisal_ghost_stage3'))
from faisal_ghost_stage3.exploration import AdaptiveExplorer
from faisal_ghost_stage3.mpc import ShootingMPC, PredictivePlanner

class ExplorationTests(unittest.TestCase):
 def test_compiled_and_original_solver_agree(self):
  for speed,steer in ((0.,0.),(4.,.08),(6.,-.12)):
   original=ShootingMPC();compiled=ShootingMPC();compiled.compiled_rollout=True
   ref=np.column_stack([np.linspace(.1,5,20),.02*np.linspace(.1,5,20)**2])
   tree=cKDTree(np.column_stack([np.linspace(-3,15,100),np.full(100,3.)]))
   for _ in range(2):
    a=original.solve(speed,steer,ref,tree,6.)
    b=compiled.solve(speed,steer,ref,tree,6.)
    np.testing.assert_allclose(a,b,rtol=2e-9,atol=2e-9)
 def test_legacy_budgets_unchanged(self):
  p=PredictivePlanner()
  self.assertEqual((p.safe_lateral,p.safe_braking,p.safe_acceleration),(2.6,2.5,2.5))
  self.assertFalse(p.mpc.compiled_rollout)
 def test_budget_validation(self):
  for args in ((9.,4.,3.5,3.),(8.,float('nan'),3.5,3.),(8.,6.,3.5,3.),(8.,4.,2.,3.)):
   with self.assertRaises(ValueError):AdaptiveExplorer(*args)
 def test_budget_consistency(self):
  p=AdaptiveExplorer(7.,3.5,3.,2.8,horizon=.5,use_mpc=False)
  self.assertFalse(p.use_mpc);self.assertEqual(p.mpc.steps,10)
  for attr,value in (('lateral',3.5),('braking',3.),('acceleration',2.8)):
   self.assertEqual(getattr(p,'safe_'+attr),value)
   self.assertEqual(getattr(p.local,attr+'_budget'),value)
   self.assertEqual(getattr(p.mpc,attr+'_budget'),value)
 def test_immediate_obstacle_overrides_fast_setting(self):
  p=AdaptiveExplorer();a=np.linspace(-2.35,2.35,819)
  p.command_speed=6.
  _,speed,_=p.step(np.full(819,.15),a[0],a[1]-a[0],25.,6.)
  self.assertEqual(speed,0.)
 def test_external_recovery_cap_preserved(self):
  p=AdaptiveExplorer();p.command_speed=6.;a=np.linspace(-2.35,2.35,819)
  _,speed,_=p.step(np.full(819,25.),a[0],a[1]-a[0],25.,6.,speed_cap=.8)
  self.assertLessEqual(speed,.8)

class FastAdapterTests(unittest.TestCase):
 def setUp(self):
  import os
  from types import SimpleNamespace as NS
  from unittest.mock import patch
  from ros_stubs import install,Node
  install()
  from faisal_ghost_stage3 import node as adapter
  self.adapter=adapter;self.clock=[1.];self.old_time=adapter.time
  adapter.time=NS(monotonic=lambda:self.clock[0])
  self.env=patch.dict(os.environ,{},clear=True);self.env.start()
  self.preset=patch.object(Node,'test_preset','fast');self.preset.start()
  self.node=adapter.GhostController()
 def tearDown(self):
  self.node.min_time.close();self.node.optimizer.close()
  self.node.profile_worker.shutdown(wait=True,cancel_futures=True);self.node.telemetry.close()
  self.preset.stop();self.env.stop();self.adapter.time=self.old_time
 def sensors(self):
  from types import SimpleNamespace as NS
  from ros_stubs import odom
  a=np.linspace(-2.35,2.35,819)
  self.node.on_scan(NS(ranges=np.full(819,25.),angle_min=a[0],angle_increment=a[1]-a[0],range_max=25.))
  self.node.on_odom(odom((0.,0.,0.)))
 def test_fast_default_is_sensor_only_and_race_settings_are_consistent(self):
  self.assertIsNotNone(self.node.explorer)
  self.assertEqual(self.node.exploration_limit,8.)
  self.assertEqual(self.node.race_limit,18.)
  self.assertEqual(self.node.get_parameter('preview_acceleration').value,5.2)
  self.assertEqual(self.node.profile_budgets,dict(lateral=14.,acceleration=8.5,braking=8.5,combined=15.5,delay=.03))
  self.assertIsNone(self.node.line)
  self.assertEqual(len(self.node.publishers),1)
 def test_fresh_input_starts_and_diagnostics_are_finite(self):
  self.sensors();self.node.control()
  self.assertGreater(self.node.pub.messages[-1].drive.speed,0.)
  row=self.node.last_speed_telemetry
  self.assertEqual(row['exploration_algorithm'],'adaptive')
  self.assertEqual(row['exploration_lateral_budget'],3.5)
  self.assertTrue(np.isfinite(row['control_interval_ms']))
 def test_stale_odometry_stops_and_recovers(self):
  self.sensors();self.node.control();self.clock[0]+=1.
  self.node.scan_time=self.clock[0];self.node.control()
  self.assertEqual(self.node.pub.messages[-1].drive.speed,0.)
  self.sensors();self.node.control()
  self.assertGreater(self.node.pub.messages[-1].drive.speed,0.)
 def test_recovery_uses_preserved_slow_fallback(self):
  from types import SimpleNamespace as NS
  self.sensors();self.node.on_collision(NS(data=True));self.node.control()
  self.assertLessEqual(self.node.pub.messages[-1].drive.speed,.8)
  self.assertEqual(self.node.planner.safe_lateral,2.6)
  self.clock[0]+=2.;self.sensors();self.node.control()
  self.assertGreater(self.node.pub.messages[-1].drive.speed,0.)

if __name__=='__main__':unittest.main()
