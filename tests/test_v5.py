"""Domain, transport, projection and provisional-data regressions for V5."""
import sys,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src/faisal_ghost_stage3'))
from faisal_ghost_stage3.min_time import MinTimeLap,save_plan,load_plan
from faisal_ghost_stage3.vehicle_prediction import derivative
from faisal_ghost_stage3.practice_optimizer import encode_cells,decode_cells,cyclic_envelope,PracticeOptimizer
from faisal_ghost_stage3.closure import connector,matches_driven_loop
from faisal_ghost_stage3.velocity_profile import CapabilityEstimator

class V5Tests(unittest.TestCase):
 def loop(self):
  a=np.arange(800)*2*np.pi/800
  p=np.column_stack([20*np.cos(a),20*np.sin(a)])
  v=np.sqrt(36+10*np.sin(a));return MinTimeLap(p,v),a
 def test_public_velocity_sample_stays_physical(self):
  line,_=self.loop();line.command_feedforward=True
  np.testing.assert_allclose(line.sample([0.],0,True),[line.velocity[0]])
  self.assertGreater(line.command_sample([0.],0)[0],line.velocity[0])
 def test_inverse_servo_recovers_planned_acceleration_and_braking(self):
  line,a=self.loop();line.command_feedforward=True
  for i in (0,400):
   v=line.velocity[i];u=line.command_sample([0.],i)[0]
   z=np.array([.17145,0.,0.,v,0.,0.,0.])
   actual=derivative(z,0.,u)[3]
   self.assertAlmostEqual(actual,.25*np.cos(a[i]),delta=.003)
 def test_feedforward_does_not_modify_saved_physical_envelope(self):
  line,_=self.loop();original=line.velocity.copy();line.command_sample([0.,2.],0)
  with tempfile.TemporaryDirectory() as directory:
   result=dict(points=line.points,speed=line.velocity,nominal_speed=line.velocity,predicted_seconds=50.)
   save_plan(Path(directory),'validated_min_time.npz',result,True,50.)
   loaded=load_plan(Path(directory),18.)
   self.assertIsNotNone(loaded);np.testing.assert_allclose(loaded.velocity,original)
  np.testing.assert_array_equal(line.velocity,original)
 def test_feedforward_sees_inplace_safety_cap_change(self):
  line,_=self.loop();line.command_feedforward=True
  before=line.command_sample([0.],0)[0];line.sector_caps[:]*=.8
  self.assertLess(line.command_sample([0.],0)[0],before)
 def test_continuous_projection_has_no_waypoint_jump(self):
  a=np.arange(500)*2*np.pi/500;p=np.column_stack([10*np.cos(a),10*np.sin(a)])
  line=MinTimeLap(p,np.full(500,5.));edge=p[1]-p[0]
  pose1=p[0]+.49*edge;pose2=p[0]+.51*edge
  heading=float(np.arctan2(edge[1],edge[0]))
  line.guide((*pose1,heading),5.);first=line.sample([0.],line.index)[0]
  line.guide((*pose2,heading),5.);second=line.sample([0.],line.index)[0]
  self.assertLess(np.linalg.norm(second-first),.025*np.linalg.norm(edge))
 def test_compiled_legacy_envelope_matches_original_sweeps(self):
  rng=np.random.default_rng(8);v=rng.uniform(1.,12.,300);ds=rng.uniform(.1,.4,300);expected=v.copy()
  for _ in range(4):
   for i in range(len(v)-1,-1,-1):
    j=(i+1)%len(v);expected[i]=min(expected[i],np.sqrt(expected[j]**2+7*ds[i]))
   for i in range(len(v)):
    j=(i+1)%len(v);expected[j]=min(expected[j],np.sqrt(expected[i]**2+6*ds[i]))
  np.testing.assert_allclose(cyclic_envelope(v,ds,3.,3.5),expected,rtol=1e-12,atol=1e-12)
 def road(self):
  x,y=np.meshgrid(np.arange(-1.,20.,.075),np.arange(-1.1,1.11,.075))
  free=np.unique(encode_cells(np.column_stack([x.ravel(),y.ravel()])))
  x=np.arange(-2.,22.,.1);occupied=np.vstack([np.column_stack([x,np.full(len(x),s)]) for s in (-1.2,1.2)])
  return free,occupied
 def test_closure_requires_visible_observed_body_clearance(self):
  free,occupied=self.road()
  self.assertIsNotNone(connector((0.,0.,0.),(10.,0.,0.),free,occupied))
  self.assertIsNone(connector((0.,0.,np.pi),(10.,0.,0.),free,occupied))
  self.assertIsNone(connector((0.,0.,0.),(10.,0.,0.),free,np.vstack([occupied,[5.,0.]])))
 def test_unknown_closure_gap_is_rejected(self):
  free,occupied=self.road();xy=decode_cells(free);free=free[(xy[:,0]<4.)|(xy[:,0]>6.)]
  self.assertIsNone(connector((0.,0.,0.),(10.,0.,0.),free,occupied))
 def test_prefetch_is_confirmed_against_actually_driven_link(self):
  p=np.column_stack([np.linspace(0,10,80),np.zeros(80)])
  self.assertTrue(matches_driven_loop(p,p[20:],20))
  wrong=p[20:].copy();wrong[:,1]+=1.
  self.assertFalse(matches_driven_loop(p,wrong,20))
 def test_invalidated_optimizer_job_never_writes(self):
  with tempfile.TemporaryDirectory() as directory:
   worker=PracticeOptimizer(True,Path(directory));worker.invalidate()
   try:
    with patch.object(Path,'open',side_effect=AssertionError('stale job wrote data')):worker._optimize(np.zeros((100,2)),0)
    self.assertFalse(worker.saved)
   finally:worker.close()
 def test_braking_transients_do_not_become_capability_limits(self):
  estimate=CapabilityEstimator()
  for i in range(60):
   v=10.-.06*i;command=v if i%3==2 else 0.
   estimate.observe(1.+.04*i,(v,0.,0.),command)
  self.assertEqual(len(estimate.brake),0)
  self.assertEqual(estimate.effective(6.,8.5),(6.,8.5))
 def test_persistent_weak_braking_lowers_budget(self):
  estimate=CapabilityEstimator()
  for i in range(35):estimate.observe(1.+.04*i,(10.-.16*i,0.,0.),0.)
  self.assertGreaterEqual(len(estimate.brake),20)
  self.assertAlmostEqual(estimate.effective(6.,8.5)[1],3.6,delta=.01)
 def test_setpoint_slew_does_not_raise_physical_actuator_rate(self):
  z=np.array([.17145,0.,0.,4.,0.,0.,0.]);h=.002
  for i in range(300):
   command=.4189 if (i//20)%2 else -.4189;previous=z[2]
   a=derivative(z,command,4.);b=derivative(z+.5*h*a,command,4.);c=derivative(z+.5*h*b,command,4.);d=derivative(z+h*c,command,4.)
   z+=h/6.*(a+2*b+2*c+d)
   self.assertLessEqual(abs(z[2]-previous)/h,3.2+1e-7)

class V5AdapterRulesTests(unittest.TestCase):
 def test_provisional_loop_cannot_activate_before_measured_confirmation(self):
  import os
  from ros_stubs import install,Node
  install()
  from faisal_ghost_stage3 import node as adapter
  with patch.dict(os.environ,{},clear=True),patch.object(Node,'test_preset','fast'):
   node=adapter.GhostController()
  try:
   node.phase='EXPLORE';node.optimizer.saved=True;node.prefetch_link=np.zeros((2,2));node.prefetch_verified=False
   with patch.object(adapter,'load_optimized',side_effect=AssertionError('unconfirmed loop activated')):node.activate_if_ready()
   self.assertEqual(node.phase,'EXPLORE')
  finally:
   node.min_time.close();node.optimizer.close();node.profile_worker.shutdown(wait=True,cancel_futures=True);node.telemetry.close()
 def test_legacy_braking_observations_are_not_requalified_silently(self):
  import json
  with tempfile.TemporaryDirectory() as directory:
   (Path(directory)/'velocity_capabilities.json').write_text(json.dumps(dict(schema=1,accel_observations=[],brake_observations=[4.]*30)))
   estimate=CapabilityEstimator();self.assertTrue(estimate.load(Path(directory)))
   self.assertEqual(estimate.brake,[]);self.assertEqual(estimate.effective(6.,8.5),(6.,8.5))

if __name__=='__main__':unittest.main()
