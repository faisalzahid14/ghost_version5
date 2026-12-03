import json,math,sys,tempfile,unittest
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src/faisal_ghost_stage3'))
from faisal_ghost_stage3.velocity_profile import plan_velocity,route_curvature,CapabilityEstimator

class VelocityProfileTests(unittest.TestCase):
    def ellipse(self):
        t=np.linspace(0,2*np.pi,180,endpoint=False)
        return np.column_stack([20*np.cos(t),8*np.sin(t)])
    def test_all_closed_edges_obey_combined_limits(self):
        p=self.ellipse()
        v,data,metadata=plan_velocity(p,11.,5.,6.,4.,8.,.1)
        ds=np.linalg.norm(np.roll(p,-1,axis=0)-p,axis=1)
        ay=abs(route_curvature(p))*v*v
        reserve=np.sqrt(1-(ay/8.)**2)
        reserve=np.minimum(reserve,np.roll(reserve,-1))
        demand=(np.roll(v,-1)**2-v*v)/(2*ds)
        power=np.minimum(6.,9.51*np.minimum(1.,7.319/v))
        self.assertTrue(np.all(demand<=power*reserve+1e-6))
        self.assertTrue(np.all(-demand<=4.*reserve+1e-6))
        self.assertTrue(np.all(ay<=5.+1e-6))
        self.assertLessEqual(v.max(),11.)
    def test_periodic_seam_duplicate_matches_first(self):
        p=self.ellipse();closed=np.vstack([p,p[0]])
        v,_,_=plan_velocity(closed)
        self.assertEqual(len(v),len(closed))
        self.assertEqual(v[-1],v[0])
    def test_delay_does_not_compound_at_each_sample(self):
        p=self.ellipse()
        v0,_,_=plan_velocity(p,11.,5.,6.,4.,8.,0.)
        v,_,_=plan_velocity(p,11.,5.,6.,4.,8.,.1)
        self.assertTrue(np.all(v<=v0+1e-6))
        self.assertGreater(v.max(),v.min()*1.2)
    def test_constant_radius_uses_curvature_not_steering(self):
        t=np.linspace(0,2*np.pi,100,endpoint=False)
        p=12*np.column_stack([np.cos(t),np.sin(t)])
        v,_,_=plan_velocity(p,11.,5.,6.,4.,8.,.1)
        self.assertLess(np.ptp(v),1e-6)
        self.assertAlmostEqual(v[0],math.sqrt(60.),places=5)
    def test_invalid_budgets_and_geometry_rejected(self):
        for kwargs in [dict(lateral=float('nan')),dict(delay=-1.),dict(combined=4.),dict(acceleration=12.)]:
            with self.assertRaises(ValueError):plan_velocity(self.ellipse(),**kwargs)
        with self.assertRaises(ValueError):plan_velocity(np.zeros((40,2)))
    def test_low_excitation_never_relabels_grip(self):
        c=CapabilityEstimator()
        for i in range(100):c.observe(i*.04,(5.,0.,0.),5.)
        d=c.snapshot()
        self.assertFalse(d['accel_reliable']);self.assertFalse(d['grip_identified'])
        self.assertFalse(d['delay_identified'])
        self.assertEqual(c.effective(6.,4.),(6.,4.))
    def test_measurements_can_only_lower_requested_budgets(self):
        c=CapabilityEstimator();c.accel=[3.]*25;c.brake=[4.]*25
        a,b=c.effective(6.,4.)
        self.assertAlmostEqual(a,2.4);self.assertAlmostEqual(b,3.6)
        self.assertEqual(c.effective(2.,2.),(2.,2.))
    def test_capability_atomic_roundtrip_and_corrupt_fallback(self):
        c=CapabilityEstimator();c.accel=[5.]*25;c.brake=[8.]*25
        with tempfile.TemporaryDirectory() as folder:
            c.save(folder)
            d=CapabilityEstimator();self.assertTrue(d.load(folder));self.assertEqual(c.effective(6.,4.),d.effective(6.,4.))
            (Path(folder)/'velocity_capabilities.json').write_text('bad')
            self.assertFalse(CapabilityEstimator().load(folder))
            self.assertFalse((Path(folder)/'velocity_capabilities.json.tmp').exists())

    def test_node_legacy_mode_matches_v1_and_does_not_change_mpc(self):
        import os
        from unittest.mock import patch
        from ros_stubs import install,Node
        install()
        from faisal_ghost_stage3 import node as adapter
        from faisal_ghost_stage3.practice_optimizer import speed_profile
        original=Node.declare_parameter
        def declare(self,key,value):
            return original(self,key,'legacy' if key=='velocity_mode' else value)
        with tempfile.TemporaryDirectory() as folder:
            t=np.linspace(0,2*np.pi,400,endpoint=False)
            points=12*np.column_stack([np.cos(t),np.sin(t)])
            np.savez_compressed(Path(folder)/'optimized_lap.npz',schema=1,points=points,speed=np.full(len(points),5.))
            with patch.dict(os.environ,{'F1TENTH_MODE':'race','F1TENTH_DATA_DIR':folder},clear=True),patch.object(Node,'declare_parameter',declare):
                n=adapter.GhostController()
            np.testing.assert_array_equal(n.line.velocity,speed_profile(n.line.points,n.race_limit,n.lateral,4.,n.braking))
            self.assertEqual(n.race_controller.solver.lateral,5.)
            self.assertEqual(n.race_controller.solver.horizon,1.2)
            self.assertEqual(n.profile_status,'legacy')
            n.profile_worker.shutdown(wait=True);n.telemetry.close()

    def test_native_capabilities_never_write_official_data(self):
        import os
        from unittest.mock import patch
        from ros_stubs import install,odom
        install()
        from faisal_ghost_stage3 import node as adapter
        with tempfile.TemporaryDirectory() as folder,tempfile.TemporaryDirectory() as scratch:
            t=np.linspace(0,2*np.pi,400,endpoint=False)
            points=12*np.column_stack([np.cos(t),np.sin(t)])
            path=Path(folder)/'optimized_lap.npz'
            np.savez_compressed(path,schema=1,points=points,speed=np.full(len(points),5.))
            before=path.read_bytes()
            with patch.dict(os.environ,{'F1TENTH_MODE':'race','F1TENTH_DATA_DIR':folder,'F1TENTH_TMP_DIR':scratch},clear=True):
                n=adapter.GhostController()
            n.on_odom(odom((12.,0.,np.pi/2),3.))
            n.profile_worker.shutdown(wait=True);n.telemetry.close()
            self.assertEqual(path.read_bytes(),before)
            self.assertEqual({p.name for p in Path(folder).iterdir()},{'optimized_lap.npz'})
