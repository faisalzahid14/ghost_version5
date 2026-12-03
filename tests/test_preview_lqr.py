import sys,unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
from scipy.spatial import cKDTree
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src/faisal_ghost_stage3'))
from faisal_ghost_stage3.preview_lqr import PreviewLQR

class PreviewTests(unittest.TestCase):
    def solver(self):
        s=PreviewLQR(braking=6.)
        s.full_reference=np.column_stack([np.linspace(0.,22.,221),np.zeros(221)])
        s.full_speeds=np.full(221,6.)
        return s
    def test_straight_preview_is_finite_and_respects_acceleration(self):
        s=self.solver();tree=cKDTree([[100.,100.]])
        delta,speed,margin,cost=s.solve((4.,0.,0.),0.,s.full_reference[:24],np.full(24,6.),tree)
        self.assertTrue(np.isfinite([delta,speed,margin,cost]).all())
        self.assertAlmostEqual(delta,0.,places=5);self.assertLessEqual(speed,5.)
        self.assertTrue(s.last_feasible);self.assertEqual(s.mode,'preview_lqr')
    def test_preview_obstacle_invokes_existing_mpc(self):
        s=self.solver();tree=cKDTree([[.30,0.]])
        with patch.object(s.fallback,'solve',return_value=(0.,.5,.1,1.)) as fallback:
            s.fallback.last_feasible=True
            _,speed,_,_=s.solve((4.,0.,0.),0.,s.full_reference[:24],np.full(24,6.),tree)
            fallback.assert_called_once();self.assertEqual(speed,.5)
            self.assertEqual(s.mode,'dynamic_mpc_fallback')
    def test_nonfinite_reference_rejected(self):
        s=self.solver();s.full_reference[0,0]=np.nan
        with self.assertRaises(ValueError):s.solve((4.,0.,0.),0.,np.zeros((24,2)),np.full(24,6.),cKDTree([[100.,100.]]))

    def test_fast_entry_preset_defaults(self):
        import os
        from ros_stubs import install,Node
        install()
        from faisal_ghost_stage3.node import GhostController
        with patch.dict(os.environ,{},clear=True),patch.object(Node,'test_preset','fast'):
            node=GhostController()
            try:
                self.assertEqual(node.race_limit,18.)
                self.assertEqual(node.get_parameter('trajectory_tracking').value,'preview_lqr')
                self.assertEqual(node.braking,8.5)
                self.assertEqual(node.profile_budgets['lateral'],14.)
                self.assertTrue(node.min_time_enabled)
                self.assertFalse(node.sector_learning)
            finally:
                node.min_time.close();node.profile_worker.shutdown(wait=True)
                node.optimizer.close();node.telemetry.close()
