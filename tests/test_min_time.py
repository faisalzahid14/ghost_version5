import json,sys,tempfile,unittest
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src/faisal_ghost_stage3'))
from faisal_ghost_stage3.min_time import velocity_kernel,validate_profile,MinTimeLap,save_plan,load_plan
from faisal_ghost_stage3.velocity_profile import plan_velocity
from faisal_ghost_stage3.sectors import SectorLearner

class MinTimeTests(unittest.TestCase):
    def circle(self):
        t=np.linspace(0,2*np.pi,180,endpoint=False)
        return 12*np.column_stack([np.cos(t),np.sin(t)])
    def test_numba_matches_v2_physics(self):
        p=self.circle()
        a,_,_=plan_velocity(p,9.,5.25,6.,4.,8.,.1)
        b,_,_,_=velocity_kernel(p,9.,5.25,6.,4.,8.,.1,np.full(len(p),9.))
        np.testing.assert_allclose(a,b,rtol=1e-6,atol=1e-6)
        self.assertTrue(validate_profile(p,b,5.25,6.,4.,8.))
    def test_nonuniform_cyclic_sample_continuity(self):
        p=self.circle();line=MinTimeLap(p,np.full(len(p),4.))
        np.testing.assert_allclose(line.sample([0.,line.length],0)[0],line.sample([0.,line.length],0)[1])
        self.assertEqual(line.sample([0.],0,True)[0],4.)
    def test_unvalidated_candidate_never_loaded_as_official(self):
        p=self.circle();r=dict(points=p,speed=np.full(len(p),4.),predicted_seconds=20.)
        with tempfile.TemporaryDirectory() as d:
            save_plan(d,'validated_min_time.npz',r,False)
            self.assertIsNone(load_plan(d))
            save_plan(d,'validated_min_time.npz',r,True,20.)
            self.assertIsNotNone(load_plan(d))
            (Path(d)/'validated_min_time.npz').write_bytes(b'broken')
            self.assertIsNone(load_plan(d))
    def test_sector_unsafe_reduces_only_local_sector(self):
        s=SectorLearner(self.circle());previous=s.pace.copy()
        i=s.observe(s.anchors[0],4.,4.,.4,0.,1.,0.,.2,False)
        self.assertLess(s.pace[i],previous[i]);self.assertEqual(np.count_nonzero(s.pace!=previous),1)
    def test_stable_sector_pace_increases_but_stays_bounded(self):
        s=SectorLearner(self.circle())
        for _ in range(8):s.observe(s.anchors[0],4.,4.,.02,0.,1.,.01,.4,False)
        old=s.pace[0];s.finish_lap()
        self.assertGreater(s.pace[0],old);self.assertLessEqual(s.pace.max(),1.)
        self.assertGreater(s.validated[0],.85)
    def test_sector_caps_do_not_exceed_physical_profile(self):
        s=SectorLearner(self.circle())
        caps=s.caps(self.circle(),np.full(len(self.circle()),9.))
        self.assertTrue(np.all(caps<=9.))
    def test_unsafe_sector_cannot_be_promoted_by_clean_other_sectors(self):
        s=SectorLearner(self.circle())
        for _ in range(8):s.observe(s.anchors[0],4.,4.,.5,0.,1.,0.,.01,True)
        before=s.pace[0];s.finish_lap()
        self.assertEqual(s.pace[0],before);self.assertLessEqual(s.validated[0],.85)

    def test_corrupt_sector_state_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            (Path(d)/'sector_learning.npz').write_bytes(b'bad zip')
            s=SectorLearner(self.circle())
            self.assertFalse(s.load(d))
            np.testing.assert_allclose(s.pace,.97)
    def test_sector_atomic_roundtrip_uses_validated_pace(self):
        with tempfile.TemporaryDirectory() as d:
            s=SectorLearner(self.circle());s.validated[:]=.90;s.pace[:]=.99;s.save(d)
            fresh=SectorLearner(self.circle());self.assertTrue(fresh.load(d))
            np.testing.assert_allclose(fresh.pace,.90)
            self.assertFalse((Path(d)/'sector_learning.npz.tmp').exists())
    def test_loaded_plan_rejects_nonphysical_raw_speed_before_clipping(self):
        with tempfile.TemporaryDirectory() as d:
            save_plan(d,'validated_min_time.npz',dict(points=self.circle(),speed=np.full(180,21.)),True)
            self.assertIsNone(load_plan(d,9.))

    def test_failed_async_optimization_keeps_prior(self):
        from concurrent.futures import Future
        from faisal_ghost_stage3.min_time import PracticeRacing
        worker=PracticeRacing(None,False,9.,dict(lateral=5.25,acceleration=6.,braking=4.,combined=8.,delay=.1))
        worker.last_result={'prior':True};worker.future=Future();worker.future.set_exception(ValueError('invalid corridor'))
        self.assertIsNone(worker.poll());self.assertEqual(worker.last_result,{'prior':True})
        self.assertIn('kept_previous',worker.status);worker.close()
    def test_official_validation_never_persists(self):
        from unittest.mock import patch
        from faisal_ghost_stage3.min_time import PracticeRacing
        worker=PracticeRacing(None,False,9.,dict(lateral=5.25,acceleration=6.,braking=4.,combined=8.,delay=.1))
        with patch('faisal_ghost_stage3.min_time.save_plan',side_effect=AssertionError('official write')):
            worker.validated(MinTimeLap(self.circle(),np.full(180,4.)),SectorLearner(self.circle()),20.)
            self.assertIsNone(worker.save_future)
        worker.close()
    def test_disabled_sector_adaptation_does_not_silently_reduce_caps(self):
        s=SectorLearner(self.circle(),adaptation_enabled=False)
        original=s.pace.copy()
        for _ in range(10):s.observe(s.anchors[0],4.,4.,.3,.4,8.,.2,.04,True)
        np.testing.assert_array_equal(s.pace,original)
        np.testing.assert_array_equal(s.caps(self.circle(),np.full(180,6.),True),np.full(180,6.))
