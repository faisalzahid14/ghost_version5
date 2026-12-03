import sys,tempfile,unittest
from unittest.mock import patch
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src/faisal_ghost_stage3'))
from faisal_ghost_stage3.practice_optimizer import (CELL,encode_cells,decode_cells,contains,
    optimize_corridor,speed_profile,load_optimized,PracticeOptimizer)


class OptimizerTests(unittest.TestCase):
    def test_negative_coordinate_grid_roundtrip_and_unknown(self):
        xy=np.array([[-20.,-3.],[0.,0.],[4.,-11.]])
        keys=np.unique(encode_cells(xy))
        self.assertTrue(contains(keys,xy).all())
        self.assertFalse(contains(keys,[[100,100]])[0])
        self.assertTrue(contains(keys,decode_cells(keys)).all())

    def test_synthetic_corridor_constrained_smoothing(self):
        axis=np.arange(-12.5,12.51,CELL)
        x,y=np.meshgrid(axis,axis)
        points=np.column_stack([x.ravel(),y.ravel()])
        radius=np.linalg.norm(points,axis=1)
        free=np.unique(encode_cells(points[(radius>8)&(radius<12)]))
        t=np.linspace(0,2*np.pi,1500,endpoint=False)
        occupied=np.unique(encode_cells(np.vstack([r*np.column_stack([np.cos(t),np.sin(t)]) for r in (8,12)])))
        t=np.linspace(0,2*np.pi,500,endpoint=False)
        r=10+.25*np.sin(5*t)
        recorded=r[:,None]*np.column_stack([np.cos(t),np.sin(t)])
        result=optimize_corridor(recorded,free,occupied)
        self.assertLess(result['curvature_after'],result['curvature_before'])
        self.assertGreaterEqual(result['min_observed_body_margin'],.1-1e-8)
        self.assertTrue(contains(free,result['points']).all())
        self.assertLessEqual(result['speed'].max(),6)

    def test_refinement_keeps_last_valid_candidate(self):
        import faisal_ghost_stage3.practice_optimizer as module
        first=dict(points=np.ones((40,2)),curvature_before=10.,curvature_after=8.,
                   predicted_lap_seconds=30.)
        better=dict(points=np.zeros((40,2)),curvature_before=8.,curvature_after=6.,
                    predicted_lap_seconds=29.)
        with patch.object(module,'_optimize_corridor_pass',side_effect=[first,better,ValueError('unknown space')]):
            result=module.optimize_corridor([],[],[])
        self.assertEqual(result['refinement_passes'],2)
        self.assertEqual(result['curvature_before'],10.)
        self.assertEqual(result['curvature_after'],6.)
        np.testing.assert_array_equal(result['points'],better['points'])

    def test_refinement_rejects_slower_candidate(self):
        import faisal_ghost_stage3.practice_optimizer as module
        first=dict(points=np.ones((40,2)),curvature_before=10.,curvature_after=8.,
                   predicted_lap_seconds=30.)
        slower=dict(points=np.zeros((40,2)),curvature_before=8.,curvature_after=6.,
                    predicted_lap_seconds=33.)
        with patch.object(module,'_optimize_corridor_pass',side_effect=[first,slower]):
            result=module.optimize_corridor([],[],[])
        self.assertEqual(result['refinement_passes'],1)
        self.assertEqual(result['curvature_after'],8.)

    def test_insufficient_observations_do_not_create_route(self):
        t=np.linspace(0,2*np.pi,500,endpoint=False)
        points=10*np.column_stack([np.cos(t),np.sin(t)])
        with self.assertRaises(ValueError): optimize_corridor(points,np.array([],dtype=np.uint64),np.array([],dtype=np.uint64))

    def test_cyclic_accel_brake_profile(self):
        t=np.linspace(0,2*np.pi,500,endpoint=False)
        points=np.column_stack([12*np.cos(t),5*np.sin(t)])
        v=speed_profile(points)
        ds=np.linalg.norm(np.roll(points,-1,axis=0)-points,axis=1)
        self.assertTrue(np.all(np.roll(v,-1)**2<=v**2+5*ds+1e-7))
        self.assertTrue(np.all(v**2<=np.roll(v,-1)**2+5*ds+1e-7))

    def test_race_worker_disabled_and_bad_optimized_file_fallback(self):
        with tempfile.TemporaryDirectory() as directory:
            worker=PracticeOptimizer(False,directory)
            self.assertIsNone(worker.executor)
            self.assertIsNone(load_optimized(directory))
            (Path(directory)/'optimized_lap.npz').write_bytes(b'bad')
            self.assertIsNone(load_optimized(directory))

if __name__=='__main__':unittest.main(verbosity=2)
