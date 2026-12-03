import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src/faisal_ghost_stage3'))
from ros_stubs import install, odom
install()
from faisal_ghost_stage3 import node as adapter


class AdapterTests(unittest.TestCase):
    def setUp(self):
        self.clock = [1.0]
        adapter.time = NS(monotonic=lambda: self.clock[0])
        self.environment = patch.dict(os.environ, {}, clear=True)
        self.environment.start()
        self.node = adapter.GhostController()

    def tearDown(self):
        self.node.min_time.close()
        self.node.profile_worker.shutdown(wait=True,cancel_futures=True)
        self.node.telemetry.close()
        self.environment.stop()

    def fresh(self):
        angles = np.linspace(-2.35,2.35,819)
        self.node.on_scan(NS(ranges=np.full(819,25.),angle_min=angles[0],angle_increment=angles[1]-angles[0],range_max=25.))
        self.node.on_odom(odom((0.,0.,0.)))

    def test_single_drive_publisher_and_allowed_subscriptions(self):
        self.assertEqual([p.topic for p in self.node.publishers],['/drive'])
        self.assertEqual({s.topic for s in self.node.subscriptions},
                         {'/scan','/ego_racecar/odom','/ego_racecar/collision','/competition/lap_count','/competition/race_status'})

    def test_starts_on_sensor_data_without_learned_file(self):
        self.fresh();self.node.control()
        self.assertGreater(self.node.pub.messages[-1].drive.speed,0.)

    def test_scan_timeout_stops_and_new_scan_resumes(self):
        self.fresh();self.node.control()
        self.clock[0] += 1.; self.node.control()
        self.assertEqual(self.node.pub.messages[-1].drive.speed,0.)
        self.fresh();self.node.control()
        self.assertGreater(self.node.pub.messages[-1].drive.speed,0.)

    def test_collision_does_not_latch_or_exit(self):
        self.fresh(); self.node.on_collision(NS(data=True));self.node.control()
        self.assertGreater(self.node.pub.messages[-1].drive.speed,0.)
        self.assertLessEqual(self.node.pub.messages[-1].drive.speed,.8)
        self.clock[0] += 2;self.fresh();self.node.control()
        self.assertGreater(self.node.pub.messages[-1].drive.speed,0.)

    def test_corrupt_saved_data_falls_back_at_startup(self):
        with tempfile.TemporaryDirectory() as directory:
            (Path(directory)/'learned_lap.npz').write_bytes(b'bad')
            with patch.dict(os.environ,{'F1TENTH_MODE':'race','F1TENTH_DATA_DIR':directory}):
                self.node = adapter.GhostController()
            self.assertIsNone(self.node.line)
            self.fresh();self.node.control()
            self.assertGreater(self.node.pub.messages[-1].drive.speed,0.)

    def test_race_never_writes_while_driving_or_counting_laps(self):
        with patch.dict(os.environ,{'F1TENTH_MODE':'race'}):
            self.node = adapter.GhostController()
        with patch.object(Path,'open',side_effect=AssertionError('unexpected file open')):
            self.node.on_status(NS(data='RACING'))
            self.fresh();self.node.control();self.node.on_lap(NS(data=1));self.node.control()

    def test_practice_writes_correct_folder_on_completed_lap(self):
        with tempfile.TemporaryDirectory() as directory:
            with patch.dict(os.environ,{'F1TENTH_MODE':'practice','F1TENTH_DATA_DIR':directory}):
                self.node = adapter.GhostController()
            self.node.on_status(NS(data='RACING'))
            for a in np.linspace(0,2*np.pi,500,endpoint=False):
                self.clock[0] += .04
                self.node.on_odom(odom((10*np.cos(a),10*np.sin(a),a+np.pi/2)))
            self.node.on_lap(NS(data=1))
            self.assertTrue(self.node.memory.saved)
            self.assertTrue((Path(directory)/'learned_lap.npz').exists())

    def test_mapping_uses_interpolated_scan_timestamp_and_wraps_yaw(self):
        captured=[]
        self.node.optimizer.enabled=True
        self.node.optimizer.observe=lambda pose,scan,now:captured.append(tuple(pose))
        a=odom((0.,0.,3.1));a.header=NS(stamp=NS(sec=10,nanosec=0))
        b=odom((1.,0.,-3.1));b.header=NS(stamp=NS(sec=10,nanosec=100000000))
        self.node.on_odom(a);self.node.on_odom(b)
        scan=NS(header=NS(stamp=NS(sec=10,nanosec=50000000)))
        self.node.on_scan(scan)
        self.assertEqual(len(captured),1)
        self.assertAlmostEqual(captured[0][0],.5)
        self.assertAlmostEqual(abs(captured[0][2]),np.pi)

    def test_switches_automatically_only_after_complete_optimized_file(self):
        with tempfile.TemporaryDirectory() as directory:
            with patch.dict(os.environ,{'F1TENTH_MODE':'practice','F1TENTH_DATA_DIR':directory}):
                self.node=adapter.GhostController()
            self.assertEqual(self.node.phase,'EXPLORE')
            self.node.activate_if_ready()
            self.assertEqual(self.node.phase,'EXPLORE')
            t=np.linspace(0,2*np.pi,500,endpoint=False)
            points=10*np.column_stack([np.cos(t),np.sin(t)])
            np.savez_compressed(Path(directory)/'optimized_lap.npz',schema=1,points=points,speed=np.full(len(points),6.))
            self.node.optimizer.saved=True
            self.node.activate_if_ready()
            self.assertEqual(self.node.phase,'RACE_MPC')
            self.assertFalse(self.node.optimizer.enabled)  # Default retains the baseline strategy.
            self.assertTrue(self.node.line.race_profile)
            self.node.optimizer.close()

    def test_empty_official_run_learns_only_in_scratch(self):
        with tempfile.TemporaryDirectory() as data,tempfile.TemporaryDirectory() as scratch:
            with patch.dict(os.environ,{'F1TENTH_MODE':'race','F1TENTH_DATA_DIR':data,'F1TENTH_TMP_DIR':scratch}):
                self.node=adapter.GhostController()
            self.assertEqual(self.node.mode,'race')
            self.assertTrue(self.node.learning_in_tmp)
            self.assertEqual(self.node.memory.directory,Path(scratch))
            self.node.on_status(NS(data='RACING'))
            for i in range(30):self.node.memory.observe([i*.2,0],i*.2)
            self.assertEqual(list(Path(data).iterdir()),[])
            self.assertTrue((Path(scratch)/'partial_lap.npz').exists())
            self.node.optimizer.close()


if __name__=='__main__':unittest.main(verbosity=2)
