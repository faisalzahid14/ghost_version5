import csv,hashlib,math,os,sys,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src/faisal_ghost_stage3'))
from faisal_ghost_stage3.speed_limits import (DEFAULT_MAX_SPEED,VEHICLE_MAX_SPEED,
    BENCHMARK_SPEEDS,validate_max_speed,restriction_names)
from faisal_ghost_stage3.speed_telemetry import SpeedTelemetry
from faisal_ghost_stage3.racing_mpc import RacingMPC
from faisal_ghost_stage3.practice_optimizer import speed_profile

class SpeedTests(unittest.TestCase):
    def test_defaults_and_all_requested_presets(self):
        self.assertEqual(DEFAULT_MAX_SPEED,9.)
        self.assertEqual(VEHICLE_MAX_SPEED,20.)
        self.assertEqual(BENCHMARK_SPEEDS,(9.,11.,13.,15.,17.))
        for value in BENCHMARK_SPEEDS:self.assertEqual(validate_max_speed(value),value)
    def test_invalid_limits_rejected(self):
        for value in [-1.,0.,20.1,float('nan'),float('inf')]:
            with self.assertRaises(ValueError):validate_max_speed(value)
            with self.assertRaises(ValueError):RacingMPC(value)
    def test_all_tied_limits_reported(self):
        self.assertEqual(restriction_names({'global':11.,'guide':7.,'preview':7.,'missing':None}),
                         ['guide','preview'])
    def test_periodic_profile_obeys_each_global_ceiling(self):
        t=np.linspace(0,2*np.pi,500,endpoint=False)
        circle=90*np.column_stack([np.cos(t),np.sin(t)])
        for value in BENCHMARK_SPEEDS:
            v=speed_profile(circle,value,5.,4.,4.)
            self.assertTrue(np.isfinite(v).all());self.assertLessEqual(v.max(),value+1e-9)
            self.assertGreater(v.max(),value-.05)
    def test_csv_uses_only_requested_scratch_and_closes(self):
        with tempfile.TemporaryDirectory() as root:
            logger=SpeedTelemetry(root)
            logger.record(dict(time_s=1.,command_speed_mps=11.,active_speed_restrictions='global_cap'))
            logger.close()
            rows=list(csv.DictReader((Path(root)/'ghost_speed_telemetry.csv').open()))
            self.assertEqual(len(rows),1);self.assertEqual(float(rows[0]['command_speed_mps']),11.)
    def test_absent_or_disabled_scratch_creates_nothing(self):
        a=SpeedTelemetry(None);self.assertIsNone(a.path);a.close()
        with tempfile.TemporaryDirectory() as root:
            a=SpeedTelemetry(root,False);a.record({});a.close()
            self.assertEqual(list(Path(root).iterdir()),[])
    def test_telemetry_budget_stops_logging_not_control(self):
        with tempfile.TemporaryDirectory() as root:
            a=SpeedTelemetry(root,max_bytes=1)
            for i in range(60):a.record({'time_s':i})
            a.close();self.assertIn('budget',a.error)
    def test_node_synchronizes_all_maxima_and_final_clip(self):
        from ros_stubs import install,odom,Node
        install()
        from faisal_ghost_stage3 import node as adapter
        original=Node.declare_parameter
        for value in BENCHMARK_SPEEDS:
            def declare(self,key,default):
                return original(self,key,value if key=='max_speed' else default)
            with patch.dict(os.environ,{},clear=True),patch.object(Node,'declare_parameter',declare):
                node=adapter.GhostController()
                self.assertEqual(node.race_limit,value)
                self.assertEqual(node.race_controller.limit,value)
                self.assertEqual(node.optimizer.max_speed,value)
                self.assertLessEqual(node.planner.local.max_speed,value)
                angles=np.linspace(-2.35,2.35,819)
                from types import SimpleNamespace as NS
                node.on_scan(NS(ranges=np.full(819,25.),angle_min=angles[0],angle_increment=angles[1]-angles[0],range_max=25.))
                node.on_odom(odom((0.,0.,0.)))
                node.planner.step=lambda *a,**kw:(0.,100.,'synthetic_test')
                node.control()
                self.assertEqual(node.pub.messages[-1].drive.speed,node.last_speed_telemetry['effective_cap_mps'])
                self.assertLessEqual(node.pub.messages[-1].drive.speed,value)
                self.assertEqual(node.last_speed_telemetry['raw_command_mps'],100.)
                self.assertIn('final_global_cap',node.speed_restrictions)
                node.telemetry.close()

    def test_live_speed_update_rejected_to_keep_limits_consistent(self):
        import types
        from types import SimpleNamespace as NS
        from ros_stubs import install,Node
        install()
        from faisal_ghost_stage3 import node as adapter
        messages=types.ModuleType('rcl_interfaces.msg');messages.SetParametersResult=NS
        modules={'rcl_interfaces':types.ModuleType('rcl_interfaces'),'rcl_interfaces.msg':messages}
        def capture(self,callback):self.speed_update_callback=callback
        with patch.dict(os.environ,{},clear=True),patch.dict(sys.modules,modules),patch.object(Node,'add_on_set_parameters_callback',capture,create=True):
            node=adapter.GhostController()
            response=node.speed_update_callback([NS(name='max_speed',value=17.)])
            self.assertFalse(response.successful)
            self.assertEqual(node.race_limit,9.)
            node.telemetry.close()
