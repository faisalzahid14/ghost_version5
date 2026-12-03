"""One ROS entry point; simulator and ROS networking are platform-owned."""
import math
import os
import time
from concurrent.futures import ThreadPoolExecutor
from time import perf_counter
from collections import deque
from bisect import bisect_left

import numpy as np
import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from ackermann_msgs.msg import AckermannDriveStamped
from nav_msgs.msg import Odometry
from sensor_msgs.msg import LaserScan
from std_msgs.msg import Bool, Int32, String

from .core import LocalPlanner, PracticeMemory
from .mpc import PredictivePlanner
from .practice_optimizer import PracticeOptimizer,load_optimized,speed_profile
from .racing_mpc import RacingMPC
from .speed_limits import DEFAULT_MAX_SPEED,VEHICLE_MAX_SPEED,validate_max_speed,restriction_names
from .speed_telemetry import SpeedTelemetry
from .velocity_profile import plan_velocity,CapabilityEstimator,route_curvature
from .min_time import PracticeRacing,MinTimeLap,load_plan,velocity_kernel,validate_profile
from .sectors import SectorLearner


class GhostController(Node):
    def __init__(self):
        super().__init__('faisal_ghost_stage3')
        self.declare_parameter('racing_preset','fast')
        preset=str(self.get_parameter('racing_preset').value)
        if preset not in ('fast','baseline'):raise ValueError('Invalid racing_preset')
        fast=preset=='fast'
        self.declare_parameter('max_speed',18.0 if fast else DEFAULT_MAX_SPEED)
        self.declare_parameter('exploration_speed',8.0 if fast else 6.0)
        self.declare_parameter('exploration_mode','adaptive' if fast else 'legacy')
        self.declare_parameter('exploration_lateral_accel',3.5)
        self.declare_parameter('exploration_braking',3.5)
        self.declare_parameter('exploration_acceleration',3.0)
        self.declare_parameter('race_lateral_accel',14.0 if fast else 5.0)
        self.declare_parameter('race_braking',8.5 if fast else 4.0)
        self.declare_parameter('race_horizon',1.2)
        self.declare_parameter('mpc_horizon', 1.0)
        self.declare_parameter('use_mpc', True)
        self.declare_parameter('use_optimized_route', True)
        self.declare_parameter('trajectory_tracking','preview_lqr' if fast else 'mpc')
        self.declare_parameter('preview_acceleration',5.2 if fast else 4.755)
        self.declare_parameter('velocity_feedforward',fast)
        self.declare_parameter('feedback_command_rate',6.4 if fast else 1.5)
        self.declare_parameter('speed_telemetry',True)
        self.declare_parameter('velocity_mode','optimized')
        self.declare_parameter('profile_lateral_accel',14.0 if fast else 5.25)
        self.declare_parameter('profile_acceleration',8.5 if fast else 6.0)
        self.declare_parameter('profile_braking',8.5 if fast else 4.0)
        self.declare_parameter('profile_combined_accel',15.5 if fast else 8.0)
        self.declare_parameter('profile_actuator_delay',.03 if fast else .10)
        self.declare_parameter('profile_use_measurements',True)
        self.declare_parameter('min_time_enabled',fast)
        self.declare_parameter('trajectory_budget_s',6.0)
        self.declare_parameter('sector_learning',not fast)
        self.mode=os.environ.get('F1TENTH_MODE','race')
        self.race_limit=validate_max_speed(self.get_parameter('max_speed').value)
        self.lateral=float(self.get_parameter('race_lateral_accel').value)
        self.braking=float(self.get_parameter('race_braking').value)
        self.exploration_limit=float(self.get_parameter('exploration_speed').value)
        limits=[self.race_limit,self.lateral,self.braking,self.exploration_limit]
        if not np.isfinite(limits).all() or not (.5<=self.race_limit<=20. and .5<=self.exploration_limit<=8. and .5<=self.lateral<=14. and .5<=self.braking<=9.51):
            raise ValueError('Invalid exploration/race speed or acceleration limits')
        self.exploration_limit=min(self.exploration_limit,self.race_limit)
        self.telemetry=SpeedTelemetry(os.environ.get('F1TENTH_TMP_DIR'),bool(self.get_parameter('speed_telemetry').value))
        self.telemetry_status_last=''
        self.velocity_mode=str(self.get_parameter('velocity_mode').value)
        if self.velocity_mode not in ('legacy','optimized'):raise ValueError('Invalid velocity_mode')
        self.profile_budgets=dict(lateral=float(self.get_parameter('profile_lateral_accel').value),
            acceleration=float(self.get_parameter('profile_acceleration').value),
            braking=float(self.get_parameter('profile_braking').value),
            combined=float(self.get_parameter('profile_combined_accel').value),
            delay=float(self.get_parameter('profile_actuator_delay').value))
        b=self.profile_budgets
        if not np.isfinite(list(b.values())).all() or not (.5<=b['lateral']<=14. and
            .5<=b['acceleration']<=9.51 and .5<=b['braking']<=9.51 and
            b['lateral']<b['combined']<=16. and 0<=b['delay']<=.4):
            raise ValueError('Invalid velocity-profile budgets')
        self.profile_worker=ThreadPoolExecutor(max_workers=1,thread_name_prefix='ghost-profile')
        self.profile_future=None
        self.capability_save=None
        self.profile_status='not_requested'
        self.profile_metadata={}
        self.profile_data={}
        self.capabilities=CapabilityEstimator()
        self.capability_save_time=0.
        self.min_time_enabled=bool(self.get_parameter('min_time_enabled').value)
        self.sector_learning=bool(self.get_parameter('sector_learning').value)
        budget=float(self.get_parameter('trajectory_budget_s').value)
        if not np.isfinite(budget) or not .2<=budget<=8.:raise ValueError('Invalid trajectory budget')
        self.sectors=None;self.pending_trajectory=None;self.initial_trajectory_requested=False
        self.active_geometry_lap=-1;self.last_odom_stamp=None;self.lap_start_stamp=None
        self.sector_revision=-1;self.sector_refresh_time=0.;self.current_sector=None;self.sector_diagnostics={}
        self.memory = PracticeMemory()
        self.line = self.memory.load()
        if not self.memory.practice and self.get_parameter('use_optimized_route').value:
            self.line=load_optimized(self.memory.directory) or self.line
        if self.min_time_enabled and not self.memory.practice:
            validated_line=load_plan(self.memory.directory,self.race_limit)
            if validated_line is not None:self.line=validated_line
        self.capabilities.load(self.memory.directory)
        self.phase='RACE_MPC' if getattr(self.line,'optimized',False) else 'EXPLORE'
        self.learning_in_tmp=False
        if not self.memory.practice and self.phase=='EXPLORE' and os.environ.get('F1TENTH_TMP_DIR'):
            self.memory=PracticeMemory('practice',os.environ['F1TENTH_TMP_DIR'])
            self.learning_in_tmp=True
        if self.phase=='EXPLORE':self.line=None
        self.planner = PredictivePlanner(min(6.,self.exploration_limit),
                                         float(self.get_parameter('mpc_horizon').value),
                                         bool(self.get_parameter('use_mpc').value))
        self.explorer=None
        self.exploration_mode=str(self.get_parameter('exploration_mode').value)
        exploration_mode=str(self.get_parameter('exploration_mode').value)
        if exploration_mode not in ('adaptive','legacy'):raise ValueError('Invalid exploration_mode')
        if exploration_mode=='adaptive':
            from .exploration import AdaptiveExplorer
            self.explorer=AdaptiveExplorer(self.exploration_limit,
                float(self.get_parameter('exploration_lateral_accel').value),
                float(self.get_parameter('exploration_braking').value),
                float(self.get_parameter('exploration_acceleration').value),
                horizon=float(self.get_parameter('mpc_horizon').value),
                use_mpc=bool(self.get_parameter('use_mpc').value))
        self.optimizer=PracticeOptimizer(self.memory.practice,self.memory.directory,
                                          self.race_limit,self.lateral,4.,self.braking)
        self.race_controller=RacingMPC(self.race_limit,float(self.get_parameter('race_horizon').value),self.lateral,self.braking)
        operating=dict(self.profile_budgets)
        operating['braking']=min(operating['braking'],self.braking)
        if self.get_parameter('profile_use_measurements').value:
            operating['acceleration'],operating['braking']=self.capabilities.effective(operating['acceleration'],operating['braking'])
        self.min_time=PracticeRacing(self.memory.directory,self.memory.practice,self.race_limit,operating,budget)
        if self.min_time_enabled:
            angle=np.arange(64)*2*np.pi/64
            warm=np.column_stack([10*np.cos(angle),10*np.sin(angle)])
            velocity_kernel(warm,5.,3.,3.,3.,5.,.1,np.full(64,5.))
        from .practice_optimizer import cyclic_envelope
        cyclic_envelope(np.full(64,5.),np.full(64,.2),3.,3.)
        self.motion=(0.,0.,0.)
        if self.phase=='RACE_MPC':self.configure_race_line()
        tracking=str(self.get_parameter('trajectory_tracking').value)
        if tracking not in ('mpc','pursuit','preview_lqr'):raise ValueError('Invalid trajectory_tracking')
        if tracking=='preview_lqr':
            acceleration=float(self.get_parameter('preview_acceleration').value)
            if not np.isfinite(acceleration) or not .5<=acceleration<=9.51:raise ValueError('Invalid preview_acceleration')
            from .preview_lqr import PreviewRacingMPC
            self.race_controller=PreviewRacingMPC(self.race_limit,float(self.get_parameter('race_horizon').value),self.lateral,self.braking,acceleration)
        command_rate=float(self.get_parameter('feedback_command_rate').value)
        if not np.isfinite(command_rate) or not .5<=command_rate<=10.:raise ValueError('Invalid feedback command rate')
        self.race_controller.steering_rate=command_rate
        self.race_controller.solver.steering_rate=command_rate
        if hasattr(self.race_controller.solver,'fallback'):self.race_controller.solver.fallback.steering_rate=command_rate
        self.planner.trajectory_tracking=tracking
        self.scan = None
        self.scan_time = 0.0
        self.pose = None
        self.pose_history=deque(maxlen=200)
        self.pending_mapping_scan=None
        self.odom_time = 0.0
        self.speed = 0.0
        self.last_tick = time.monotonic()
        self.last_log = 0.0
        self.last_lap = 0
        self.racing = False
        self.collision_until = 0.0
        self.prefetch_link=None;self.prefetch_verified=False;self.prefetch_index=0
        self.prefetch_next=0.;self.departed_start=False;self.exploration_start_pose=None
        self.last_published_speed=0.
        self.pub = self.create_publisher(AckermannDriveStamped, '/drive', 10)
        self.create_subscription(LaserScan, '/scan', self.on_scan, qos_profile_sensor_data)
        self.create_subscription(Odometry, '/ego_racecar/odom', self.on_odom, qos_profile_sensor_data)
        self.create_subscription(String, '/competition/race_status', self.on_status, 10)
        self.create_subscription(Int32, '/competition/lap_count', self.on_lap, 10)
        self.create_subscription(Bool, '/ego_racecar/collision', self.on_collision, qos_profile_sensor_data)
        self.create_timer(0.04, self.control)
        if hasattr(self,'add_on_set_parameters_callback'):
            from rcl_interfaces.msg import SetParametersResult
            def reject_live_speed_changes(parameters):
                changed=any(p.name in ('max_speed','exploration_speed','velocity_mode','profile_lateral_accel','profile_acceleration','profile_braking','profile_combined_accel','profile_actuator_delay','profile_use_measurements','race_braking','race_lateral_accel','min_time_enabled','sector_learning','trajectory_budget_s','race_horizon','mpc_horizon','use_mpc','use_optimized_route','trajectory_tracking','preview_acceleration','racing_preset','velocity_feedforward','feedback_command_rate','exploration_mode','exploration_lateral_accel','exploration_braking','exploration_acceleration') for p in parameters)
                return SetParametersResult(successful=not changed,
                    reason='Speed limits are startup-only; restart with --ros-args -p max_speed:=11.0' if changed else '')
            self.add_on_set_parameters_callback(reject_live_speed_changes)
        self.get_logger().info(f'Ghost Stage3 AdaptiveRace V5 mode={self.mode} phase={self.phase}; explore={self.exploration_limit:.1f} race_ceiling={self.race_limit:.1f} m/s; min_time={self.min_time_enabled}; tracker={tracking}; dynamic MPC available; no bundled track data')

    def configure_race_line(self):
        if getattr(self.line,'min_time',False):
            self.line.command_feedforward=bool(self.get_parameter('velocity_feedforward').value)
            self.line.braking=self.braking
            b=self.min_time.budgets
            # Never raise a loaded plan above its validated saved speed vector.
            if not hasattr(self,'pub'):
                caps=self.line.velocity.copy()
                stored=self.line.metadata.get('operating_budgets',{})
                stored_delay=stored.get('delay',0.) if isinstance(stored,dict) else 0.
                if not isinstance(stored_delay,(int,float)) or not np.isfinite(stored_delay) or not 0<=stored_delay<=.4:stored_delay=0.
                additional_delay=max(0.,b['delay']-stored_delay)
                velocity,_,_,_=velocity_kernel(self.line.points,self.race_limit,b['lateral'],b['acceleration'],b['braking'],b['combined'],additional_delay,caps)
                if validate_profile(self.line.points,velocity,b['lateral'],b['acceleration'],b['braking'],b['combined']):
                    self.line.velocity=velocity;self.line.sector_caps=velocity.copy()
            if self.sectors is None:
                self.sectors=SectorLearner(self.line.points,adaptation_enabled=self.sector_learning)
                self.sectors.load(self.memory.directory)
            self.profile_status='min_time'
            ds=self.line.edge
            predicted=float(np.sum(2*ds/(self.line.velocity+np.roll(self.line.velocity,-1))))
            self.profile_metadata=dict(b,predicted_seconds=predicted,
                legacy_predicted_seconds=self.line.metadata.get('original_predicted_seconds',predicted),
                capability_source='validated_min_time_plan')
            self.profile_data={'curvature':np.abs(self.line.curvature),'legacy_velocity':self.line.velocity.copy()}
            return
        self.line.velocity=speed_profile(self.line.points,self.race_limit,self.lateral,4.,self.braking)
        self.profile_baseline_velocity=self.line.velocity.copy()
        self.line.braking=self.braking
        self.line.race_profile=True
        self.profile_metadata={}
        self.profile_data={}
        self.profile_status='legacy'
        ds=np.linalg.norm(np.roll(self.line.points,-1,axis=0)-self.line.points,axis=1)
        predicted=float(np.sum(2*ds/(self.line.velocity+np.roll(self.line.velocity,-1))))
        self.profile_metadata=dict(lateral=self.lateral,acceleration=4.,braking=self.braking,delay=0.,
                                   predicted_seconds=predicted,legacy_predicted_seconds=predicted,capability_source='legacy_fixed_budgets')
        self.profile_data=dict(curvature=np.abs(route_curvature(self.line.points)),legacy_velocity=self.line.velocity.copy())
        if self.velocity_mode=='optimized':
            b=dict(self.profile_budgets)
            # Existing MPC/guide hard guard stays authoritative.
            b['braking']=min(b['braking'],self.braking)
            self.profile_pending_source='configured_prior'
            if self.get_parameter('profile_use_measurements').value:
                previous=(b['acceleration'],b['braking'])
                b['acceleration'],b['braking']=self.capabilities.effective(*previous)
                snapshot=self.capabilities.snapshot()
                if (b['acceleration'],b['braking'])!=previous:self.profile_pending_source='measured_lowered'
                elif snapshot['accel_reliable'] or snapshot['brake_reliable']:self.profile_pending_source='measurement_checked_no_reduction'
            args=(self.line.points.copy(),self.race_limit)
            if not hasattr(self,'pub'):
                try:self.install_profile(self.line,plan_velocity(*args,**b))
                except (ValueError,MemoryError,RuntimeError,OverflowError) as exc:self.profile_status='fallback_legacy: '+str(exc)
            else:
                line=self.line
                self.profile_future=(line,self.profile_worker.submit(plan_velocity,*args,**b))
                self.profile_status='pending_legacy_active'

    def install_profile(self,line,result):
        velocity,data,metadata=result
        if line is not self.line:return
        if len(velocity)!=len(line.points) or not np.isfinite(velocity).all() or np.any(velocity<=0) or np.any(velocity>self.race_limit+1e-8):
            raise ValueError('Invalid optimized velocity')
        ds=np.linalg.norm(np.roll(line.points,-1,axis=0)-line.points,axis=1)
        data['legacy_same_budget_velocity']=data['legacy_velocity'].copy()
        metadata['legacy_same_budget_predicted_seconds']=metadata['legacy_predicted_seconds']
        data['legacy_velocity']=self.profile_baseline_velocity.copy()
        metadata['legacy_predicted_seconds']=float(np.sum(2*ds/(self.profile_baseline_velocity+np.roll(self.profile_baseline_velocity,-1))))
        line.velocity=velocity
        self.profile_data=data
        metadata['capability_source']=self.profile_pending_source
        self.profile_metadata=metadata
        self.profile_status='optimized'
        if self.min_time_enabled and self.get_parameter('velocity_feedforward').value:
            b=self.min_time.budgets
            velocity,_,_,predicted=velocity_kernel(line.points,self.race_limit,b['lateral'],b['acceleration'],b['braking'],b['combined'],b['delay'],np.full(len(line.points),self.race_limit))
            if validate_profile(line.points,velocity,b['lateral'],b['acceleration'],b['braking'],b['combined']):
                promoted=MinTimeLap(line.points,velocity,dict(predicted_seconds=float(predicted),original_predicted_seconds=float(predicted),operating_budgets=dict(b),initial_sensor_route=True))
                self.line=promoted;self.active_geometry_lap=self.last_lap if hasattr(self,'last_lap') else -1
                self.configure_race_line()

    def update_profile(self):
        if self.profile_future is None:return
        line,future=self.profile_future
        if not future.done():return
        self.profile_future=None
        try:self.install_profile(line,future.result())
        except (ValueError,MemoryError,RuntimeError,OverflowError) as exc:
            self.profile_status='fallback_legacy: '+str(exc)


    def activate_if_ready(self):
        if self.phase!='EXPLORE' or not self.optimizer.saved:return
        if self.prefetch_link is not None and not self.prefetch_verified:return
        line=load_optimized(self.memory.directory)
        if line is None:return
        self.line=line;self.configure_race_line()
        self.race_controller.command_steer=self.planner.steering
        self.race_controller.estimated_steer=self.planner.steering
        self.optimizer.enabled=bool(self.min_time_enabled and self.memory.practice)
        self.phase='RACE_MPC'
        self.get_logger().info('Exploration lap complete; optimized trajectory loaded; switching automatically to dynamic racing MPC.')

    def adopt_trajectory(self,result,at_boundary=False):
        try:
            line=MinTimeLap(result['points'],result['speed'],{k:v for k,v in result.items() if k not in ('points','speed')})
        except ValueError:return
        self.line=line;self.min_time.last_result=result
        self.configure_race_line()
        self.active_geometry_lap=self.last_lap-1 if at_boundary else self.last_lap
        self.sector_revision=-1
        self.get_logger().info(f"Accepted sensor-derived minimum-time route; predicted={result['predicted_seconds']:.2f}s; not a measured lap.")

    def update_min_time(self,now):
        if not self.min_time_enabled:return
        self.min_time.poll_refresh(self.line)
        result=self.min_time.poll()
        if result is not None:
            if getattr(self.line,'min_time',False):self.pending_trajectory=result
            else:self.adopt_trajectory(result)
        if self.phase=='RACE_MPC' and self.memory.practice and self.optimizer.saved and self.line is not None:
            if not self.initial_trajectory_requested:
                self.initial_trajectory_requested=self.min_time.request(self.line.points,self.optimizer.map.free,self.optimizer.map.occupied)
            elif self.sectors is not None and self.last_lap==1 and not self.min_time.refinement_requested and np.mean(self.sectors.samples>=4)>.65:
                if self.min_time.request(self.line.points,self.optimizer.map.free,self.optimizer.map.occupied):
                    self.min_time.refinement_requested=True
        if self.sectors is not None and getattr(self.line,'min_time',False) and self.sector_learning:
            if self.sectors.revision!=self.sector_revision and now-self.sector_refresh_time>.25:
                caps=self.sectors.caps(self.line.points,self.line.nominal_velocity)
                self.line.sector_caps=caps
                self.min_time.request_refresh(self.line,caps)
                self.sector_revision=self.sectors.revision;self.sector_refresh_time=now

    def observe_sector(self,command,steer,reason):
        if self.sectors is None or self.pose is None or self.scan is None or not getattr(self.line,'min_time',False):return
        ranges=np.asarray(self.scan.ranges,float)
        angles=self.scan.angle_min+np.arange(len(ranges))*self.scan.angle_increment
        valid=np.isfinite(ranges)&(ranges>.03)&(ranges<.995*self.scan.range_max)
        if not np.any(valid):return
        cloud=np.column_stack([ranges[valid]*np.cos(angles[valid])+.275,ranges[valid]*np.sin(angles[valid])])
        clearance=float(np.sqrt(((cloud[:,None,:]-np.array([[.02,0.],[.26,0.]]))**2).sum(axis=2)).min()-.24)
        vy=self.motion[1]+.17145*self.motion[2]
        slip=math.atan2(vy,max(self.motion[0],.1))
        _,index=self.line.tree.query(self.pose[:2])
        error=float(np.linalg.norm(self.line.points[index]-self.pose[:2]))
        lateral=self.capabilities.last_lateral or 0.
        intervention=('infeasible' in reason or 'stop' in reason or 'error' in reason)
        self.current_sector=self.sectors.observe(self.pose,self.speed,command,error,steer,lateral,slip,clearance,intervention)
        self.sector_diagnostics=dict(sector_tracking_error=error,sector_lateral_accel=lateral,
            sector_slip=slip,sector_body_clearance=clearance,sector_intervention=intervention,
            sector_steering_saturated=abs(steer)>.95*.4189,
            sector_revision=self.sectors.revision,
            sector_validated_pace=float(self.sectors.validated[self.current_sector]) if self.current_sector is not None else '')

    def on_scan(self, msg):
        self.scan = msg
        self.scan_time = time.monotonic()
        if self.optimizer.enabled:
            self.pending_mapping_scan=(msg,self.message_time(msg,self.scan_time))
            self.update_mapping()

    @staticmethod
    def message_time(msg,fallback):
        stamp=getattr(getattr(msg,'header',None),'stamp',None)
        if stamp is None:return fallback
        return float(stamp.sec)+float(stamp.nanosec)*1e-9

    def update_mapping(self):
        if self.pending_mapping_scan is None or len(self.pose_history)<2:return
        scan,stamp=self.pending_mapping_scan
        stamps=[p[0] for p in self.pose_history]
        i=bisect_left(stamps,stamp)
        if i==0:
            self.pending_mapping_scan=None
            return
        if i>=len(stamps):return
        t0,p0=self.pose_history[i-1];t1,p1=self.pose_history[i]
        if t1-t0>.1:
            self.pending_mapping_scan=None
            return
        alpha=(stamp-t0)/max(t1-t0,1e-9)
        pose=np.asarray(p0)+alpha*(np.asarray(p1)-p0)
        pose[2]=p0[2]+alpha*((p1[2]-p0[2]+math.pi)%(2*math.pi)-math.pi)
        self.optimizer.observe(pose,scan,self.scan_time)
        self.pending_mapping_scan=None

    def on_odom(self, msg):
        p, q = msg.pose.pose.position, msg.pose.pose.orientation
        rate=float(getattr(getattr(msg.twist.twist,'angular',None),'z',0.))
        values = [p.x, p.y, q.x, q.y, q.z, q.w, msg.twist.twist.linear.x, msg.twist.twist.linear.y,rate]
        if not np.isfinite(values).all():
            return
        norm = math.sqrt(q.x*q.x + q.y*q.y + q.z*q.z + q.w*q.w)
        if norm < 0.5:
            return
        x, y, z, w = q.x/norm, q.y/norm, q.z/norm, q.w/norm
        yaw = math.atan2(2*(w*z+x*y), 1-2*(y*y+z*z))
        self.pose = (float(p.x), float(p.y), yaw)
        self.speed = math.hypot(msg.twist.twist.linear.x, msg.twist.twist.linear.y)
        self.motion=(float(msg.twist.twist.linear.x),float(msg.twist.twist.linear.y),rate)
        self.odom_time = time.monotonic()
        stamp=self.message_time(msg,self.odom_time)
        self.last_odom_stamp=stamp
        if self.pose_history and stamp<self.pose_history[-1][0]:self.pose_history.clear()
        self.pose_history.append((stamp,self.pose))
        if self.optimizer.enabled:self.update_mapping()
        self.memory.observe(self.pose, self.odom_time)
        if self.odom_time>=self.collision_until:
            self.capabilities.observe(stamp,self.motion,self.last_published_speed)
        else:
            self.capabilities.previous=None;self.capabilities.brake_demands=[]
        if self.memory.practice and self.odom_time-self.capability_save_time>10.:
            if self.capability_save is None or self.capability_save.done():
                self.capability_save=self.profile_worker.submit(self.capabilities.save,self.memory.directory)
                self.capability_save_time=self.odom_time
        self.maybe_prefetch()

    def maybe_prefetch(self):
        if self.phase!='EXPLORE' or not self.memory.recording or not self.optimizer.enabled or self.prefetch_link is not None or self.exploration_start_pose is None:return
        if self.odom_time<self.prefetch_next:return
        self.prefetch_next=self.odom_time+.3
        distance=float(np.linalg.norm(np.asarray(self.pose[:2])-self.exploration_start_pose[:2]))
        if distance>20.:self.departed_start=True
        if not self.departed_start or len(self.memory.points)<150 or not 4.<distance<18.:return
        from .closure import connector
        from .practice_optimizer import decode_cells
        link=connector(self.pose,self.exploration_start_pose,self.optimizer.map.free,decode_cells(self.optimizer.map.occupied))
        if link is None:return
        self.prefetch_index=len(self.memory.points)
        recorded=np.vstack([self.memory.points,link[1:-1]])
        self.optimizer.schedule(recorded)
        if self.optimizer.optimization is not None:
            self.prefetch_link=link;self.prefetch_verified=False
            self.get_logger().info('Observed final link: preparing a provisional loop; adoption waits for a completed measured lap.')

    def on_status(self, msg):
        if msg.data == 'RACING' and not self.racing:
            self.exploration_start_pose=np.array(self.pose) if self.pose is not None else None
            self.memory.begin()
            self.lap_start_stamp=self.last_odom_stamp
        self.racing = msg.data == 'RACING'

    def on_lap(self, msg):
        if msg.data > self.last_lap:
            if self.prefetch_link is not None and not self.prefetch_verified:
                from .closure import matches_driven_loop
                if matches_driven_loop(self.memory.points,self.prefetch_link,self.prefetch_index):
                    self.prefetch_verified=True
                else:
                    self.optimizer.invalidate();self.prefetch_link=None
            if self.sectors is not None and getattr(self.line,'min_time',False):
                report=self.sectors.finish_lap()
                duration=(self.last_odom_stamp-self.lap_start_stamp) if self.last_odom_stamp is not None and self.lap_start_stamp is not None else None
                full=self.active_geometry_lap<self.last_lap
                if duration is not None and duration>1. and full and report['coverage']>.99 and not report['collision'] and report['max_error']<.35 and report['min_clearance']>.015:
                    self.min_time.validated(self.line,self.sectors,duration)
            self.lap_start_stamp=self.last_odom_stamp
            if self.memory.recording and not self.memory.tainted:
                self.optimizer.schedule(self.memory.points)
            self.memory.finish()
            self.memory.begin()
        self.last_lap = int(msg.data)
        if self.pending_trajectory is not None:
            result=self.pending_trajectory;self.pending_trajectory=None
            self.adopt_trajectory(result,at_boundary=True)

    def on_collision(self, msg):
        if msg.data:
            if self.sectors is not None:self.sectors.lap_collision=True
            self.memory.tainted = True
            self.collision_until = time.monotonic() + 1.5

    def control(self):
        control_start=perf_counter()
        now = time.monotonic()
        dt, self.last_tick = now - self.last_tick, now
        steer, speed, reason = 0.0, 0.0, 'waiting for fresh sensors'
        caps={'global_cap':self.race_limit,'vehicle_cap':VEHICLE_MAX_SPEED,'final_global_cap':self.race_limit}
        details={}
        old_command=self.planner.command_speed
        controller_source='sensor_stop'
        self.activate_if_ready()
        self.update_profile()
        self.update_min_time(now)
        # Staleness is recoverable: fresh data resumes driving automatically.
        if self.scan is not None and now - self.scan_time < 0.2 and (self.explorer is None or (self.pose is not None and now-self.odom_time<.2)):
            preferred, cap = None, None
            if self.line is not None and self.pose is not None and now - self.odom_time < 0.2:
                desired, cap, error = self.line.guide(self.pose, self.speed)
                if error < 0.8:
                    preferred = desired
                    origin=np.array(self.pose[:2]); yaw=self.pose[2]
                    rotation=np.array([[math.cos(yaw),-math.sin(yaw)],[math.sin(yaw),math.cos(yaw)]])
                    start=self.line.index
                    def reference(distances):
                        indices=(start+distances/self.line.ds)%len(self.line.points)
                        left=np.floor(indices).astype(int);fraction=indices-left
                        points=(1-fraction[:,None])*self.line.points[left]+fraction[:,None]*self.line.points[(left+1)%len(self.line.points)]
                        if hasattr(self.line,'sample'):points=self.line.sample(distances,start)
                        return (points-origin)@rotation
                    self.planner.reference=reference
                    def speed_reference(distances):
                        indices=(start+distances/self.line.ds)%len(self.line.points)
                        left=np.floor(indices).astype(int);fraction=indices-left
                        if hasattr(self.line,'command_sample'):return self.line.command_sample(distances,start)
                        if hasattr(self.line,'sample'):return self.line.sample(distances,start,True)
                        return (1-fraction)*self.line.velocity[left]+fraction*self.line.velocity[(left+1)%len(self.line.velocity)]
                    self.planner.optimized_reference=bool(getattr(self.line,'optimized',False))
                else:
                    self.line.index = None
            if now < self.collision_until:
                preferred, cap = None, 0.8
            s = self.scan
            try:
                if self.phase=='RACE_MPC' and now-self.odom_time>=.2:
                    steer,speed,reason=self.planner.steering,0.,'race_waiting_for_fresh_odometry'
                elif self.phase=='RACE_MPC' and preferred is not None and now>=self.collision_until:
                    controller_source='dynamic_mpc'
                    steer,speed,reason=self.race_controller.step(s,self.motion,reference,speed_reference,dt,error,cap)
                    details=dict(self.race_controller.debug)
                    for key in ('guide_profile_cap','preview_profile_cap','lidar_braking_cap','tracking_error_cap','solver_input_cap','preview_acceleration_cap','preview_reference_cap'):
                        if key in details:caps[key]=details[key]
                    if 'infeasible' in reason:caps['solver_infeasible_cap']=0.
                    if reason=='race_lidar_stop':caps['lidar_braking_cap']=0.
                    self.planner.steering,self.planner.command_speed=steer,speed
                    self.planner.compute_ms=self.race_controller.compute_ms
                    self.planner.debug=dict(self.race_controller.debug)
                else:
                    controller_source='fallback'
                    active=self.explorer if self.phase=='EXPLORE' and self.explorer is not None and now>=self.collision_until else self.planner
                    if active is self.explorer:
                        active.steering=self.planner.steering;active.command_speed=self.last_published_speed
                    steer,speed,reason=active.step(s.ranges,s.angle_min,s.angle_increment,s.range_max,self.speed,dt,preferred,cap)
                    if active is self.explorer:
                        self.planner.steering=steer;self.planner.command_speed=speed
                        self.planner.compute_ms=active.compute_ms;self.planner.debug=dict(active.debug)
                    lateral=active.safe_lateral;braking=active.safe_braking;acceleration=active.safe_acceleration
                    details=dict(self.planner.debug)
                    caps.update(fallback_global_cap=active.local.max_speed,
                                fallback_curve_cap=details.get('executed_curve_cap',details.get('curve_cap')),
                                fallback_stop_cap=details.get('executed_stop_cap',details.get('stop_cap')),
                                fallback_acceleration_cap=old_command+acceleration*float(np.clip(dt,.005,.1)))
                    if self.phase=='EXPLORE':caps['exploration_cap']=self.exploration_limit
                    if now<self.collision_until:caps['collision_cap']=.8
                    if reason.startswith('mpc_'):
                        free=float(details.get('executed_free',details.get('free',0.)))
                        caps['fallback_mpc_scan_cap']=max(0.,-braking*.25+math.sqrt((braking*.25)**2+2*braking*max(0.,free-.55)))
                        caps['fallback_mpc_curve_cap']=float(details.get('executed_curve_cap',math.sqrt(lateral/max(abs(math.tan(steer)/.33),.015))))
            except (ValueError, FloatingPointError, OverflowError) as exc:
                reason = 'recoverable sensor error: ' + str(exc)
        else:
            self.planner.command_speed = 0.0
        if 'waiting' in reason or 'invalid' in reason or 'sensor error' in reason:
            caps['sensor_stop_cap']=0.
        raw_command=float(speed)
        if not np.isfinite(raw_command):caps['sensor_stop_cap']=0.
        finite_caps={k:float(v) for k,v in caps.items() if v is not None and np.isfinite(v)}
        effective=min(finite_caps.values())
        speed=float(np.clip(raw_command,0.,max(0.,effective))) if np.isfinite(raw_command) else 0.
        active=restriction_names(finite_caps)
        if speed<effective-.2 and controller_source=='dynamic_mpc':active.append('mpc_selected_below_cap')
        self.speed_restrictions=finite_caps
        self.last_control_reason=reason
        cmd = AckermannDriveStamped()
        cmd.header.stamp = self.get_clock().now().to_msg()
        cmd.drive.steering_angle = float(steer)
        cmd.drive.speed = float(speed)
        self.pub.publish(cmd)
        self.last_published_speed=speed
        # No filesystem access occurs in this callback; a bounded worker drains rows.
        row=dict(time_s=now,phase=self.phase,reason=reason,actual_speed_mps=self.speed,
                 command_speed_mps=speed,raw_command_mps=raw_command,steering_rad=steer,
                 execution_ms=1000*(perf_counter()-control_start),configured_max_mps=self.race_limit,
                 vehicle_max_mps=VEHICLE_MAX_SPEED,exploration_max_mps=self.exploration_limit,
                 effective_cap_mps=effective,active_speed_restrictions='|'.join(active),
                 mpc_below_cap=bool(controller_source=='dynamic_mpc' and speed<effective-.2),
                 actual_lateral_vr_proxy=math.hypot(self.motion[0],self.motion[1]+.17145*self.motion[2])*self.motion[2])
        row.update(details);row.update(finite_caps)
        exploring=self.phase=='EXPLORE' and self.explorer is not None and now>=self.collision_until
        source=self.explorer if exploring else self.planner
        row.update(control_interval_ms=dt*1000.,scan_age_s=now-self.scan_time,
                   odom_age_s=now-self.odom_time,deadline_late=dt>.06,
                   exploration_algorithm=self.exploration_mode if self.phase=='EXPLORE' else 'inactive',
                   exploration_lateral_budget=source.safe_lateral,
                   exploration_braking_budget=source.safe_braking,
                   exploration_acceleration_budget=source.safe_acceleration,
                   exploration_free_arc_m=details.get('executed_free',details.get('free','')),
                   exploration_selected_curve_cap=details.get('executed_curve_cap',details.get('curve_cap','')),
                   exploration_selected_stop_cap=details.get('executed_stop_cap',details.get('stop_cap','')))
        row.update(profile_status=self.profile_status,velocity_mode=self.velocity_mode,
                   profile_lateral_limit=self.profile_metadata.get('lateral',self.lateral),
                   profile_acceleration_limit=self.profile_metadata.get('acceleration',4.),
                   profile_braking_limit=self.profile_metadata.get('braking',self.braking),
                   profile_combined_limit=self.profile_metadata.get('combined',''),
                   profile_delay_s=self.profile_metadata.get('delay',0.),
                   profile_predicted_seconds=self.profile_metadata.get('predicted_seconds',''),
                   legacy_profile_predicted_seconds=self.profile_metadata.get('legacy_predicted_seconds',''))
        measured=self.capabilities.snapshot()
        row.update(measured_accel_samples=measured['accel_samples'],measured_brake_samples=measured['brake_samples'],
                   measured_accel_lower=measured['accel_lower'],measured_brake_lower=measured['brake_lower'],
                   observed_peak_lateral=measured['observed_peak_lateral'],
                   measured_lateral_accel=measured['last_lateral'],measured_longitudinal_accel=measured['last_acceleration'],
                   measured_accel_reliable=measured['accel_reliable'],measured_brake_reliable=measured['brake_reliable'],
                   profile_requested_lateral=self.profile_budgets['lateral'],
                   profile_capability_source=self.profile_metadata.get('capability_source','configured_prior'))
        if self.profile_data and self.line is not None and self.line.index is not None:
            i=self.line.index
            for name in ('curvature','corner_cap','acceleration_cap','braking_cap','delay_cap','legacy_velocity','legacy_same_budget_velocity','lateral_accel','edge_acceleration','pre_delay_velocity'):
                if name in self.profile_data:row['profile_'+name]=float(self.profile_data[name][i])
            row['profile_velocity']=float(self.line.velocity[i])
            if 'constraint_flags' in self.profile_data:row['profile_constraint_flags']=str(self.profile_data['constraint_flags'][i])
        row['same_budget_legacy_predicted_seconds']=self.profile_metadata.get('legacy_same_budget_predicted_seconds','')
        self.observe_sector(speed,steer,reason)
        row.update(trajectory_status=self.min_time.status,trajectory_generation=self.min_time.generation,
                   trajectory_predicted_seconds=self.line.metadata.get('predicted_seconds','') if getattr(self.line,'min_time',False) else '',
                   sector_index=self.current_sector if self.current_sector is not None else '',
                   sector_pace=float(self.sectors.pace[self.current_sector]) if self.sectors is not None and self.current_sector is not None else '')
        row.update(self.sector_diagnostics)
        row.update(mode=self.mode,lap_count=self.last_lap,velocity_feedforward_active=bool(getattr(self.line,'command_feedforward',False)),
                   feedback_command_rate_radps=self.race_controller.steering_rate,
                   physical_steering_rate_limit_radps=3.2,prefetch_started=self.prefetch_link is not None,
                   prefetch_verified=self.prefetch_verified,optimizer_status=self.optimizer.status)
        if getattr(self.line,'min_time',False) and self.line.station is not None:
            row['projection_station_m']=self.line.station
            row['planned_velocity_mps']=float(np.interp(self.line.station,self.line.arc,np.r_[self.line.velocity,self.line.velocity[0]]))
            row['actuator_velocity_reference_mps']=float(self.line.command_sample(np.array([0.]),self.line.index)[0])
        row['execution_ms']=1000*(perf_counter()-control_start)
        self.last_speed_telemetry=row
        self.telemetry.record(row)
        if self.telemetry.error and self.telemetry.error!=self.telemetry_status_last:
            self.get_logger().info('Speed telemetry: '+self.telemetry.error)
            self.telemetry_status_last=self.telemetry.error
        if now - self.last_log > 2:
            self.get_logger().info(f'phase={self.phase} {reason} speed={speed:.2f} steer={math.degrees(steer):.1f} compute_ms={self.planner.compute_ms:.1f} saved={self.memory.saved} optimizer={self.optimizer.status}' + (' persistence error=' + self.memory.last_error if self.memory.last_error else ''))
            self.last_log = now


def main(args=None):
    rclpy.init(args=args)
    node = GhostController()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.min_time.close()
        node.profile_worker.shutdown(wait=False,cancel_futures=True)
        node.telemetry.close()
        node.optimizer.close()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
