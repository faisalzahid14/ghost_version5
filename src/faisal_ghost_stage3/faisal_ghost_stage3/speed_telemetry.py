"""Bounded, optional CSV diagnostics in platform scratch only.

No ROS publisher or subscriber is created. Disk I/O occurs in a daemon worker;
queue saturation drops diagnostic rows instead of blocking control callbacks.
"""
import csv,json,math,queue,threading,time
from pathlib import Path

FIELDS=('mode','lap_count','planned_velocity_mps','actuator_velocity_reference_mps','velocity_feedforward_active','feedback_command_rate_radps','physical_steering_rate_limit_radps','projection_station_m','prefetch_started','prefetch_verified','optimizer_status','control_interval_ms','scan_age_s','odom_age_s','deadline_late','exploration_algorithm','exploration_lateral_budget','exploration_braking_budget','exploration_acceleration_budget','exploration_free_arc_m','exploration_selected_curve_cap','exploration_selected_stop_cap','time_s','phase','reason','actual_speed_mps','command_speed_mps','raw_command_mps',
 'steering_rad','execution_ms','configured_max_mps','vehicle_max_mps','exploration_max_mps',
 'effective_cap_mps','active_speed_restrictions','mpc_below_cap','telemetry_dropped',
 'global_cap','vehicle_cap','exploration_cap','fallback_global_cap','guide_profile_cap',
 'preview_profile_cap','lidar_braking_cap','tracking_error_cap','solver_input_cap',
 'solver_infeasible_cap','sensor_stop_cap','collision_cap','fallback_curve_cap',
 'fallback_stop_cap','fallback_acceleration_cap','fallback_mpc_scan_cap','fallback_mpc_curve_cap',
 'final_global_cap','solver_feasible','mpc_raw_command','mpc_target_min','mpc_target_max',
 'route_free','mpc_margin','tracking_error','actual_lateral_vr_proxy',
 'model_lateral_budget','model_braking_budget','model_acceleration_max','model_power_acceleration_max',
 'profile_status','velocity_mode','profile_lateral_limit','profile_acceleration_limit','profile_braking_limit',
 'profile_combined_limit','profile_delay_s','profile_predicted_seconds','legacy_profile_predicted_seconds',
 'profile_curvature','profile_corner_cap','profile_acceleration_cap','profile_braking_cap','profile_delay_cap',
 'profile_legacy_velocity','profile_lateral_accel','profile_edge_acceleration','profile_velocity',
 'measured_accel_samples','measured_brake_samples','measured_accel_lower','measured_brake_lower','observed_peak_lateral','measured_accel_reliable','measured_brake_reliable','profile_requested_lateral','profile_capability_source','profile_legacy_same_budget_velocity','profile_pre_delay_velocity','profile_constraint_flags','same_budget_legacy_predicted_seconds','measured_lateral_accel','measured_longitudinal_accel','trajectory_status','trajectory_generation','trajectory_predicted_seconds','sector_index','sector_pace','sector_tracking_error','sector_lateral_accel','sector_slip','sector_body_clearance','sector_intervention','sector_steering_saturated','sector_revision','sector_validated_pace','tracking_algorithm','preview_margin_m','preview_acceleration_limit','preview_acceleration_cap','preview_reference_cap')

class SpeedTelemetry:
    def __init__(self,directory,enabled=True,max_bytes=10_000_000):
        self.path=None;self.error='';self.dropped=0;self.rows=0;self._worker=None
        self._queue=queue.Queue(maxsize=256);self._stop=threading.Event()
        self.max_bytes=int(max_bytes)
        if not enabled:return
        if not directory:self.error='F1TENTH_TMP_DIR absent; CSV disabled';return
        root=Path(directory)
        if not root.is_dir():self.error='F1TENTH_TMP_DIR is not an existing directory';return
        self.path=root/'ghost_speed_telemetry.csv'
        self._worker=threading.Thread(target=self._run,name='ghost-speed-telemetry',daemon=True)
        self._worker.start()
    def record(self,row):
        if self._worker is None or self.error or self._stop.is_set():return
        value={k:row.get(k,'') for k in FIELDS}
        value['telemetry_dropped']=self.dropped
        try:self._queue.put_nowait(value)
        except queue.Full:self.dropped+=1
    def _run(self):
        try:
            with self.path.open('w',newline='') as stream:
                writer=csv.DictWriter(stream,fieldnames=FIELDS);writer.writeheader();last=time.monotonic()
                while not self._stop.is_set() or not self._queue.empty():
                    try:row=self._queue.get(timeout=.1)
                    except queue.Empty:
                        stream.flush();continue
                    writer.writerow(row);self.rows+=1
                    if self.rows%25==0 or time.monotonic()-last>.5:
                        stream.flush();last=time.monotonic()
                        if stream.tell()>=self.max_bytes:
                            self.error='CSV size budget reached; controller continues';break
        except (OSError,ValueError,csv.Error) as exc:self.error=str(exc)
    def close(self):
        self._stop.set()
        if self._worker is not None:self._worker.join(timeout=2.)
