# Official run

Package **faisal_ghost_stage3**, version **5.0.0**. Registered controller-only entry point, with no arguments:

```bash
ros2 run faisal_ghost_stage3 controller
```

The controller defaults to race mode and reads the platform's `F1TENTH_MODE`, `F1TENTH_DATA_DIR` and `F1TENTH_TMP_DIR`. It does not start the simulator or configure ROS networking. With fresh LiDAR and odometry it commands motion on the next 40 ms control tick after numerical warm-up. Cold-process initialization plus the first positive drive command measured **3.76 wall seconds using message substitutes** on the development host. Live ROS startup within 30 seconds and real-time factor at least 0.97 still need platform verification.

## Build and test

With the organizer's ROS 2 Jazzy and simulator workspace sourced, run from this repository root:

```bash
colcon build --symlink-install
source install/setup.bash
python3 -m unittest discover -s tests -v
ros2 run faisal_ghost_stage3 controller
```

Dependencies: standard library, NumPy, SciPy, Numba, rclpy, rcl_interfaces, sensor_msgs, nav_msgs, std_msgs and ackermann_msgs. Package metadata declares them. No runtime installation, network access or unapproved optimizer dependency. Tests using ROS substitutes are explicitly numerical/adapter tests, not live ROS tests.

## Practice, fresh race and unknown circuits

The platform must give each new circuit a new empty DATA directory. In practice (`F1TENTH_MODE=practice`), the car explores using live LiDAR and odometry, reconstructs observed free space, records a closed loop and optimizes it asynchronously. Before the end of exploration, a short closing connector may be provisionally optimized only through already observed free space. It cannot be activated until the real driven lap confirms it. Unobserved or ambiguous closure falls back to ordinary completed-lap processing.

The official run uses a fresh simulator on the same circuit and start pose, with the practice DATA directory read-only (`F1TENTH_MODE=race`). The controller loads its own fastest validated plan. If files are missing, incomplete or corrupt, it navigates reactively and learns only in TMP. Never reuse another circuit's practice data. There is no track classifier, preloaded map, fixed global waypoint or course asset in this repository. Geometry and saved coordinates are generated during the event from permitted sensors.

Possible own-data files are `partial_lap.npz`, `learned_lap.npz`, `observed_corridor.npz`, `optimized_lap.npz`, `candidate_min_time.npz`, `validated_min_time.npz`, `velocity_capabilities.json` and `sector_learning.npz`. Writes use atomic replacement. Nominal measured DATA usage was below 0.4 MB per circuit. Race telemetry/adaptation is confined to TMP; DATA remains unchanged. The node continues autonomously until the platform terminates it.

## Strategy

The race tracker is curvature-preview affine bicycle LQR with a 1.5-second horizon, dynamic shooting MPC fallback and independent body collision prediction. The former dynamic MPC remains available through the baseline preset. This is not MPCC. Closed-loop path refinement uses bounded alternating SciPy SLSQP / Numba optimization of lateral displacement and a periodic forward-backward speed envelope. Each candidate must pass observed-corridor, vehicle-footprint, steering, steering-rate and combined-acceleration checks; otherwise the previous valid plan is retained.

V5 removes reference quantization through continuous segment projection. It separates **physical planned speed** from the **speed actuator setpoint**. For the nominal public speed servo, setpoint feedforward is `u = v + a/g`, using gain 4.755 for acceleration and 19.02 for braking, followed by all normal command limits. The saved velocity profile remains physical speed. The tracker previews longitudinal motion with that servo model rather than assuming a slower symmetric response. Numerical warm-up and generation-checked asynchronous optimization avoid stale provisional plans replacing newer data.

## Operating parameters

Parameters are startup-only. Units are SI. These are operating budgets calibrated in the public nominal simulator, not identified physical grip limits or real-hardware settings.

| Parameter | Default fast | Additional margin |
|---|---:|---:|
| `max_speed` | 18 | 15 |
| `exploration_speed` | 8 | 8 |
| `race_lateral_accel` | 14 | 10 |
| `profile_lateral_accel` | 14 | 10 |
| `profile_acceleration` | 8.5 | 8.5 |
| `race_braking`, `profile_braking` | 8.5 | 8.5 |
| `profile_combined_accel` | 15.5 | 12 |
| `profile_actuator_delay` | 0.03 | 0.08 |
| `feedback_command_rate`, setpoint slew rad/s | 6.4 | 6.4 |
| `preview_acceleration` | 5.2 | 5.2 |
| `velocity_feedforward` | true | true |
| `trajectory_budget_s` | 6 | 6 |

The nominal simulator supports 20 m/s, longitudinal acceleration/braking up to 9.51 m/s² with power limiting above 7.319 m/s, steering angle 0.4189 rad and **physical steering rate 3.2 rad/s**. A 6.4 rad/s setpoint slew does not raise that physical limit. Planned feedforward steering slew remains 1.4 rad/s, leaving feedback authority. The controller never changes simulator physics. The nominal linear-tire model's configured 14 m/s² lateral operating budget must not be interpreted as a measured tire grip limit.

A loaded validated profile can be reduced for tighter configured limits but is never increased above its stored validated speed vector. The independent LiDAR route check uses up to 24 m, bounded by sensor range minus 1 m. Body forecast margin 0.05 m, braking reaction allowance 0.25 s and stopping reserve 0.65 m are retained. Empty-data exploration retains separate conservative budgets. There is no steering-angle-only race speed penalty.

Optional local margin configuration:

```bash
ros2 run faisal_ghost_stage3 controller --ros-args   -p max_speed:=15.0 -p race_lateral_accel:=10.0   -p profile_lateral_accel:=10.0 -p profile_combined_accel:=12.0   -p profile_actuator_delay:=0.08
```

`racing_preset:=baseline` selects the older conservative racing settings. `exploration_mode:=legacy` selects the old exploration policy only; it does not restore the full V4 controller. Preserve the original V3/V4 release separately for exact baseline comparison. Optional sector learning is retained but disabled in the fast preset; these results do not claim online grip identification.

## Telemetry and safety

The bounded `ghost_speed_telemetry.csv` in TMP reports actual/commanded speed, physical planned speed, actuator reference, every active speed restriction, path curvature, tracking error, solver/fallback state, collision guard, acceleration proxies, callback timing, sensor age, continuous route station, provisional-loop state and optimizer status. Model-based lateral acceleration and slip fields are diagnostics, not proof of available grip. Braking calibration only accepts sustained qualifying commands; insufficient excitation retains the configured prior. Old unqualified brake data is not silently reclassified as valid evidence.

Permitted inputs only: `/scan`, `/ego_racecar/odom`, `/ego_racecar/collision`, `/competition/race_status`, `/competition/lap_count`. Exactly one `/drive` publisher. Existing collision recovery, solver fallback and stale-sensor stop/resume remain. Source and own-data read-only tests passed within the native-test scope. Live contact recovery and real-time ROS operation remain to be checked by the supplied management procedure.

## Measured scope and limits

There were **96 passing software tests**. Native public-simulator fresh-race laps after autonomous practice, identical default parameters: Hockenheim **30.51 / 30.00 / 30.00 s**, Zandvoort **33.24 / 32.47 / 32.47 s**, Monza **31.94 / 31.12 / 31.11 s**, zero contacts in these runs. These are development native tests with message substitutes, not competition scores. They do not certify real-time factor or guarantee performance on unseen maps.

With increased sensor noise and 30 ms actuation delay, the fast setting collided on Zandvoort and Monza. The optional margin setting completed those stress tests without contacts; see the outer delivery test report for exact times. The exploration lap remains 67.50 s on Hockenheim and approximately 75 s on the other public circuits. A 40-second unknown-track exploration lap has **not** been achieved. Practice is unscored under the supplied rules; the fresh official run loads its validated plan rather than repeating exploration.
