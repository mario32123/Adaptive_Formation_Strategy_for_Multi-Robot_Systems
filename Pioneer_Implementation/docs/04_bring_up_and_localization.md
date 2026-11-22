# 4. Bring-up and localization

## Order of operations

1. Start the robot-side services on the three robots (document 1).
2. Launch the swarm stack on the control computer.
3. Check that the three bases and the three lidars are connected.
4. Set the three initial poses in RViz.
5. Only then start a mission (document 7).

## Launching the swarm

```bash
cd Pioneer_Implementation
source /opt/ros/humble/setup.bash
source install/setup.bash
ros2 launch pioneer_aria_slam pioneer_swarm.launch.py
```

One launch brings up, for each robot under its own namespace, the bridge, the
lidar tunnel, the lidar driver, the lidar transform and an AMCL; then the map
server and RViz. Nothing in it drives the robots.

| Argument | Default | Meaning |
| --- | --- | --- |
| `leia_host`, `labrovis_host`, `cic_host` | `192.168.31.100`, `.248`, `.247` | Network address of each robot. |
| `use_leia`, `use_labrovis`, `use_cic` | `true` | Leave a robot out, for instance one with a flat battery. |
| `use_tunnels` | `true` | Start the lidar tunnels. Pass `false` if they are already running. |
| `map` | the campaign map | Map every robot localizes against. |
| `use_rviz` | `true` | Start RViz. |
| `<robot>_laser_x`, `_laser_y`, `_laser_yaw`, `laser_z` | `0.15`, `0.02`, `π`, `0.25` | Lidar mounting, per robot. |

The bridges and the tunnels are relaunched automatically if they die. Do not
start a second tunnel or a second bridge for the same robot by hand while the
launch is running: two processes on one serial port fight over it, which reads
as a lidar that never syncs or a base stuck at `Syncing 0`.

## Checking the connections

A topic that publishes is not proof that a robot is linked. Check the sockets:

```bash
ss -tnp | grep :8101      # three bases
ss -tnp | grep :8102      # three lidars
ls -l /tmp/rplidar_*      # three pseudo-terminals
ros2 topic hz /leia/scan  # and /labrovis/scan, /cic/scan
```

## Initial poses

The RViz configuration carries **three** `2D Pose Estimate` buttons that look
identical. Their order tells them apart:

| Button | Publishes to | Robot |
| --- | --- | --- |
| first | `/leia/initialpose` | LEIA |
| second | `/labrovis/initialpose` | LABROVIS |
| third | `/cic/initialpose` | CIC |

Place each robot once, then wait until its scan sits on the walls and its
particle cloud tightens. If the cloud stays wide, drive the robot a metre or two:
AMCL updates only when the robot moves, and a robot that has been placed and
left standing still carries the large initial covariance of the filter.

**Do not move a pose estimate once a run has started.** A jump in the estimate
cannot be told apart from motion of the robot, and the recorded run will
contain it.

## Teleoperation

One terminal per robot when a robot has to be moved by hand:

```bash
ros2 run teleop_twist_keyboard teleop_twist_keyboard --ros-args -r /cmd_vel:=/leia/cmd_vel
ros2 run teleop_twist_keyboard teleop_twist_keyboard --ros-args -r /cmd_vel:=/labrovis/cmd_vel
ros2 run teleop_twist_keyboard teleop_twist_keyboard --ros-args -r /cmd_vel:=/cic/cmd_vel
```

The terminal has to keep the keyboard focus for the keys to reach the robot.
Close these terminals before starting a mission, so that only the mission
publishes velocity commands.

## Checking the localization against the map

A large covariance says that AMCL is unsure, not that it is wrong.
`scan_map_match.py` tells the two apart. For each robot it measures the mean
distance from every beam endpoint of the current scan to the nearest wall of the
map: a few centimetres for a well-localized robot, tens of centimetres for a lost
one. It also scores the same scan with the lidar rotated by a range of offsets;
if the best score is not at zero, the `<robot>_laser_yaw` of the launch is wrong
by that much. It publishes no velocity command.

```bash
ros2 run pioneer_aria_slam scan_map_match.py --ros-args \
  -p robots:='[leia,labrovis,cic]' \
  -p map_yaml:=$PWD/pioneer_aria_slam/maps/mapa_pioneer_2026_10_04_edit.yaml
```

Run it after setting the poses and before a mission.
