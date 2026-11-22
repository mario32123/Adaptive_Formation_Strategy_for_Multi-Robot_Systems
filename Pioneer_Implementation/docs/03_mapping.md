# 3. Mapping the building

The campaign map is shipped as `pioneer_aria_slam/maps/mapa_pioneer_2026_10_04_edit.yaml`.
Skip this document to reuse it. Follow it to map a different building.

## Building the map with one robot

Mapping uses a single robot with `slam_toolbox`. Open the lidar tunnel of that
robot, then launch SLAM:

```bash
rm -f /tmp/rplidar
socat -d -d pty,link=/tmp/rplidar,raw,echo=0,mode=666 TCP:<robot-address>:8102 &

ros2 launch pioneer_aria_slam pioneer_slam.launch.py \
  remote_host:=<robot-address> \
  rplidar_serial_port:=/tmp/rplidar \
  rplidar_serial_baudrate:=460800
```

The launch opens RViz and a keyboard teleoperation terminal. Useful arguments:

| Argument | Meaning |
| --- | --- |
| `remote_host` | Address of the robot base (port `8101`). |
| `rplidar_serial_port`, `rplidar_serial_baudrate` | The lidar device. `460800` for the RPLIDAR C1; an A1 uses `115200`, A2/A3/S-series often `256000`. |
| `laser_yaw` | Mounting yaw of the lidar, `3.14159265` by default. Set `0.0` if obstacles in front of the robot appear behind it in RViz. |
| `use_teleop`, `use_rviz` | Start or skip the teleoperation terminal and RViz. |

Drive slowly. Use short straight movements and slow rotations, and avoid fast
spins, wheel slip, collisions and pushing the robot by hand. Start by turning
gently in place so the lidar sees the nearby walls, trace the perimeter of each
room, then fill the centre. Revisit mapped areas to help loop closure.

## Saving the map

With the SLAM launch still running, since the saver subscribes to the live map:

```bash
cd pioneer_aria_slam/maps
ros2 run nav2_map_server map_saver_cli -f <map_name>
```

This writes `<map_name>.pgm` and `<map_name>.yaml`. Rebuild the package so the
launch files can find the new map, and pass it with `map:=` (document 4).

## What the map file contains, and a trap in it

The saver writes three values: `0` where a scan hit an obstacle, `254` where a
scan passed through free space, and `205` where no scan has ever reached. In the
campaign map, `205` covers about two thirds of the image.

With the usual `free_thresh: 0.25` of the yaml, a cell of value `205` falls on
the **free** side of the threshold. Any tool that applies the yaml thresholds,
Nav2 included, therefore reads never-observed space as free floor. The reported
campaign is not affected: none of its route samples and none of its fifteen
surveyed poses lie on a `205` cell. When choosing a **new** point, measure
clearance against value `254` only, treat `0` and `205` as blocked, and check
that the point can be reached from the route. `pioneer_aria_slam/scripts/plot_join_point.py`
reads the map in these three states and is a template for such a check.

## Editing the map

The campaign map is an edited copy of the raw map (`_edit` suffix). Editing
means painting fixed obstacles that the lidar misses, or removing transient ones,
in an image editor, keeping the three values above. Keep the raw map beside the
edited one so the edit can be repeated.
