# pioneer_aria_slam

ROS 2 Humble package of the Pioneer 3-AT swarm: the bridge between ROS 2 and the
ARCOS firmware, the launch files for mapping and for the three-robot swarm, the
per-robot configuration, the map, the inspection stations and routes, the
mission nodes and the analysis scripts.

The documentation of how to install, run and analyze the system is in
[`../README.md`](../README.md) and [`../docs/`](../docs/).

| Directory | Content |
| --- | --- |
| `src/` | `pioneer_aria_ros2_slam_bridge.cpp`: ARIA bridge publishing odometry, sonar and transforms, and accepting `cmd_vel`. |
| `launch/` | `pioneer_swarm.launch.py` (the three robots with localization), `pioneer_slam.launch.py` (mapping with one robot), `pioneer_navigation.launch.py` (Nav2 with one robot), `view_pioneer_model.launch.py` (robot model in RViz). |
| `scripts/` | Mission and formation nodes, calibration tests, route planning, metrics, figures and videos. |
| `config/` | Stations, routes, SLAM and Nav2 parameters, and the AMCL and calibration file of each robot under `robots/`. |
| `maps/` | The occupancy grid of the campaign, raw and edited. |
| `urdf/`, `meshes/`, `rviz/` | Robot model and RViz configurations. |
