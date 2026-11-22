# 2. Installation

The campaign was run on Ubuntu 22.04 with ROS 2 Humble and Python 3.10.

## ROS 2 and system packages

Install ROS 2 Humble following the official instructions, then the packages the
launch files use:

```bash
sudo apt update
sudo apt install \
  ros-humble-slam-toolbox \
  ros-humble-rplidar-ros \
  ros-humble-navigation2 ros-humble-nav2-bringup \
  ros-humble-teleop-twist-keyboard \
  ros-humble-xacro ros-humble-robot-state-publisher \
  socat python3-colcon-common-extensions
```

`navigation2` provides the map server and AMCL. The planner, controller and
behavior tree of Nav2 are **not** used by the swarm: the mission does the
driving, and a Nav2 stack running underneath would be a second source of
`/cmd_vel`.

## Python packages

```bash
python3 -m pip install numpy scipy matplotlib pyyaml opencv-python
```

The campaign used numpy 1.26, scipy 1.12, matplotlib 3.5 and OpenCV 4.5.
OpenCV is needed only to render videos (document 8).

## ARIA

The bridge talks to the ARCOS firmware through **ARIA 2.9.4** (Adept
MobileRobots). Build it from source so that the directory contains both the
headers and the shared library:

```
<ARIA_ROOT>/include/Aria.h
<ARIA_ROOT>/lib/libAria.so
```

```bash
cd <ARIA_ROOT>
make
```

## Building the package

The colcon workspace is the `Pioneer_Implementation` folder itself:

```bash
cd Pioneer_Implementation
source /opt/ros/humble/setup.bash
export ARIA_ROOT=/path/to/ARIA
colcon build --symlink-install --packages-select pioneer_aria_slam
source install/setup.bash
```

`ARIA_ROOT` can also be passed as `--cmake-args -DARIA_ROOT=/path/to/ARIA`.
Without either, CMake looks in `/usr/local/Aria` and stops with an explicit
message if the headers or the library are missing. The compiler prints warnings
from the ARIA headers (`-Wdeprecated-copy`, `-Wunused-parameter`); they come
from ARIA and are harmless.

### Why `--symlink-install`

The Python nodes locate the shared libraries of this repository
(`../Leader_follower_Bio_inspired_CoppeliaSim/Libraries`) relative to their own
source file. With `--symlink-install` the installed nodes are links to the
sources, so that relative path resolves. Without it, point the nodes at the
libraries explicitly:

```bash
export ADAPTIVE_FORMATION_LIBRARIES=/path/to/repository/Leader_follower_Bio_inspired_CoppeliaSim/Libraries
```

or pass `-p swarm_libraries:=<same path>` to the node.

`--symlink-install` has a second advantage: edits to a Python node take effect
on the next `ros2 run` without rebuilding. Only changes to the C++ bridge,
`CMakeLists.txt` or installed data files need a new `colcon build`.

## Checking the build

```bash
ros2 pkg executables pioneer_aria_slam
```

lists the bridge and the Python nodes. A quick test that does not need robots:

```bash
python3 pioneer_aria_slam/scripts/compute_metrics.py sample_data/tour_23.csv -o /tmp/tour_23_metrics.csv
```

## Optional: the CAD model in RViz

`view_pioneer_model.launch.py` shows a simple geometric model of the robot with
no extra files. A detailed mesh can be exported from a Blender model of the
Pioneer 3-AT, which is not distributed with this repository. Place the model at
`Pioneer_Implementation/pioneer_files_CAD/pioneer3at.blend`, install Blender and
run:

```bash
./pioneer_aria_slam/scripts/export_pioneer3at_cad.sh
colcon build --symlink-install --packages-select pioneer_aria_slam
ros2 launch pioneer_aria_slam view_pioneer_model.launch.py use_cad_mesh:=true
```

`pioneer_aria_slam/README_CAD.md` gives the details.
