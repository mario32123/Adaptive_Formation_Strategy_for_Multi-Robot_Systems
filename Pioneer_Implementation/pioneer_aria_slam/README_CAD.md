# Pioneer 3-AT CAD model for RViz

This package can show the Pioneer 3-AT model in RViz in two modes:

- `use_cad_mesh:=false`: simple geometric preview that works immediately.
- `use_cad_mesh:=true`: detailed CAD mesh exported from `pioneer_files_CAD/pioneer3at.blend`.

The Blender model is not distributed with this repository. Place it at
`Pioneer_Implementation/pioneer_files_CAD/pioneer3at.blend` before exporting.

## 1. Export the Blender CAD mesh

Install Blender if the command is not available:

```bash
sudo apt update
sudo apt install blender
```

Then export the combined STL:

```bash
cd Pioneer_Implementation

./pioneer_aria_slam/scripts/export_pioneer3at_cad.sh
```

The important output file is:

```text
pioneer_aria_slam/meshes/pioneer3at_all.stl
```

## 2. Build the ROS2 package

```bash
cd Pioneer_Implementation
source /opt/ros/humble/setup.bash

colcon build --symlink-install --packages-select pioneer_aria_slam \
  --cmake-args -DARIA_ROOT=/path/to/ARIA

source install/setup.bash
```

## 3. View the model in RViz

Preview without CAD mesh:

```bash
ros2 launch pioneer_aria_slam view_pioneer_model.launch.py use_cad_mesh:=false
```

Detailed CAD after export:

```bash
ros2 launch pioneer_aria_slam view_pioneer_model.launch.py use_cad_mesh:=true
```

## 4. Show the model during SLAM or navigation

After the mesh is exported and the package is rebuilt, the same URDF can be
published together with the navigation or SLAM TF tree. Keep the real laser TF
coming from the existing launch argument `publish_laser_tf`.

For SLAM:

```bash
ros2 launch pioneer_aria_slam pioneer_slam.launch.py \
  remote_host:=<robot-address> \
  publish_robot_model:=true \
  use_cad_mesh:=true
```

For navigation:

```bash
ros2 launch pioneer_aria_slam pioneer_navigation.launch.py \
  remote_host:=<robot-address> \
  map:=$PWD/pioneer_aria_slam/maps/mapa_pioneer_2026_10_04_edit.yaml \
  publish_robot_model:=true \
  use_cad_mesh:=true
```
