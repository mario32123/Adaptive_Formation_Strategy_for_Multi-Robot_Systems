from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess
from launch.conditions import IfCondition
from launch.substitutions import Command, LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    package_share = FindPackageShare("pioneer_aria_slam")

    host_last_octet = LaunchConfiguration("host_last_octet")
    remote_host = LaunchConfiguration("remote_host")
    remote_port = LaunchConfiguration("remote_port")
    disable_gyro = LaunchConfiguration("disable_gyro")
    odometry_scale = LaunchConfiguration("odometry_scale")
    rotation_scale = LaunchConfiguration("rotation_scale")
    robot_params_file = LaunchConfiguration("robot_params_file")
    use_rplidar = LaunchConfiguration("use_rplidar")
    publish_laser_tf = LaunchConfiguration("publish_laser_tf")
    publish_scan_viz = LaunchConfiguration("publish_scan_viz")
    scan_viz_delay = LaunchConfiguration("scan_viz_delay")
    rplidar_serial_port = LaunchConfiguration("rplidar_serial_port")
    rplidar_serial_baudrate = LaunchConfiguration("rplidar_serial_baudrate")
    rplidar_frame_id = LaunchConfiguration("rplidar_frame_id")
    rplidar_scan_mode = LaunchConfiguration("rplidar_scan_mode")
    rplidar_inverted = LaunchConfiguration("rplidar_inverted")
    laser_x = LaunchConfiguration("laser_x")
    laser_y = LaunchConfiguration("laser_y")
    laser_z = LaunchConfiguration("laser_z")
    laser_yaw = LaunchConfiguration("laser_yaw")
    publish_robot_model = LaunchConfiguration("publish_robot_model")
    use_cad_mesh = LaunchConfiguration("use_cad_mesh")
    mesh_scale = LaunchConfiguration("mesh_scale")
    map_yaml_file = LaunchConfiguration("map")
    params_file = LaunchConfiguration("params_file")
    use_rviz = LaunchConfiguration("use_rviz")
    rviz_config_file = LaunchConfiguration("rviz_config_file")
    use_teleop = LaunchConfiguration("use_teleop")

    bridge_node = Node(
        package="pioneer_aria_slam",
        executable="pioneer_aria_ros2_slam_bridge",
        name="pioneer_aria_bridge",
        output="screen",
        emulate_tty=True,
        respawn=True,
        respawn_delay=5.0,
        parameters=[
            {
                "host_last_octet": ParameterValue(host_last_octet, value_type=int),
                "remote_host": ParameterValue(remote_host, value_type=str),
                "remote_port": ParameterValue(remote_port, value_type=int),
                "disable_gyro": ParameterValue(disable_gyro, value_type=bool),
                "odometry_scale": ParameterValue(odometry_scale, value_type=float),
                "rotation_scale": ParameterValue(rotation_scale, value_type=float),
                "cmd_vel_topic": "/cmd_vel",
                "odom_topic": "/odom",
                "scan_topic": "/scan",
                "odom_frame_id": "odom",
                "base_frame_id": "base_link",
                "scan_frame_id": rplidar_frame_id,
                "connect_laser": False,
                "force_laser_connect": False,
                "publish_sonar": True,
                "publish_tf": True,
                "reset_odom_on_start": True,
                "stabilize_stationary_heading": True,
                "publish_rate_hz": 20.0,
                "cmd_vel_timeout_s": 0.5,
                "max_linear_mps": 0.25,
                "max_angular_radps": 0.8,
            },
            robot_params_file,
        ],
    )

    rplidar_node = Node(
        package="rplidar_ros",
        executable="rplidar_node",
        name="rplidar_node",
        output="screen",
        parameters=[
            {
                "serial_port": rplidar_serial_port,
                "serial_baudrate": ParameterValue(rplidar_serial_baudrate, value_type=int),
                "frame_id": rplidar_frame_id,
                "inverted": ParameterValue(rplidar_inverted, value_type=bool),
                "angle_compensate": True,
                "scan_mode": rplidar_scan_mode,
            }
        ],
        remappings=[
            ("scan", "/scan"),
        ],
        condition=IfCondition(use_rplidar),
    )

    laser_tf_node = Node(
        package="tf2_ros",
        executable="static_transform_publisher",
        name="base_link_to_rplidar_tf",
        output="screen",
        arguments=[
            "--x",
            laser_x,
            "--y",
            laser_y,
            "--z",
            laser_z,
            "--roll",
            "0.0",
            "--pitch",
            "0.0",
            "--yaw",
            laser_yaw,
            "--frame-id",
            "base_link",
            "--child-frame-id",
            rplidar_frame_id,
        ],
        condition=IfCondition(publish_laser_tf),
    )

    scan_viz_republisher = Node(
        package="pioneer_aria_slam",
        executable="scan_viz_republisher.py",
        name="scan_viz_republisher",
        output="screen",
        parameters=[
            {
                "input_topic": "/scan",
                "output_topic": "/scan_viz",
                "stamp_delay_s": ParameterValue(scan_viz_delay, value_type=float),
                "use_latest_tf_time": False,
            }
        ],
        condition=IfCondition(publish_scan_viz),
    )

    robot_description = ParameterValue(
        Command(
            [
                "xacro ",
                PathJoinSubstitution(
                    [package_share, "urdf", "pioneer3at_cad.urdf.xacro"]
                ),
                " use_cad_mesh:=",
                use_cad_mesh,
                " mesh_scale:=",
                mesh_scale,
            ]
        ),
        value_type=str,
    )

    robot_state_publisher = Node(
        package="robot_state_publisher",
        executable="robot_state_publisher",
        name="pioneer_robot_state_publisher",
        output="screen",
        parameters=[
            {
                "robot_description": robot_description,
                "use_sim_time": False,
            }
        ],
        condition=IfCondition(publish_robot_model),
    )

    map_server = Node(
        package="nav2_map_server",
        executable="map_server",
        name="map_server",
        output="screen",
        parameters=[
            params_file,
            {
                "yaml_filename": map_yaml_file,
                "use_sim_time": False,
            },
        ],
    )

    amcl = Node(
        package="nav2_amcl",
        executable="amcl",
        name="amcl",
        output="screen",
        parameters=[params_file],
    )

    controller_server = Node(
        package="nav2_controller",
        executable="controller_server",
        name="controller_server",
        output="screen",
        parameters=[params_file],
    )

    planner_server = Node(
        package="nav2_planner",
        executable="planner_server",
        name="planner_server",
        output="screen",
        parameters=[params_file],
    )

    behavior_server = Node(
        package="nav2_behaviors",
        executable="behavior_server",
        name="behavior_server",
        output="screen",
        parameters=[params_file],
    )

    bt_navigator = Node(
        package="nav2_bt_navigator",
        executable="bt_navigator",
        name="bt_navigator",
        output="screen",
        parameters=[params_file],
    )

    waypoint_follower = Node(
        package="nav2_waypoint_follower",
        executable="waypoint_follower",
        name="waypoint_follower",
        output="screen",
        parameters=[params_file],
    )

    lifecycle_manager = Node(
        package="nav2_lifecycle_manager",
        executable="lifecycle_manager",
        name="lifecycle_manager_navigation",
        output="screen",
        parameters=[params_file],
    )

    rviz_node = Node(
        package="rviz2",
        executable="rviz2",
        name="rviz2_navigation",
        output="screen",
        arguments=["-d", rviz_config_file],
        additional_env={
            "QT_QPA_PLATFORM": "xcb",
            "LIBGL_ALWAYS_SOFTWARE": "1",
        },
        condition=IfCondition(use_rviz),
    )

    teleop_process = ExecuteProcess(
        cmd=[
            "xterm",
            "-T",
            "Pioneer manual teleop",
            "-e",
            "ros2",
            "run",
            "teleop_twist_keyboard",
            "teleop_twist_keyboard",
            "--ros-args",
            "-r",
            "/cmd_vel:=/cmd_vel",
        ],
        output="screen",
        condition=IfCondition(use_teleop),
    )

    return LaunchDescription(
        [
            DeclareLaunchArgument(
                "host_last_octet",
                default_value="21",
                description="Last number in the Pioneer IP address 192.168.0.X.",
            ),
            DeclareLaunchArgument(
                "remote_host",
                default_value="",
                description="Optional full robot IP. If empty, host_last_octet is used.",
            ),
            DeclareLaunchArgument(
                "robot_params_file",
                default_value=PathJoinSubstitution(
                    [package_share, "config", "robots", "default.yaml"]
                ),
                description=(
                    "Calibration of the particular robot: config/robots/leia.yaml, "
                    "labrovis.yaml, and so on. Loaded after the launch arguments, so "
                    "what a robot was measured to need wins over any default. This is "
                    "what keeps disable_gyro from being forgotten on the one robot "
                    "whose gyro is broken."
                ),
            ),
            DeclareLaunchArgument(
                "disable_gyro",
                default_value="false",
                description=(
                    "Switch off the internal gyro of the -sh controller. Needed on a "
                    "robot whose gyro bias was measured drifting with the robot still; "
                    "see scripts/stationary_drift_check.py. Not stored in the robot, so "
                    "it must be passed on every launch."
                ),
            ),
            DeclareLaunchArgument(
                "odometry_scale",
                default_value="1.0",
                description=(
                    "Ratio of the distance really travelled to the distance reported. "
                    "Measure it per robot with scripts/straight_line_test.py."
                ),
            ),
            DeclareLaunchArgument(
                "rotation_scale",
                default_value="1.0",
                description=(
                    "Ratio of the angle really turned to the angle reported. Measure it "
                    "per robot with scripts/rotation_test.py. Separate from "
                    "odometry_scale because it also carries the effective track width."
                ),
            ),
            DeclareLaunchArgument(
                "remote_port",
                default_value="8101",
                description="ARIA remote TCP port.",
            ),
            DeclareLaunchArgument(
                "use_rplidar",
                default_value="true",
                description="Run the ROS2 RPLidar driver and use it as the /scan source.",
            ),
            DeclareLaunchArgument(
                "publish_laser_tf",
                default_value="true",
                description=(
                    "Publish the static base_link -> laser transform. Keep true when "
                    "using an external /scan publisher."
                ),
            ),
            DeclareLaunchArgument(
                "publish_scan_viz",
                default_value="true",
                description=(
                    "Publish /scan_viz with a small timestamp delay so RViz can "
                    "display the laser scan reliably in the map frame."
                ),
            ),
            DeclareLaunchArgument(
                "scan_viz_delay",
                default_value="2.0",
                description="Timestamp delay, in seconds, applied only to /scan_viz.",
            ),
            DeclareLaunchArgument(
                "rplidar_serial_port",
                default_value="/tmp/rplidar",
                description="RPLidar serial device. Use /tmp/rplidar for remote socat.",
            ),
            DeclareLaunchArgument(
                "rplidar_serial_baudrate",
                default_value="460800",
                description="SLAMTEC RPLIDAR C1 baudrate.",
            ),
            DeclareLaunchArgument(
                "rplidar_frame_id",
                default_value="laser",
                description="Frame id used by the RPLidar LaserScan messages.",
            ),
            DeclareLaunchArgument(
                "rplidar_scan_mode",
                default_value="",
                description="Optional RPLidar scan mode. Leave empty for driver default.",
            ),
            DeclareLaunchArgument(
                "rplidar_inverted",
                default_value="false",
                description="Set true only if the laser scan appears mirrored left/right.",
            ),
            DeclareLaunchArgument(
                "laser_x",
                default_value="0.0",
                description="RPLidar x offset from base_link, in meters.",
            ),
            DeclareLaunchArgument(
                "laser_y",
                default_value="0.0",
                description="RPLidar y offset from base_link, in meters.",
            ),
            DeclareLaunchArgument(
                "laser_z",
                default_value="0.25",
                description="RPLidar z offset from base_link, in meters.",
            ),
            DeclareLaunchArgument(
                "laser_yaw",
                default_value="3.14159265",
                description="RPLidar yaw offset from base_link, in radians.",
            ),
            DeclareLaunchArgument(
                "publish_robot_model",
                default_value="true",
                description="Publish the Pioneer visual model to /robot_description for RViz.",
            ),
            DeclareLaunchArgument(
                "use_cad_mesh",
                default_value="false",
                description="Use the exported CAD STL instead of the geometric preview.",
            ),
            DeclareLaunchArgument(
                "mesh_scale",
                default_value="1.0",
                description="Scale factor applied to the CAD mesh.",
            ),
            DeclareLaunchArgument(
                "map",
                default_value=PathJoinSubstitution(
                    [package_share, "maps", "mapa_pioneer_LEIA.yaml"]
                ),
                description="Full path to the map yaml file.",
            ),
            DeclareLaunchArgument(
                "params_file",
                default_value=PathJoinSubstitution(
                    [package_share, "config", "nav2_pioneer_params.yaml"]
                ),
                description="Nav2 parameters file.",
            ),
            DeclareLaunchArgument(
                "use_rviz",
                default_value="true",
                description="Open RViz2 for localization and goal selection.",
            ),
            DeclareLaunchArgument(
                "rviz_config_file",
                default_value=PathJoinSubstitution(
                    [package_share, "rviz", "pioneer_navigation.rviz"]
                ),
                description="RViz2 navigation configuration file.",
            ),
            DeclareLaunchArgument(
                "use_teleop",
                default_value="false",
                description="Open manual teleop. Keep false during autonomous navigation.",
            ),
            bridge_node,
            rplidar_node,
            laser_tf_node,
            scan_viz_republisher,
            robot_state_publisher,
            map_server,
            amcl,
            controller_server,
            planner_server,
            behavior_server,
            bt_navigator,
            waypoint_follower,
            lifecycle_manager,
            rviz_node,
            teleop_process,
        ]
    )
