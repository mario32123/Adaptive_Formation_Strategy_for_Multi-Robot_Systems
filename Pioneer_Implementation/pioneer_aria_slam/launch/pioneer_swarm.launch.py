"""
Brings up the swarm -- LEIA, LABROVIS and CIC -- localised against one map.

What this launch is for
-----------------------
The physical formation experiments. It puts the robots on the network, gives
each one its own odometry and its own AMCL, and stops there: no planner, no
controller, no behaviour tree. The swarm controller does the driving, and a Nav2
stack running underneath would be a second thing sending /cmd_vel.

Any subset can be brought up, so a flat battery or a robot left on the bench
does not block the session:

    ros2 launch pioneer_aria_slam pioneer_swarm.launch.py use_cic:=false

pioneer_two_robots.launch.py is that same call under its old name.

Frames
------
One map, one odometry tree per robot, so none of them can claim another's:

    map
     +-- leia/odom     -> leia/base_link     -> leia/laser
     +-- labrovis/odom -> labrovis/base_link -> labrovis/laser
     +-- cic/odom      -> cic/base_link      -> cic/laser

Each AMCL publishes map -> <robot>/odom. The bridges publish the rest.

Calibration
-----------
Each robot carries its own, from config/robots/<name>.yaml: LEIA with its gyro
disabled because its own is faulty, LABROVIS with its gyro on and a separate
rotation factor per direction because its motors do not match, CIC with its gyro
on and no correction at all because it was measured and needed none. Getting
these crossed does not raise an error, it just makes one robot believe things
about itself that are true of another.

Usage
-----
    ros2 launch pioneer_aria_slam pioneer_swarm.launch.py

    ros2 launch pioneer_aria_slam pioneer_swarm.launch.py \
        leia_host:=192.168.31.100 labrovis_host:=192.168.31.248 \
        cic_host:=192.168.31.247

Every lidar arrives through its own socat tunnel, one pty each; see
docs/two_robot_pilot_protocol.md for the robot-side commands.

Author:
    Mario Andres Pastrana Triana (mario.pastrana@ieee.org)
    EVA/MARIA PROJECT - University of Brasilia-(FGA)
"""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess, GroupAction
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node, PushRosNamespace
from launch_ros.parameter_descriptions import ParameterValue
from launch_ros.substitutions import FindPackageShare


### The robots of the swarm, ordered from the leader outwards, which is the
### order the formation chain uses. Everything that differs between them lives
### in these entries or in the yaml files they point at, so a fourth robot is
### one more entry rather than another copy of the launch.

ROBOTS = ("leia", "labrovis", "cic")

### Where each one is expected on the network, and the pty its lidar tunnel
### writes to. Overridable one by one from the command line.

HOSTS = {
    "leia": "192.168.31.100",
    "labrovis": "192.168.31.248",
    "cic": "192.168.31.247",
}

ROLES = {
    "leia": "the leader",
    "labrovis": "the first follower",
    "cic": "the second follower, tail of the chain",
}


def stack_of(name, package_share):
    """
    Everything one robot needs: its base, its laser, its frames, its AMCL.

    Grouped under the robot's namespace, so the topics say which robot they
    belong to without anyone having to remember a number, and conditioned on
    use_<name> so the group simply does not exist when that robot is left out.

    Arguments:

        name          (String)      = robot name, which is also its namespace
        package_share (Substitution) = share directory of this package

    Return:

        (GroupAction) = the nodes of that robot
    """
    host = LaunchConfiguration("%s_host" % name)
    tunnel = LaunchConfiguration("%s_lidar" % name)

    calibration = PathJoinSubstitution(
        [package_share, "config", "robots", "%s.yaml" % name])

    amcl_params = PathJoinSubstitution(
        [package_share, "config", "robots", "amcl_%s.yaml" % name])

    bridge = Node(
        package="pioneer_aria_slam",
        executable="pioneer_aria_ros2_slam_bridge",
        name="bridge",
        output="screen",
        emulate_tty=True,
        respawn=True,
        respawn_delay=5.0,
        parameters=[
            {
                "remote_host": ParameterValue(host, value_type=str),
                "remote_port": 8101,

                ### Absolute, not relative: the namespace would otherwise be
                ### applied twice, once by the group and once by the topic name
                ### the bridge is given.

                "cmd_vel_topic": "/%s/cmd_vel" % name,
                "odom_topic": "/%s/odom" % name,
                "scan_topic": "/%s/scan" % name,
                "odom_frame_id": "%s/odom" % name,
                "base_frame_id": "%s/base_link" % name,
                "scan_frame_id": "%s/laser" % name,

                "connect_laser": False,
                ### On since 2026-11-01. The ring is the sensor this swarm
                ### was missing: the lidar is one plane 0.15 m ahead of the
                ### turning centre, read by the controller through four
                ### forward slits at 55, 20, -15 and -42 degrees, so a
                ### teammate 0.3 m off the side does not exist for it. The
                ### sonar covers the whole body at short range, which is
                ### exactly where two robots of a chain meet.
                "publish_sonar": True,
                "sonar_frame_prefix": name + "/",
                "publish_tf": True,
                "reset_odom_on_start": True,
                "publish_rate_hz": 20.0,
                "cmd_vel_timeout_s": 0.5,
                "max_linear_mps": 0.25,
                "max_angular_radps": 0.8,
            },

            ### Last, so what each robot was measured to need wins.
            calibration,
        ],
    )

    ### The lidar tunnel, which used to be three commands typed before the
    ### launch and is now part of it.
    ###
    ### The robot serves /dev/ttyUSB0 on TCP 8102 and this exposes it here as a
    ### pty that rplidar_node can open. Leaving it outside the launch made the
    ### whole stack depend on a step with nothing to check it: on 2026-11-01 it
    ### was skipped, the three rplidar_node processes died at startup on a
    ### serial port that was not there, and because they carried no respawn they
    ### stayed dead. Everything downstream then looked healthy and empty. The
    ### bases were connected, map_server and the three amcl nodes all read
    ### active, and nothing could be drawn in the map frame at all, because
    ### without a scan amcl never publishes map to odom.
    ###
    ### The stale link is removed first: socat will not create a pty over a
    ### path that already exists, and the previous run leaves one behind.

    socat = ExecuteProcess(
        cmd=["bash", "-c",
             ["rm -f ", tunnel,
              " && exec socat -d -d pty,link=", tunnel,
              ",raw,echo=0,mode=666 TCP:", host, ":8102"]],
        name="tunnel_%s" % name,
        output="screen",
        respawn=True,
        respawn_delay=5.0,
        condition=IfCondition(LaunchConfiguration("use_tunnels")),
    )

    lidar = Node(
        package="rplidar_ros",
        executable="rplidar_node",
        name="rplidar",
        output="screen",

        ### So that the order of the two stops mattering. The tunnel and this
        ### start together, and whichever wins, a lidar that opened nothing
        ### tries again five seconds later instead of leaving the stack without
        ### a scan for the rest of the session.

        respawn=True,
        respawn_delay=5.0,
        parameters=[{
            "serial_port": tunnel,
            "serial_baudrate": 460800,
            "frame_id": "%s/laser" % name,
            "inverted": False,
            "angle_compensate": True,
        }],
        remappings=[("scan", "/%s/scan" % name)],
    )

    laser_tf = Node(
        package="tf2_ros",
        executable="static_transform_publisher",
        name="laser_tf",
        output="screen",
        arguments=[
            "--x", LaunchConfiguration("%s_laser_x" % name),
            "--y", LaunchConfiguration("%s_laser_y" % name),
            "--z", LaunchConfiguration("laser_z"),
            "--roll", "0.0", "--pitch", "0.0",
            "--yaw", LaunchConfiguration("%s_laser_yaw" % name),
            "--frame-id", "%s/base_link" % name,
            "--child-frame-id", "%s/laser" % name,
        ],
    )

    amcl = Node(
        package="nav2_amcl",
        executable="amcl",
        name="amcl",
        output="screen",
        parameters=[amcl_params],
        remappings=[("map", "/map")],
    )

    ### The manager goes inside the namespace with the node it manages. Nav2
    ### nodes report liveness on a relative topic called "bond", so inside a
    ### namespace that becomes /<robot>/bond, while a manager in the root
    ### listens on /bond and never hears it: "Server leia/amcl was unable to be
    ### reached after 4.00s by bond", and the whole bringup aborts. One manager
    ### per namespace keeps each bond where its manager is listening.

    lifecycle = Node(
        package="nav2_lifecycle_manager",
        executable="lifecycle_manager",
        name="lifecycle_manager",
        output="screen",
        parameters=[{
            "use_sim_time": False,
            "autostart": True,
            "node_names": ["amcl"],
        }],
    )

    ### socat is an ExecuteProcess and PushRosNamespace does not touch it, so
    ### it sits in the group only to be switched off with the robot.

    return GroupAction(
        [PushRosNamespace(name), socat, bridge, lidar, laser_tf, amcl,
         lifecycle],
        condition=IfCondition(LaunchConfiguration("use_%s" % name)),
    )


def arguments_of(name):
    """
    The command-line arguments belonging to one robot.

    Arguments:

        name (String) = robot name

    Return:

        (List) = its DeclareLaunchArgument actions
    """
    return [
        DeclareLaunchArgument(
            "use_%s" % name, default_value="true",
            description="Bring %s up. False leaves it out entirely." % name.upper()),
        DeclareLaunchArgument(
            "%s_host" % name, default_value=HOSTS[name],
            description="%s, %s." % (name.upper(), ROLES[name])),
        DeclareLaunchArgument(
            "%s_lidar" % name, default_value="/tmp/rplidar_%s" % name,
            description="pty of %s's lidar tunnel." % name.upper()),

        ### Per robot, not shared, because a wrong mounting angle looks like bad
        ### localisation and not like a wrong number, and because the three were
        ### not mounted on the same day by the same hands. The default is the
        ### backwards mounting the first two were measured to have.

        DeclareLaunchArgument(
            "%s_laser_yaw" % name, default_value="3.14159265",
            description="Mounting angle of %s's lidar in its base frame." % name.upper()),

        ### Where the lidar sits on the robot, measured from the point the robot
        ### turns about, which is what the odometry describes and therefore what
        ### base_link is. These were 0.0 until 2026-10-29, when a photograph
        ### showed the lidar mounted well forward of it on all three machines.
        ###
        ### Zero here is not a harmless approximation. Turning in place moves the
        ### lidar along an arc of this radius while the transform insists it has
        ### not moved at all, so every turn hands AMCL a contradiction between
        ### what the wheels report and what the scan shows. It also means the
        ### pose published for a robot is the pose of its lidar, which is the
        ### point the formation is then built on.

        ### Measured with a tape on 2026-10-29: 15 cm ahead of the turning
        ### centre and 2 cm to its left. The three carry the same mounting,
        ### confirmed by the operator, so they share the numbers; they are
        ### declared per robot anyway, because the day one is remounted the
        ### others should not have to move with it.

        DeclareLaunchArgument(
            "%s_laser_x" % name, default_value="0.15",
            description="Lidar of %s ahead of the turning centre, in metres." % name.upper()),
        DeclareLaunchArgument(
            "%s_laser_y" % name, default_value="0.02",
            description="Lidar of %s to the left of the centre line, in metres." % name.upper()),
    ]


def generate_launch_description():
    package_share = FindPackageShare("pioneer_aria_slam")

    map_server = Node(
        package="nav2_map_server",
        executable="map_server",
        name="map_server",
        output="screen",
        parameters=[{
            "yaml_filename": LaunchConfiguration("map"),
            "use_sim_time": False,
        }],
    )

    ### Only the map here. Each robot's AMCL is managed from inside its own
    ### namespace, for the bond reason explained in stack_of().

    lifecycle = Node(
        package="nav2_lifecycle_manager",
        executable="lifecycle_manager",
        name="lifecycle_manager_map",
        output="screen",
        parameters=[{
            "use_sim_time": False,
            "autostart": True,
            "node_names": ["map_server"],
        }],
    )

    rviz = Node(
        package="rviz2",
        executable="rviz2",
        name="rviz2",
        output="screen",
        arguments=["-d", LaunchConfiguration("rviz_config_file")],

        ### Software rendering, the way pioneer_navigation.launch.py does it.
        ### Without this RViz segfaults under WSLg instead of opening.

        additional_env={"QT_QPA_PLATFORM": "xcb", "LIBGL_ALWAYS_SOFTWARE": "1"},
        condition=IfCondition(LaunchConfiguration("use_rviz")),
    )

    arguments = [
        DeclareLaunchArgument(
            "map",
            default_value=PathJoinSubstitution(
                [package_share, "maps", "mapa_pioneer_2026_10_04_edit.yaml"]),
            description="Map every robot localises against."),
        DeclareLaunchArgument("laser_z", default_value="0.25"),
        DeclareLaunchArgument("use_rviz", default_value="true"),

        ### Pass false when the tunnels are already up, started by hand or by a
        ### previous launch. Two socat processes pointed at one pty path is the
        ### same fault as two bridges on one robot: the second removes the first
        ### one's link and both keep reading the robot, which reads as a lidar
        ### that will not sync.

        DeclareLaunchArgument("use_tunnels", default_value="true"),
        DeclareLaunchArgument(
            "rviz_config_file",
            default_value=PathJoinSubstitution(
                [package_share, "rviz", "pioneer_swarm.rviz"])),
    ]

    for name in ROBOTS:
        arguments += arguments_of(name)

    return LaunchDescription(
        arguments
        + [map_server, lifecycle, rviz]
        + [stack_of(name, package_share) for name in ROBOTS]
    )
