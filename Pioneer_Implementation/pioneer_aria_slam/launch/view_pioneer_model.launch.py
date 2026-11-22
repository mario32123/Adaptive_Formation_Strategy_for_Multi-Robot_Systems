from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition
from launch.substitutions import Command, LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    package_share = FindPackageShare("pioneer_aria_slam")

    use_cad_mesh = LaunchConfiguration("use_cad_mesh")
    mesh_scale = LaunchConfiguration("mesh_scale")
    rviz_config_file = LaunchConfiguration("rviz_config_file")
    use_rviz = LaunchConfiguration("use_rviz")

    xacro_file = PathJoinSubstitution(
        [package_share, "urdf", "pioneer3at_cad.urdf.xacro"]
    )

    robot_description = ParameterValue(
        Command(
            [
                "xacro ",
                xacro_file,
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
    )

    rviz_node = Node(
        package="rviz2",
        executable="rviz2",
        name="rviz2_pioneer_model",
        output="screen",
        arguments=["-d", rviz_config_file],
        condition=IfCondition(use_rviz),
        additional_env={
            "QT_QPA_PLATFORM": "xcb",
            "LIBGL_ALWAYS_SOFTWARE": "1",
        },
    )

    return LaunchDescription(
        [
            DeclareLaunchArgument(
                "use_cad_mesh",
                default_value="false",
                description=(
                    "Use pioneer_aria_slam/meshes/pioneer3at_all.stl. "
                    "Set true after exporting the Blender CAD mesh."
                ),
            ),
            DeclareLaunchArgument(
                "mesh_scale",
                default_value="1.0",
                description="Scale factor applied to the CAD mesh.",
            ),
            DeclareLaunchArgument(
                "use_rviz",
                default_value="true",
                description="Open RViz2 to inspect the robot model.",
            ),
            DeclareLaunchArgument(
                "rviz_config_file",
                default_value=PathJoinSubstitution(
                    [package_share, "rviz", "pioneer_model.rviz"]
                ),
                description="RViz2 robot model configuration file.",
            ),
            robot_state_publisher,
            rviz_node,
        ]
    )
