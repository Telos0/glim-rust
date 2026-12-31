from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument("config_path", description="Directory with the config.json of GLIM"),
        DeclareLaunchArgument("dump_path", default_value="/tmp/dump", description="Where the map is saved at the end"),
        DeclareLaunchArgument("map_path", default_value="", description="A finished map. The node then finds the robot in it, and makes no map"),
        DeclareLaunchArgument("auto_global_localization", default_value="false", description="With map_path: search the whole map at the start"),
        DeclareLaunchArgument("rviz", default_value="false", description="Also start RViz"),
        Node(
            package="glim_rust_ros",
            executable="glim_rosnode",
            output="screen",
            parameters=[{
                "config_path": LaunchConfiguration("config_path"),
                "dump_path": LaunchConfiguration("dump_path"),
                "map_path": ParameterValue(LaunchConfiguration("map_path"), value_type=str),
                "auto_global_localization": ParameterValue(LaunchConfiguration("auto_global_localization"), value_type=bool),
            }],
            # Finishing the map takes a while after Ctrl-C. By default launch kills the node after 5 seconds.
            sigterm_timeout="120",
            sigkill_timeout="10",
        ),
        Node(
            package="rviz2",
            executable="rviz2",
            arguments=["-d", PathJoinSubstitution([FindPackageShare("glim_rust_ros"), "rviz", "glim_rust.rviz"])],
            condition=IfCondition(LaunchConfiguration("rviz")),
        ),
    ])
