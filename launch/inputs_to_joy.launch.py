from launch import LaunchDescription
from launch_ros.actions import Node, DeclareLaunchArgument,IncludeLaunchDescription
from launch.substitutions import LaunchConfiguration
from launch.substitutions import PathJoinSubstitution
from launch_ros.substitutions import FindPackageShare

def get_launch_description():
    ld = LaunchDescription()
    arg_dial_topic = DeclareLaunchArgument('dial_topic', default_value='/arbitration_joy')

    dial_launch = IncludeLaunchDescription(
            PathJoinSubstitution(FindPackageShare('shared_control'),'launch','dial_to_joy.launch.py'),
            launch_arguments={'dial_topic': LaunchConfiguration('dial_topic')}.items()
        )

    joy_launch = IncludeLaunchDescription(PathJoinSubstitution(FindPackageShare('joy'),'launch','joy-launch.py'))
    
    ld.add_action(arg_dial_topic)
    ld.add_action(dial_launch)
    ld.add_action(joy_launch)
    return ld
