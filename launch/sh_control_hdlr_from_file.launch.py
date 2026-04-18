from launch import LaunchDescription
from launch_ros.actions import Node, DeclareLaunchArgument,IncludeLaunchDescription
from launch.substitutions import PathJoinSubstitution
from launch_ros.substitutions import FindPackageShare
from launch.substitutions import LaunchConfiguration

def get_launch_description():
    ld = LaunchDescription()

    arg_config_file = DeclareLaunchArgument('config_file',default_value=PathJoinSubstitution(FindPackageShare("shared_control"),'config','default_config.yaml'))

    params = {
        'config-file': LaunchConfiguration('config_file')
    }
    hdlr_node = Node(
            name='shared_control_handler',
            package='shared_control',
            executable='shared_control_handler',
            parameters=[params]
        )
    ld.add_action(arg_config_file)
    ld.add_action(hdlr_node)

    return ld
