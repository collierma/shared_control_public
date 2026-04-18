from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument,IncludeLaunchDescription
from launch_ros.actions import Node
from launch.substitutions import LaunchConfiguration

def generate_launch_description():
    ld = LaunchDescription()

    arg_dial_topic = DeclareLaunchArgument('dial_topic', default_value='/arbitration_joy')
    dial_node_params = {
        'joy-topic': LaunchConfiguration('dial_topic')
    }
    dial_node = Node(
            name="dial_to_joy_publisher",
            package="shared_control",
            executable="dial_to_joy_publisher",
            parameters=[dial_node_params],
            output="screen"
        )

    ld.add_action(arg_dial_topic)
    ld.add_action(dial_node)
    return ld
