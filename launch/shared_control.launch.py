from launch import LaunchDescription
from launch.substitutions import LaunchConfiguration
from launch.substitutions import PathJoinSubstitution
from launch_ros.substitutions import FindPackageShare
from launch_ros.actions import Node, DeclareLaunchArgument,IncludeLaunchDescription

def get_launch_description():
    ld = LaunchDescription()

    arg_dial_topic = DeclareLaunchArgument('dial_topic', default_value='/arbitration_joy')

    arg_paradigm = DeclareLaunchArgument("paradigm",default_value="adjustable_auton")
    arg_log_dir = DeclareLaunchArgument("log-dir",default_value=PathJoinSubstitution(FindPackageShare("shared_control"),"trial_data"))
    arg_object_file = DeclareLaunchArgument("object-file",default_value=PathJoinSubstitution(FindPackageShare("shared_control"),"config","default_objects.yaml"))
    arg_alpha_max = DeclareLaunchArgument("alpha-max",default_value=0.8)
    arg_alpha_min = DeclareLaunchArgument("alpha-min",default_value=0.2)
    arg_conf_min = DeclareLaunchArgument("conf-min",default_value=0.4)
    arg_conf_max = DeclareLaunchArgument("conf-max",default_value=0.7)
    arg_input_interface = DeclareLaunchArgument("input-interface",default_value="generic_joystick")
    arg_num_input_dofs = DeclareLaunchArgument("num-input-dofs",default_value=3)
    arg_config_file = DeclareLaunchArgument('config_file',default_value='')

    inputs_to_joy_launch = IncludeLaunchDescription(
            PathJoinSubstitution(FindPackageShare('shared_control'),'launch','inputs_to_joy.launch.py'),
            launch_arguments={'dial_topic': LaunchConfiguration('dial_topic')}.items()
        )

    args_launch_args = {
        "paradigm": LaunchConfiguration("paradigm"),
        "log-dir": LaunchConfiguration("log-dir"),
        "object-file": LaunchConfiguration("object-file"),
        "alpha-max": LaunchConfiguration("alpha-max"),
        "alpha-min": LaunchConfiguration("alpha-min"),
        "conf-max": LaunchConfiguration("conf-max"),
        "conf-min": LaunchConfiguration("conf-min"),
        "input-interface": LaunchConfiguration("input-interface"),
        "num-input-dofs": LaunchConfiguration("num-input-dofs"),
        "config_file": LaunchConfiguration("config_file")
    }

    sh_control_hdlr_launch = IncludeLaunchDescription(
            PathJoinSubstitution(FindPackageShare("shared_control"),'launch','shared_control_handler.launch.py'),
            launch_arguments=args_launch_args.items()
        )
    ld.add_action(arg_dial_topic)
    ld.add_action(arg_paradigm)
    ld.add_action(arg_log_dir)
    ld.add_action(arg_object_file)
    ld.add_action(arg_alpha_max)
    ld.add_action(arg_alpha_min)
    ld.add_action(arg_conf_max)
    ld.add_action(arg_conf_min)
    ld.add_action(arg_input_interface)
    ld.add_action(arg_num_input_dofs)
    ld.add_action(arg_config_file)
    ld.add_action(inputs_to_joy_launch)
    ld.add_action(sh_control_hdlr_launch)

    return ld
