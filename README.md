# Running Instructions

These instructions assume you've installed ROS 2 on your machine and have installed `ros2_kortex`, which is Quartet's ROS 2 driver. You also should have installed HARP Lab code for Quartet, such as the `quartet_robot` package that is HARP Lab legacy code.

## Running Shared Control with Default Launch Arguments

If you just want to run shared control without thinking about the different launch arguments, go ahead and do this:

In the first terminal, start Quartet's driver

```bash
source /opt/ros/humble/setup.bash
ros2 launch kortex_bringup gen3.launch.py \
  robot_ip:=192.168.1.10 \
```

In another terminal, launch the main shared control launch file after cd'ing to your ROS2 workspace (called 'my_workspace' in this example)
```bash
source /opt/ros/humble/setup.bash
cd ~/my_workspace
source install/setup.bash
ros2 launch shared_control shared_control.launch.py
```

## Running Shared Control with Separate Launch Files

An alternative way to do what we just did in the above section is to launch the input_to_joy launch files separately from the shared control launch files. This can help with debugging.

In the first terminal, run Quartet's driver
```bash
source /opt/ros/humble/setup.bash
ros2 launch kortex_bringup gen3.launch.py \
  robot_ip:=192.168.1.10 \
```

In another terminal, launch the inputs_to_joy launch file after cd'ing to your ROS2 workspace (called 'my_workspace' in this example)
```bash
source /opt/ros/humble/setup.bash
cd ~/my_workspace
source install/setup.bash
ros2 launch shared_control inputs_to_joy.launch.py
```
This will launch the dial and joystick input to joy message nodes.

In a third terminal, launch the shared control handler launch file after cd'ing to your ROS2 workspace (called 'my_workspace' in this example)
```bash
source /opt/ros/humble/setup.bash
cd ~/my_workspace
source install/setup.bash
ros2 launch shared_control shared_control_handler.launch.py
```

## Running Shared Control with Different Launch Arguments
Here's a list of arguments you can provide to the launch commands you ran in the previous sections.

```
config_file : str, default='config/default_config.yaml'
    Path to a yaml file with launch arguments set. See the default_config.yaml file in the config directory of this package for the default config file
paradigm : str, default='adjustable_auton'
    The name of the shared autonomy paradigm to use. See shared_control_policy.py to see the options
log-dir : str, default='trial_data/'
    Path to where you want to save the recorded data. If None, assumes you don't want to record data
object-file : str, default='config/default_objects.yaml'
    Path to a yaml file containing your goal/object information. See the default_objects.yaml file in the config directory of this package for the default objects file
alpha-max : float (between 0 and 1), default=0.8
    The maximum allowable alpha value for the arbitration function
alpha-min : float (between 0 and 1), default=0.2
    The minimum allowable alpha value for the arbitration function
conf-max : float (between 0 and 1), default=0.7
    The maximum confidence at which to stop increasing alpha in arbitration
conf-min : float (between 0 and 1), default=0.4
    The minimum confidence at which to start increasing alpha in arbitration
input-interface : str, default="generic_joystick"
    The name of the input device used by the participant
num-input-dofs : int, default=3
    How many axes of movement you can control at once with the input interface (e.g. joystick)
```

So now let's show some examples:

First, launch Quartet's driver in a fresh terminal
```bash
source /opt/ros/humble/setup.bash
ros2 launch kortex_bringup gen3.launch.py \
  robot_ip:=192.168.1.10 \
```

In another terminal, launch the input interfaces after cd'ing to your ROS2 workspace (called 'my_workspace' in this example)
```bash
source /opt/ros/humble/setup.bash
cd ~/my_workspace
source install/setup.bash
ros2 launch shared_control inputs_to_joy.launch.py
```

In another terminal, we'll launch our shared control handler but with some different arguments after cd'ing to your ROS2 workspace (called 'my_workspace' in this example)
```bash
source /opt/ros/humble/setup.bash
cd ~/my_workspace
source install/setup.bash
ros2 launch shared_control shared_control_handler.launch.py paradigm:='adjustable_disagree_auton_multi_goal' alpha-max:=1.0 alpha-min:=0.0
```

And that should work like a dream. And if it doesn't, I am very sorry.


## Troubleshooting dial

```bash
sudo setfacl -m u:harplab:rw /dev/input/by-id/usb-http:___iWit_USB_Controller-event-kbd
```
