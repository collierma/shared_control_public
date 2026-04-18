import rclpy
from rclpy.node import Node
import traceback
import copy
import numpy as np
import csv
import os
from collections import OrderedDict
import threading
import argparse
import yaml
import tf_transformations as transmethods

from shared_control.goal import QuaternionDistance

from sensor_msgs.msg import JointState

from quartet_robot import QuartetRobot
from quartet_robot import utils
from std_msgs.msg import String

from ament_index_python.packages import get_package_share_directory

from rclpy.executors import MultiThreadedExecutor

from geometry_msgs.msg import Twist
from shared_control_msgs.msg import Thetas,ThetasStamped,SharedControlIteration, GoalDistribution
from shared_control_msgs.msg import Mode,ModeSwitch,TeleopState,GoalStatus,EEProximity,TrialStatus,AllGoalsStatus

from shared_control.assist_policies import AssistancePolicy
from shared_control import GoalPredictor,FixedGoalPredictor
from shared_control.shared_control_policy import DirectTeleopPolicy,BlendPolicy,HindsightOptSharedAutonPolicy,AdjustableAutonPolicy,DisagreementSharedAutonPolicy,MultiGoalDisagreementSharedAutonPolicy
AVAILABLE_POLICIES = [DirectTeleopPolicy.assist_type,BlendPolicy.assist_type,HindsightOptSharedAutonPolicy.assist_type,AdjustableAutonPolicy.assist_type,DisagreementSharedAutonPolicy.assist_type,MultiGoalDisagreementSharedAutonPolicy.assist_type]

from shared_control import get_all_objects
from shared_control import Goal

from shared_control.arbitration import ArbUserInputMapper,ArbInputListener,ArbAction,ArbRobotState
from teleop_tools import spawn_user_input_listener,find_control_paradigm_map,load_control_paradigm_map_from_file
from teleop_tools import paradigm_map_to_input_profile

from teleop_tools import interface_mappers
from quartet_robot.logging import RosbagRecorder, RotatingLogFile
from shared_control.arbitration import ArbitrationParameters

DEFAULT_GOALS_PATH = os.path.join(get_package_share_directory("shared_control"),'config','default_objects.yaml')
DEFAULT_LOG_DIR = os.path.join(get_package_share_directory("shared_control"),'trial_data')

CONTROL_HZ = 50.

def array_to_str(arr):
    """Converts numpy array to a string to help with data recording
    
    Parameters
    ----------
    arr : numpy.ndarray

    Returns
    -------
    str

    """ 
    return np.array2string(arr, precision=6).replace('\n', '')

def get_mode_name(mode_int,mode_map):
    mode_dict = mode_map['mode'+ str(mode_int)]

    mode_string = [key for key,val in mode_dict.items()]

    mode_string = "_".join(mode_string)
    return mode_string


class SharedControlHandler(Node):
    def __init__(self,robot,user_input_listeners,user_input_mapper,mode_map,arb_parameters,goals,shared_autonomy_paradigm,loggers=None,rotating_log_file=None):
        super().__init__('shared_control_handler')
        self.robot = robot
        self.goals = goals
        self.mode_map = mode_map

        self.user_input_listeners = user_input_listeners

        self.user_input_mapper = user_input_mapper

        executor = MultiThreadedExecutor()
        executor.add_node(self.user_input_listeners['joy'])
        executor.add_node(self.user_input_listeners['arb'])
        executor.add_node(self.robot)
        self.executor = executor
        self.executor_thread = threading.Thread(target=self.executor.spin, daemon=True)
        self.executor_thread.start()

        self.rl_policy = AssistancePolicy(goals)

        self.goal_predictor = GoalPredictor(self.rl_policy)
        self.paradigm = shared_autonomy_paradigm

        if shared_autonomy_paradigm == DirectTeleopPolicy.assist_type:
            self.assist_policy = DirectTeleopPolicy()
        elif shared_autonomy_paradigm == BlendPolicy.assist_type:
            self.assist_policy = BlendPolicy()
        elif shared_autonomy_paradigm == HindsightOptSharedAutonPolicy.assist_type:
            self.assist_policy = HindsightOptSharedAutonPolicy()
        elif shared_autonomy_paradigm == AdjustableAutonPolicy.assist_type:
            self.assist_policy = AdjustableAutonPolicy()
        elif shared_autonomy_paradigm == DisagreementSharedAutonPolicy.assist_type:
            self.assist_policy = DisagreementSharedAutonPolicy()
        elif shared_autonomy_paradigm == MultiGoalDisagreementSharedAutonPolicy.assist_type:
            self.assist_policy = MultiGoalDisagreementSharedAutonPolicy()
        else:
            raise ValueError("shared_autonomy_paradigm argument must be one of the following: " + ", ".join(AVAILABLE_POLICIES))
        
        self.arb_param_pub = self.create_publisher(ThetasStamped,'/thetas',1)

        self.teleop_state_pub = self.create_publisher(TeleopState,'/teleop_state',1)

        self.iteration_pub = self.create_publisher(SharedControlIteration,'/shared_control_iteration',1)

        self.goal_status_pub = self.create_publisher(AllGoalsStatus,'/goal_status',1)
        
        self.trial_status_pub = self.create_publisher(TrialStatus,'/trial_status',1)


        self.robot_state = ArbRobotState(
                                assistance_state=arb_parameters,
                                ee_trans=self.robot.get_ee_transform(),
                                finger_dofs=np.zeros(2),
                                mode=0,
                                num_modes=self.user_input_mapper.num_modes
                           )

        status_msg = TrialStatus()
        status_msg.header.stamp = self.get_clock().now()
        status_msg.status_id = TrialStatus.DATA_RECORDING_START
        self.trial_status_pub.publish(status_msg)
        # logging variables
        self.loggers = loggers
        if loggers is not None:
            for logger in self.loggers:
                if logger is not None:
                    logger.start()

        self._log_file = rotating_log_file
        self._logger = None

        self.linear_twist_limit = self.robot.LINEAR_TWIST_HARD_LIMIT*0.2
        self.angular_twist_limit = self.robot.ANGULAR_TWIST_HARD_LIMIT*0.5
        self.at_goal = False
        self.first_non_zero_twist = True

        self.timer = self.create_timer(1./CONTROL_HZ,self.main_loop)

        self.get_logger().info("Successfully instantiated Shared Control Handler object")

        
    def check_twist_limits(self,action_obj):
        twist_copy = copy.deepcopy(action_obj.twist)
        lin_mag = np.linalg.norm(twist_copy[:3])
        ang_mag = np.linalg.norm(twist_copy[3:])
        if lin_mag > self.linear_twist_limit:
            twist_copy[:3] = self.linear_twist_limit*twist_copy[:3]/lin_mag # cap to twist limit
        if ang_mag > self.angular_twist_limit:
            twist_copy[3:] = self.angular_twist_limit*twist_copy[3:]/ang_mag
        return ArbAction(twist=twist_copy,finger_vel=action_obj.finger_vel,switch_mode_to=action_obj.switch_mode_to,assist_change=action_obj.assist_change) 

    def execute_action(self,action):
        if action.close_gripper:
            self.robot_state.gripper_close_request = True
        else:
            self.robot_state.mode = self.robot_state.mode_after_action(action)
            self.robot_state.assist_state = self.robot_state.assist_after_action(action)
            self.robot.send_twist_cmd(action.twist)

    def main_loop(self,evt=None):
        try:
            robot_state = self.robot_state
            robot_state.ee_trans = self.robot.get_ee_transform()
            if robot_state.gripper_close_request:
                stamp = self.get_clock().now()
                status_msg = TrialStatus()
                status_msg.header.stamp = stamp
                status_msg.status_id = TrialStatus.USER_ENDS_TRIAL
                self.trial_status_pub.publish(status_msg)
                self.timer.cancel()
                gripper_future = self.robot.close_gripper()
                rclpy.spin_until_future_complete(gripper_future)
                return
            joint_states = self.robot.get_joint_states()
            try:
                user_input_all = self.user_input_listeners['joy'].get_most_recent_cmd()
                arb_input_all = self.user_input_listeners['arb'].get_most_recent_cmd()

                direct_teleop_action = self.user_input_mapper.input_to_action(user_input_all,robot_state,arb_input_all) 
                direct_teleop_action = self.check_twist_limits(direct_teleop_action)
            except RuntimeError as ex:
                logger = self.get_logger()
                logger.warn('Failed to get input info: {}'.format(ex),throttle_duration_sec=5)
                user_input_all = None
                direct_teleop_action = ArbAction()

            if np.linalg.norm(direct_teleop_action.twist) > 10.^(-6) and self.first_non_zero_twist:
                self.first_non_zero_twist = False
                status_msg = TrialStatus()
                stamp = self.get_clock().now()
                status_msg.header.stamp = stamp
                status_msg.status_id = TrialStatus.FIRST_NONZERO_USER_TWIST
                self.trial_status_pub.publish(status_msg)

            self.rl_policy.update(robot_state,direct_teleop_action)
            self.goal_predictor.update()
            goal_distro = self.goal_predictor.get_distribution()
            action, arb_log = self.assistance_policy.get_action(robot_state,direct_teleop_action,self.goals,goal_distro,self.rl_policy.get_robot_actions())

            self.execute_action(action)

            arb_params = robot_state.assist_state.as_dict()
            thetas = Thetas()
            thetas.alpha_min = float(arb_params['alpha_min'])/100.
            thetas.alpha_max = float(arb_params['alpha_max'])/100.
            thetas.conf_max = float(arb_params['conf_max'])/100.
            thetas.conf_min = float(arb_params['conf_min'])/100.
            thetas.control_param = arb_params['control_param']

            if 'alpha' in arb_log.keys():
                thetas.linear_alpha = arb_log['alpha']
                thetas.angular_alpha = arb_log['alpha']
            else:
                thetas.linear_alpha = arb_log['lin_alpha']
                thetas.angular_alpha = arb_log['ang_alpha']
            thetas_stamped = ThetasStamped()
            thetas_stamped.thetas = thetas
            stamp = self.get_clock().now()
            thetas_stamped.header.stamp = stamp
            self.arb_param_pub.publish(thetas_stamped)


            sh_control_msg = SharedControlIteration()
            sh_control_msg.header.stamp = stamp
            sh_control_msg.thetas = thetas

            user_twist_msg = utils.array_to_twist_msg(direct_teleop_action.twist)

            sh_control_msg.user_twist = user_twist_msg

            
            if 'auton_twist' in arb_log.keys():
                auton_twist = arb_log['auton_twist']
            else:
                auton_twist = np.zeros((1,6)).flatten()

            auton_twist_msg = utils.array_to_twist_msg(auton_twist)

            sh_control_msg.auton_twist = auton_twist_msg

            exec_twist_msg = utils.array_to_twist_msg(action.twist)

            sh_control_msg.executed_twist = exec_twist_msg

            mode_int = self.robot_state.mode

            mode_string = get_mode_name(mode_int,self.mode_map)

            sh_control_msg.mode_name = String(mode_string)

            goal_distro_msg = GoalDistribution()
            goal_distro_msg.name = [goal.name for goal in self.goals]
            goal_distro_msg.probability = goal_distro.tolist()

            sh_control_msg.goal_distribution = goal_distro_msg

            sh_control_msg.joint_state = joint_states
            sh_control_msg.ee_pose = utils.transform_to_pose_msg(robot_state.ee_trans)

            self.iteration_pub.publish(sh_control_msg)

            teleop_state_msg = TeleopState()
            teleop_state_msg.header.stamp = stamp
            teleop_state_msg.twist = exec_twist_msg
            curr_mode = Mode()
            curr_mode.mode_id = mode_int
            curr_mode.mode_name = mode_string
            curr_mode.is_active = True
            teleop_state_msg.mode = curr_mode

            mode_switch = ModeSwitch()

            if robot_state.mode != mode_int:
                prev_mode = Mode()
                prev_mode.mode_id = robot_state.mode


                prev_mode_string = get_mode_name(prev_mode.mode_id,self.mode_map)

                prev_mode.mode_name = String(prev_mode_string)
                prev_mode.is_active = False
                
                mode_switch.previous_mode = prev_mode
                mode_switch.next_mode = curr_mode
            else:
                mode_switch.previous_mode = curr_mode
                mode_switch.next_mode = curr_mode

            teleop_state_msg.mode_switch = mode_switch

            teleop_state_msg.ee_pose = utils.transform_to_pose_msg(robot_state.ee_trans)
            teleop_state_msg.joint_state = joint_states


            self.teleop_state_pub.publish(teleop_state_msg)

            all_goals_status = []
            for goal_idx,goal in enumerate(self.goals):
                goal_status = GoalStatus()
                goal_status.object_id = goal.name
                goal_status.object_pose = utils.transform_to_pose_msg(goal.pose)
                goal_status.target_poses = [utils.transform_to_pose_msg(t_pose) for t_pose in goal.target_poses]
                closest_proximity = EEProximity()

                min_idx = None
                minimum = 500000000.
                for idx, transform in enumerate(goal.target_poses):
                    pos_diff =  transform[0:3,3] - robot_state.ee_trans[0:3,3]
                    trans_dist = np.linalg.norm(pos_diff)
                    if trans_dist < minimum:
                        minimum = trans_dist
                        min_idx = idx

                closest_proximity.position = minimum

                quat_dist = QuaternionDistance(transmethods.quaternion_from_matrix(robot_state.ee_trans), goal.target_quaternions[min_idx])

                closest_proximity.orientation = quat_dist

                goal_status.closest_proximity = closest_proximity

                goal_status.probability = goal_distro[goal_idx]

                goal_status.at_goal = goal.at_goal(robot_state.ee_trans)

                all_goals_status.append(goal_status)

            all_goals_status_msg = AllGoalsStatus()
            all_goals_status_msg.header.stamp = stamp
            all_goals_status_msg.status = all_goals_status

            self.goal_status_pub.publish(all_goals_status_msg)


            if self._log_file is not None:
                data = OrderedDict()
                data['timestamp'] = stamp.nanoseconds*10.^(-9)
                data['joint_states'] = self.robot.get_joint_states()
                data['ee_transform'] = robot_state.ee_trans.tolist()
                if user_input_all is not None:
                    data.update({ 'input_{}'.format(k):v for k,v in user_input_all.as_dict().items() })
                if arb_input_all is not None:
                    data.update({ 'arb_input_{}'.format(k):v for k,v in arb_input_all.as_dict().items() })
                data.update({ 'direct_teleop_{}'.format(k):v for k,v in direct_teleop_action.as_dict().items() })
                thetas_dict = {
                    'alpha_min': thetas.alpha_min,
                    'alpha_max': thetas.alpha_max,
                    'conf_max': thetas.conf_max,
                    'conf_min': thetas.conf_min,
                    'control_param': thetas.control_param,
                    'lin_alpha': thetas.lin_alpha,
                    'ang_alpha': thetas.ang_alpha
                }
                data.update({ 'arb_{}'.format(k):v for k,v in thetas_dict.items() })
                data.update({ 'p_goal_{}'.format(i): array_to_str(v) for i, v in enumerate(goal_distro)})
                data.update({ 'executed_action_{}'.format(k):v for k,v in action.as_dict().items() })

                if self._logger is None:
                    self._logger = csv.DictWriter(self._log_file.get(), data.keys())
                    self._logger.writeheader()
                elif any(k not in self._logger.fieldnames for k in data.keys()):
                    # the field names have changed (most likely bc we now have user input is not None)
                    self._log_file.rotate()
                    self._logger = csv.DictWriter(self._log_file.get(), data.keys())
                    self._logger.writeheader()
                
                self._logger.writerow(data)

            if any([goal.at_goal(robot_state.ee_trans) for goal in self.goals]):
                status_msg = TrialStatus()
                status_msg.header.stamp = stamp
                status_msg.status_id = TrialStatus.GOAL_REACHED
                self.trial_status_pub.publish(status_msg)
                if not self.at_goal:
                    self.at_goal = True

        except Exception as e:
            if e == KeyboardInterrupt:
                status_msg = TrialStatus()
                status_msg.header.stamp = self.get_clock().now()
                status_msg.status_id = TrialStatus.CODER_ENDS_TRIAL
                self.trial_status_pub.publish(status_msg)

                self.robot.controller.send_zeroth_command()
                self.timer.cancel()
                return
            else:
                traceback.print_exc(e)
                self.robot.controller.send_zeroth_command()
                self.timer.cancel()
                return

    def destroy_node(self):


        self.robot.controller.send_zeroth_command()
        if self.loggers is not None:
            for logger in self.loggers:
                logger.stop()

        status_msg = TrialStatus()
        status_msg.header.stamp = self.get_clock().now()
        status_msg.status_id = TrialStatus.DATA_RECORDING_STOP
        self.trial_status_pub.publish(status_msg)

        self.robot.planning_environment.remove_all_collision_objects()

        self.executor.shutdown()
        self.executor_thread.join()

        self.user_input_listeners['joy'].destroy_node()
        self.user_input_listeners['arb'].destroy_node()

        self.robot.destroy_node()
        
        super().destroy_node()


def load_arb_input_handlers(input_interface,joy_dofs,interface_control_map_config_file=None):
    """Loads the objects that handle user input from input interfaces for robot movement (e.g. joystick) and for arbitration param changes (e.g. dial)

    Parameters
    ----------
    input_interface : str
        Name of input_interface that person uses to control robot end effector (e.g. joystick)
    joy_dofs : int
        How many axes of movement you can control at once with the input interface (e.g. joystick)
    interface_control_map_config_file : str or None, default=None
        Path to contol map yaml file for input interface that control robot end effector movement (e.g. joystick)
        See one of the DEFAULT_CONTROL_PARADIGM_MAPS from https://github.com/HARPLab/quartet_teleop/blob/main/src/user_input_tools/input_interfaces/generic_joystick_mapper.py
        to see an example of what the control map dictionary should look like

    Returns
    -------
    user_input_listeners : dictionary of input listener objects
        Dictionary of input listener objects -- one for the input interface controlling end effector movement (e.g. joystick) and one for input
        interface controlling arbitration parameter

    """
    joy_listener,interface_map = spawn_user_input_listener(input_interface)
    user_input_listeners = {
        'joy': joy_listener,
        'arb': ArbInputListener()
    }

    if interface_control_map_config_file is None:
        control_input_map = find_control_paradigm_map(input_interface,joy_dofs)
    else:
        control_input_map = load_control_paradigm_map_from_file(input_interface,interface_control_map_config_file)

    #input_profile = paradigm_map_to_input_profile(control_input_map,interface_map['axes'])

    input_mapper = ArbUserInputMapper(control_input_map,interface_map)

    return user_input_listeners,input_mapper, control_input_map

def load_goals(goal_objects,goal_poses,goal_offsets):
    goals = []
    for obj,pose,offset in zip(goal_objects,goal_poses,goal_offsets):
        goal_transform = utils.pose_msg_to_transform(pose)
        goal_target = copy.deepcopy(goal_transform)
        target_position = goal_transform[:3,3].flatten() + np.array(offset)
        goal_target[:3,3] = target_position
        goal = Goal(obj.id,goal_transform,[goal_target])
        goals.append(goal)
    return goals


def main():
    parser = argparse.ArgumentParser(description="shared_control_handler")
    parser.add_argument('--paradigm',help="The paradigm of shared autonomy to use. See shared_control.shared_control_policy.py file to see what each paradigm does.",type=str,choices=AVAILABLE_POLICIES,default=AdjustableAutonPolicy.assist_type)
    parser.add_argument('--log-dir',help="The directory in which to save data. This is defaulted to None, in which case, it doesn't record data",type=str,default=None)
    parser.add_argument('--object-file',help="Path to the yaml file containing your goal/object information",type=str,default=DEFAULT_GOALS_PATH)
    parser.add_argument('--alpha-max',help="One of the arbitration parameters. Sets the max alpha allowed.",type=float,default=0.8)
    parser.add_argument('--alpha-min',help="One of the arbitration parameters. Sets the min alpha allowed.",type=float,default=0.2)
    parser.add_argument('--conf-max',help="One of the arbitration parameters. Sets the maximum confidence.",type=float,default=0.7)
    parser.add_argument('--conf-min',help="One of the arbitration parameters. Sets the minimum confidence.", type=float,default=0.4)
    parser.add_argument('--input-interface',help="The input device used by the participant",type=str,choices=list(interface_mappers.keys()))
    parser.add_argument('--num-input-dofs',help="How many axes of movement you can control at once with the input interface (e.g. joystick)",type=int,default=3)
    parser.add_argument('--config-file',help='path to config file (must be yaml). when set, will load arguments from the specified file',type=str,default='')

    args = parser.parse_args()

    if len(args.config_file) != 0:
        with open(args.config_file,'r') as file:
            config_dict = yaml.safe_load(file)

        for arg_name,value in config_dict.items():
            if arg_name == 'paradigm':
                args.paradigm = value
            elif arg_name == 'log_dir':
                args.log_dir = value
            elif arg_name == 'object_file':
                args.object_file = value
            elif arg_name == 'alpha_max':
                args.alpha_max = value
            elif arg_name == 'alpha_min':
                args.alpha_min = value
            elif arg_name == 'conf_max':
                args.conf_max = value
            elif arg_name == 'conf_min':
                args.conf_min = value
            elif arg_name == 'input_interface':
                args.input_interface = value
            elif arg_name == 'num_input_dofs':
                args.num_input_dofs = value
    
    if args.log_dir == "default":
        args.log_dir = DEFAULT_LOG_DIR
    if args.object_file == "default":
        args.object_file = DEFAULT_OBJECT_FILE

    rclpy.init(args=args)

    input_listeners, input_mapper, mode_map = load_arb_input_handlers(args.input_interface,args.num_input_dofs)

    goal_objects, goal_offsets, goal_poses, env_objects = get_all_objects(args.object_file)

    goals = load_goals(goal_objects,goal_poses,goal_offsets)

    arb_params = ArbitrationParameters(args.conf_min,args.conf_max,args.alpha_min,args.alpha_max)

    robot = QuartetRobot()

    for obj in goal_objects:
        robot.planning_environment.add_collision_object(obj)
    for obj in env_objects:
        robot.planning_environment.add_collision_object(obj)

    joint_config = robot.planning_environment.get_named_joint_configuration('Home')
    joint_states = JointState()
    joint_states.name = list(joint_config.keys())
    joint_states.position = list(joint_config.values())

    traj = robot.plan_to_joint_states(joint_states)
    is_valid = robot.planning_environment.is_trajectory_valid(traj)
    if not is_valid:
        logger = robot.get_logger()
        logger.error("Cannot plan a valid trajectory to the home state. Try resetting the current state of the robot in the physical world")
    else:
        logger = robot.get_logger()
        logger.info("Executing trajectory to home joint configuration")
        result_future = robot.execute_trajectory(traj)
        rclpy.spin_until_future_complete(result_future)

    future_result = robot.open_gripper()
    rclpy.spin_until_future_complete(future_result)


    if not args.log_dir is None:
        bag_record = RosbagRecorder(args.log_dir,['/joint_states','/joy','/arbitration_joy','/thetas','/shared_control_iteration','/teleop_state','/goal_status','/trial_status'],logger)
        loop_log_file = RotatingLogFile(os.path.join(args.log_dir, 'assistance_data.csv'))
    else:
        bag_record = None
        loop_log_file = None

    loggers = [bag_record]

    sh_hdlr = SharedControlHandler(robot,user_input_listeners,input_mapper,mode_map,arb_params,goals,args.paradigm,loggers,rotating_log_file)

    rclpy.spin(sh_hdlr)

    sh_hdlr.destroy_node()

    rclpy.shutdown()


if __name__ == '__main__':
    main()
