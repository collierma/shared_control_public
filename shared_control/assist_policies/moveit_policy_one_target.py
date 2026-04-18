import numpy as np
import tf_transformations as transmethods
import copy
from moveit.core.robot_state import RobotState
from quartet_robot.utils import transform_to_pose_msg
from rclpy.node import Node
from quartet_robot import QUARTET_JOINT_NAMES
from shared_control.assist_policies.utils import QuaternionDistance
from rclpy.executors import MultiThreadedExecutor
import threading

class MoveItPolicyOneTarget(Node):
    ACTION_APPLY_TIME = 0.1
    def __init__(self,pose,robot,node_name):
        super().__init__(node_name)
        self.goal_pose = pose
        self.robot = robot
        self.goal_quat = transmethods.quaternion_from_matrix(pose)
        self.goal_pos = pose[0:3,3]
        self.current_trajectory = None
        self.current_stamp = None

        executor = MultiThreadedExecutor()
        executor.add_node(self.robot)
        self.executor = executor
        self.executor_thread = threading.Thread(target=self.executor.spin, daemon=True)
        self.executor_thread.start()
        
        self.goal_state = robot.planning_environment.get_current_robot_state()
        self.goal_state.set_from_ik("manipulator",transform_to_pose_msg(pose),"end_effector_link")
        self.goal_state.update()
        is_goal_valid = self.robot.planning_environment.is_joint_states_valid(self.goal_state)
        if not is_goal_valid:
            raise ValueError("Pose goal passed in through pose_goal argument does not lead to a valid set of joint states. Perhaps this goal state is not possible.")
        is_goal_colliding = self.robot.planning_environment.is_joint_states_colliding(self.goal_state)
        if is_goal_colliding:
            raise ValueError("Pose goal passed in through pose_goal argument leads to a state of collision")
        self.plan_in_progress = False
        self.plan(robot_state,user_action)
        self.timer = create_timer(2.,self.planning_loop)

    def plan(self):
        try:
            self.plan_in_progress = True
            traj = self.robot.plan_to_joint_states(self.goal_state,start_state=self.robot.planning_environment.get_current_robot_state(),chech_path_validity=True,check_goal_validity=False)
        except ValueError as ex:
            traj = None
        else:
            self.current_stamp = self.get_clock().now().nanoseconds*10.**(-9)
        self.plan_in_progress = False 
        self.current_trajectory = traj

    def extract_traj_data(self,traj):
        traj_msg = traj.get_robot_trajectory_msg()
        joint_traj = traj_msg.joint_trajectory
        joint_names = joint_traj.joint_names
        traj_points = joint_traj.points

        joint_angles = np.array([np.array(point.positions) for point in traj_points])

        state = self.robot.planning_environment.get_current_robot_state()
        curr_ee_trans = state.get_global_link_transform("end_effector_link")
        curr_ee_pos = curr_ee_trans[:3,3]
        curr_ee_quat = transmethods.quaternion_from_matrix(curr_ee_trans)
        
        my_joint_names = QUARTET_JOINT_NAMES
        joint_name_idxs = [joint_names.index(joint_name) in my_joint_names]
        ee_positions = []
        ee_quats = []
        for angles in joint_angles:
            angles = [angles[idx] for idx in joint_name_idxs]
            state.set_joint_group_positions('manipulator',angles)
            state.update()
            ee_trans = state.get_global_link_transform("end_effector_link")
            ee_pose = transform_to_pose_msg(ee_trans)
            ee_positions.append(np.array([ee_pose.position.x,ee_pose.position.y,ee_pose.position.z]))
            ee_quats.append(transmethods.quaternion_from_matrix(ee_trans))

        ee_positions = np.array(ee_positions) # n by 3
        dist_trans = np.linalg.norm(curr_ee_pos.flatten() - ee_positions,axis=0)
        dist_quats = np.array([QuaternionDistance(ee_quat,curr_ee_quat) for ee_quat in ee_quats])
        cur_dist_trans = dist_trans
        ind = np.nanargmin(cur_dist_trans)
        dist1 = cur_dist_trans[ind]
        max_dist = dist1
        cur_dist_trans[ind] = np.nan
        ind2 = np.nanargmin(cur_dist_trans)
        dist2 = cur_dist_trans[ind2]
        cur_dist_trans[ind2] = np.nan
        while True:
            if np.abs(dist1 - dist2) < 10.**(-6):
                quat_dist1 = dist_quats[ind]
                quat_dist2 = dist_quats[ind2]
    
                if np.abs(quat_dist1 - quat_dist2) < 10.**(-6):
                    if np.nanargmin(dist_quats) == ind:
                        current_traj_idx = ind
                        break
                    elif np.nanargmin(dist_quats) == ind2:
                        current_traj_idx = ind2
                        break
                    else:
                        ind = np.nanargmin(cur_dist_trans)
                        dist1 = cur_dist_trans[ind]
                        cur_dist_trans[ind] = np.nan
                        if np.abs(dist1 - dist2) < 10.**(-6):
                            continue
                        else:
                            current_traj_idx = ind2
                            break
                else:
                    if quat_dist1 <= quat_dist2:
                        current_traj_idx = ind
                        break
                    else:
                        current_traj_idx = ind2
                        break
            else:
                current_traj_index = ind
                break

        current_desired_joint_angles = traj_points[current_traj_idx].positions
        current_desired_joint_vels = traj_points[current_traj_idx].velocities
        current_desired_joint_acc = traj_points[current_traj_idx].accelerations
        current_desired_joint_eff = traj_points[current_traj_idx].efforts
        angles = [current_desired_joint_angles[idx] for idx in joint_name_idxs]
        velocities = [current_desired_joint_vels[idx] for idx in joint_name_idxs]
        accelerations = [current_desired_joint_acc[idx] for idx in joint_name_idxs]
        efforts = [current_desired_joint_eff[idx] for idx in joint_name_idxs]

        '''
        state.set_joint_group_positions('manipulator',angles)
        state.set_joint_group_velocities('manipulator',velocities)
        state.set_joint_group_accelerations('manipulator',accelerations)
        state.update()
        jacobian = state.get_jacobian("manipulator",np.zeros(3))
        '''
        jacobian = self.robot.get_jacobian() # if 6 X 7
        velocities = np.array(velocities)
        velocities = velocities.reshape((len(joint_name_idxs),1))
        twist = np.matmul(jacobian,velocities)
        return twist.flatten()
        
        

    def update(self, robot_state, user_action):
        self.robot_state = copy.deepcopy(robot_state)
        self.user_action = copy.deepcopy(user_action)
        self.robot_state_after_action = self.state_after_user_action(robot_state, user_action)

        self.robot_no_state = copy.deepcopy(robot_state)
        self.user_inaction = copy.deepcopy(user_action)
        self.user_inaction.twist = np.zeros(self.user_inaction.twist.shape[0])
        self.robot_state_after_inaction = self.state_after_user_action(self.robot_no_state, self.user_inaction)
        

    def planning_loop(self):
        if not self.plan_in_progress:
            self.plan()

    def get_action(self):
        if self.current_trajectory is None:
            logger = self.get_logger()
            logger.info("No trajectory found for this get_action call")
            twist = np.zeros(6)
        else:
            twist = self.extract_traj_data(self.current_trajectory)
        return twist

    def state_after_user_action(self, robot_state, user_action):
        return robot_state.state_after_action(user_action, self.ACTION_APPLY_TIME)
        
        
