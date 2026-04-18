import numpy as np
import threading
from rclpy.node import Node
from shared_control.assist_policies.moveit_policy_one_target import MoveItPolicyOneTarget
from shared_control.assist_policies.moveit_policy import MoveItPolicy
from rclpy.executors import MultiThreadedExecutor

class MoveItPolicyOneGoal(Node):
    def __init__(self,goal,robot):
        super().__init__(goal.name)
        self.goal = goal
        self.target_assist_policies = []
        self.min_val_ind = 0
        executor = MultiThreadedExecutor()
        for idx,pose in enumerate(self.goal.target_poses):
            node_name = goal.name + "_target" + str(idx) + '_policy'
            self.target_assist_policies.append(MoveItPolicy(pose,robot,node_name))
            executor.add_node(self.target_assist_policies[idx])
        self.executor = executor
        self.executor_thread = threading.Thread(target=self.executor.spin, daemon=True)
        self.executor_thread.start()
            
        

    def update(self, robot_state, user_action):
        self.last_robot_state = robot_state
        self.last_user_action = user_action

        for target_policy in self.target_assist_policies:
            target_policy.update(robot_state, user_action)

        values = [targ_policy.get_value() for targ_policy in self.target_assist_policies]
        self.min_val_ind = np.argmin(values)

    def get_value(self):
        return self.target_assist_policies[self.min_val_ind].get_value()

    def get_qvalue(self):
        return self.target_assist_policies[self.min_val_ind].get_qvalue()

    def get_qnovalue(self):
        return self.target_assist_policies[self.min_val_ind].get_qnovalue()

    def get_action(self):
        values = [targ_policy.get_value() for targ_policy in self.target_assist_policies]
        min_val_ind = np.argmin(values)
        # print 'Action: ', self.target_assist_policies[min_val_ind].get_action()
        return self.target_assist_policies[min_val_ind].get_action()

    def get_min_value_pose(self):
        return self.goal.target_poses[self.min_val_ind]
        
