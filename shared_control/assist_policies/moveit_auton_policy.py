import numpy as np
from shared_control.assist_policies.moveit_policy_one_goal import MoveItPolicyOneGoal
from rclpy.node import Node
import threading
from rclpy.executors import MultiThreadedExecutor

class MoveItAutonPolicy(Node):
    def __init__(self,goals,robot):
        super().__init__('moveit_auton_policy')
        self.goals = goals
        self.goal_assist_policies = []
        executor = MultiThreadedExecutor()
        for idx,goal in enumerate(goals):
            self.goal_assist_policies.append(MoveItPolicyOneGoal(goal,robot))
            executor.add_node(self.goal_assist_policies[idx])
        self.executor = executor
        self.executor_thread = threading.Thread(target=self.executor.spin, daemon=True)
        self.executor_thread.start()

    def update(self, robot_state, user_action):
        self.robot_state = robot_state
        self.user_action = user_action
        for goal_policy in self.goal_assist_policies:
            goal_policy.update(robot_state, self.user_action)

    def get_values(self):
        values = np.ndarray(len(self.goal_assist_policies))
        qvalues = np.ndarray(len(self.goal_assist_policies))
        for ind,goal_policy in enumerate(self.goal_assist_policies):
            values[ind] = goal_policy.get_value()
            qvalues[ind] = goal_policy.get_qvalue()
        return values,qvalues

    def get_novalues(self):
        qnovalues = np.ndarray(len(self.goal_assist_policies))
        qvalues = np.ndarray(len(self.goal_assist_policies))
        for ind,goal_policy in enumerate(self.goal_assist_policies):
            qnovalues[ind] = goal_policy.get_qnovalue()
            qvalues[ind] = goal_policy.get_qvalue()
        return qnovalues,qvalues

    def get_robot_actions(self):
        return [ g.get_action() for g in self.goal_assist_policies ]
