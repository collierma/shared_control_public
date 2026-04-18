
import numpy as np
#import IPython

from shared_control.assist_policies.collision_aware_one_goal_policy import CollisionAwareOneGoalPolicy


class CollisionAwareAssistancePolicy:
  def __init__(self, goals,collision_objects,collision_obj_cost_weights):
    self.goals = goals
    self.goal_assist_policies = []
    for goal in goals:
      coll_objs = []
      col_cost_weights = {}
      for obj in collision_objects:
        if obj.id == goal.name:
          continue
        else:
          col_cost_weights[obj.id] = collision_obj_cost_weights[obj.id]
          coll_objs.append(obj)
      self.goal_assist_policies.append(CollisionAwareOneGoalPolicy(goal,coll_objs,col_cost_weights))

  def update(self, robot_state, user_action):
    self.robot_state = robot_state
    #user action corresponds to the effect of direct teleoperation on the robot
    #self.user_action = self.user_input_mapper.input_to_action(user_input, robot_state)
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

  def get_constants(self):
    constants = {}
    for idx,policy in enumerate(self.goal_assist_policies):
      constants[self.goals[idx].name] = policy.get_constants()
    return constants
