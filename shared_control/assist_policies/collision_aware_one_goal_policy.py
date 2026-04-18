#WE DON'T EXPECT TO USE THIS CLASS, BUT RATHER ONE THAT INHERITS FROM IT
#Generic assistance policy for one target
import numpy as np
#import IPython

from shared_control.assist_policies.collision_aware_target_policy import CollisionAwareTargetPolicy


class CollisionAwareOneGoalPolicy(object):
  def __init__(self, goal,collision_objects,collision_cost_weights):
    self.goal = goal

    self.target_assist_policies = []
    for pose in self.goal.target_poses:
      self.target_assist_policies.append(CollisionAwareTargetPolicy(pose,collision_objects,collision_cost_weights))
    self.min_val_ind = 0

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

  def get_constants(self):
    constants = []
    for idx,policy in enumerate(self.target_assist_policies):
      constants.append(policy.get_constants())
    return constants
  
  def get_min_value_pose(self):
    return self.goal.target_poses[self.min_val_ind]
