import numpy as np
import copy
#import IPython

from shared_control.assist_policies.dmp_one_target_policy import DMPOneTargetPolicy

import tf_transformations as transmethods
from shared_control.assist_policies.utils import *


ACTION_DIMENSION = 6

class DMPTargetPolicy(DMPOneTargetPolicy):
  def __init__(self, pose,collision_objects,ellipsoid_data,control_hz,action_apply_time):
    super(DMPTargetPolicy, self).__init__(pose,collision_objects,ellipsoid_data,control_hz,action_apply_time)
    self.trans_delta_switch = 0.05
    self.rot_delta_switch = np.pi/16.
    self.trans_beta = 2.
    self.rot_beta = 0.5
    

  def update(self, robot_state, user_action,current_twist,translational_values):
    super(DMPTargetPolicy, self).update(robot_state, user_action,current_twist,translational_values)
    #self.dist_translation = np.linalg.norm(robot_state.ee_trans[0:3,3] - self.goal_pos)
    #self.dist_translation_aftertrans = np.linalg.norm(self.robot_state_after_action.ee_trans[0:3,3] - self.goal_pos)
    #self.dist_translation_afternotrans = np.linalg.norm(self.robot_state_after_inaction.ee_trans[0:3,3] - self.goal_pos)

    self.quat_curr = transmethods.quaternion_from_matrix(robot_state.ee_trans)
    self.quat_after_trans = transmethods.quaternion_from_matrix(self.robot_state_after_action.ee_trans)
    self.quat_after_notrans = transmethods.quaternion_from_matrix(self.robot_state_after_inaction.ee_trans)

    self.dist_rotation = QuaternionDistance(self.quat_curr, self.goal_quat)
    self.dist_rotation_aftertrans = QuaternionDistance(self.quat_after_trans, self.goal_quat)
    self.dist_rotation_afternotrans = QuaternionDistance(self.quat_after_notrans, self.goal_quat)

  def get_action(self):
    # print 'action: ', -self.get_q_derivative()
    twist = -self.get_q_derivative()

    twist_copy = copy.deepcopy(twist)
    twist[0] = twist_copy[1]
    twist[1] = twist_copy[2]
    twist[2] = twist_copy[0]
    twist[4] = twist_copy[5]
    twist[3] = twist_copy[4]
    twist[5] = twist_copy[3]
    #twist[5] = twist_copy[3]
    #twist[4] = twist_copy[5]
    #twist[5] = twist_copy[3]
    return twist

  def get_cost(self):
    return self.get_cost_translations() + self.get_cost_rotations()

  def get_cost_translations(self,x_position=None):
    if x_position is None:
      x_position = self.robot_state.ee_trans[:3,3]
    x_minus_g = x_position - self.goal_pos
    trans_dist = np.linalg.norm(x_minus_g)
    if trans_dist > self.trans_delta_switch:
      cost = self.trans_beta*self.action_apply_time
    else:
      cost = self.trans_beta*self.action_apply_time*trans_dist/self.trans_delta_switch
    return cost

  def get_cost_rotations(self,x_quaternion=None):
    if x_quaternion is None:
      x_quaternion = self.quat_curr
    x_minus_g_quat = transmethods.quaternion_multiply(self.goal_quat, transmethods.quaternion_inverse(x_quaternion))
    quat_dist = QuaternionDistance(x_quaternion,self.goal_quat)
    if quat_dist > self.rot_delta_switch:
      cost = self.rot_beta*self.action_apply_time
    else:
      cost = self.rot_beta*self.action_apply_time*quat_dist/self.rot_delta_switch
    return cost

  def get_value_translations(self,translational_value=None):
    if translational_value is None:
       translational_value = self.trans_value
    return np.sum(translational_value)

  def get_value_rotations(self,rollout=None):
    if rollout is None:
      rollout = self.new_rollout
    traj = rollout[0]
    value = np.sum(np.array([self.get_cost_rotations(q) for q in traj]))
    return value
  
  def get_value(self):
    return self.get_value_translations() + self.get_value_rotations()

  def get_qvalue(self):
    return self.get_qvalue_translation() + self.get_qvalue_rotation()

  def get_qnovalue(self):
    return self.get_qnovalue_translation() + self.get_qnovalue_rotation()

  def get_q_derivative(self):
    if not self.is_ready():
      q_rot = np.zeros(3)
      q_trans = np.zeros(3)
    else:
      q_rot = self.get_qderivative_rotation()
      q_trans = self.get_qderivative_translation()
    
    return np.append(q_trans, q_rot)
  
  def get_qvalue_translation(self):
    return self.get_cost_translations() + self.get_value_translations(self.trans_value_after_action)

  def get_qnovalue_translation(self):
    return self.get_cost_translations() + self.get_value_translations(self.trans_value_after_inaction)

  def get_qderivative_translation(self):
    dx = self.dx
    qderiv = -1.*np.array(dx)
    return qderiv

  def get_qderivative_rotation(self):
    rollout = self.new_rollout_after_action
    dq = rollout[1]
    qderiv = -1.*np.array(dq[0])
    return qderiv
  
  def get_qvalue_rotation(self):
    return self.get_cost_rotations() + self.get_value_rotations(self.new_rollout_after_action)

  def get_qnovalue_rotation(self):
    return self.get_cost_rotations() + self.get_value_rotations(self.new_rollout_after_inaction)

def UserInputToRobotAction(user_input):
  return np.append(user_input, np.zeros(3))

def transition_quaternion(quat, angular_vel, action_apply_time):
  norm_vel = np.linalg.norm(angular_vel)
  return transmethods.quaternion_multiply( transmethods.quaternion_about_axis(action_apply_time*norm_vel, angular_vel/norm_vel) , quat)

