import numpy as np
import copy
#import IPython

from shared_control.assist_policies.collision_aware_one_target_policy import CollisionAwareOneTargetPolicy

import tf_transformations as transmethods
from shared_control.assist_policies.utils import *


ACTION_DIMENSION = 6

class CollisionAwareTargetPolicy(CollisionAwareOneTargetPolicy):
  def __init__(self, pose,collision_objects,collision_cost_weights):
    super(CollisionAwareTargetPolicy, self).__init__(pose,collision_objects,collision_cost_weights)
    '''
    self.set_constants(self.TRANSLATION_LINEAR_MULTIPLIER, # alpha
                       self.TRANSLATION_DELTA_SWITCH, # delta
                       self.TRANSLATION_CONSTANT_ADD, # C
                       self.ROTATION_LINEAR_MULTIPLIER, 
                       self.ROTATION_DELTA_SWITCH, 
                       self.ROTATION_CONSTANT_ADD, 
                       self.ROTATION_MULTIPLIER)
    '''

  def update(self, robot_state, user_action):
    super(CollisionAwareTargetPolicy, self).update(robot_state, user_action)
    self.dist_translation = np.linalg.norm(robot_state.ee_trans[0:3,3] - self.goal_pos)
    self.dist_translation_aftertrans = np.linalg.norm(self.robot_state_after_action.ee_trans[0:3,3] - self.goal_pos)
    self.dist_translation_afternotrans = np.linalg.norm(self.robot_state_after_inaction.ee_trans[0:3,3] - self.goal_pos)

    self.quat_curr = transmethods.quaternion_from_matrix(robot_state.ee_trans)
    self.quat_after_trans = transmethods.quaternion_from_matrix(self.robot_state_after_action.ee_trans)
    self.quat_after_notrans = transmethods.quaternion_from_matrix(self.robot_state_after_inaction.ee_trans)

    self.dist_rotation = QuaternionDistance(self.quat_curr, self.goal_quat)
    self.dist_rotation_aftertrans = QuaternionDistance(self.quat_after_trans, self.goal_quat)
    self.dist_rotation_afternotrans = QuaternionDistance(self.quat_after_notrans, self.goal_quat)
    
    self.collision_quat_dot = self.compute_quat_dots(robot_state,user_action)
    self.collision_quat_dot_after_action = self.compute_quat_dots(self.robot_state_after_action,user_action)
    self.collision_quat_dot_no_action = self.compute_quat_dots(self.robot_state_after_inaction,self.user_inaction)
    
    #print(self.dist_rotation)
    #something about mode switch distance???

  def get_constants(self):
    return_dict = {
      'translation_linear_multiplier': self.TRANSLATION_LINEAR_MULTIPLIER,
      'translation_delta_switch': self.TRANSLATION_DELTA_SWITCH,
      'translation_constant_add': self.TRANSLATION_CONSTANT_ADD,
      'rotation_linear_multiplier': self.ROTATION_LINEAR_MULTIPLIER,
      'rotation_delta_switch': self.ROTATION_DELTA_SWITCH,
      'rotation_constant_add': self.ROTATION_CONSTANT_ADD,
      'rotation_multiplier': self.ROTATION_MULTIPLIER
    }
    return return_dict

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

  def compute_quat_dots(self,robot_state,user_action):
    ee_trans = robot_state.ee_trans
    ee_quat = transmethods.quaternion_from_matrix(ee_trans)
    ee_to_goal_quat = transmethods.quaternion_multiply(self.goal_quat, transmethods.quaternion_inverse(ee_quat))
    quat_dots = {}
    for obj_id,quats in self.object_quats.items():
      quat_dots[obj_id] = []
      for idx,collision_quat in enumerate(quats):
        ee_to_collision_quat = transmethods.quaternion_multiply(collision_quat, transmethods.quaternion_inverse(ee_quat))
        quat_dots[obj_id].append(np.dot(ee_to_goal_quat,ee_to_collision_quat))
    return quat_dots

  def get_cost(self):
    return self.get_cost_translations() + self.get_cost_rotations()

  def get_cost_translations(self,object_distances=None):
    if object_distances is None:
      object_distances = self.object_distances
    cost = 0.
    for obj_id, obj_dists in object_distances.items():
      for idx,obj_dist in enumerate(obj_dists):
        if obj_dist >= self.collision_cost_weights[obj_id]['gamma_c_t'][idx]:
          cost += self.collision_cost_weights[obj_id]['lambda_c_t'][idx]*self.ACTION_APPLY_TIME/self.N_c
        else:
          cost += self.collision_cost_weights[obj_id]['beta_c_t'][idx]*self.ACTION_APPLY_TIME/self.N_c
    return cost

  def get_cost_rotations(self,object_distances=None):
    if object_distances is None:
      object_distances = self.object_distances
    cost = 0.
    #There's not a collision quaternion we're trying to avoid. Therefore, we are never within the rotational distance to the collision object. It doesn't exist for rotations
    return cost

  def get_value_translations(self,object_distances=None,goal_distance=None,dot_products=None):
    if goal_distance is None:
      goal_distance = self.dist_translation
    if object_distances is None:
      object_distances = self.object_distances
    if dot_products is None:
      dot_products = self.collision_goal_dot
    value = 0.
    for obj_id, dist_list in object_distances.items():
      for idx, dist in enumerate(dist_list):
        negative_term = goal_distance*(dist - self.collision_cost_weights[obj_id]['gamma_c_t'][idx]*self.collision_cost_weights[obj_id]['gamma_c_t'][idx])
        positive_term = goal_distance*goal_distance*dist*dist
        if negative_term >= positive_term:
          # Then straight-line path doesn't intersect this object's collision sphere
          value += (self.collision_cost_weights[obj_id]['C_c_t'][idx] + self.collision_cost_weights[obj_id]['lambda_c_t'][idx])*goal_distance/self.N_c
        else:
          # We get at least one real value for $t$.
          # t_2 = \frac{(2(x - x_g)^T(x - x_c)) + \sqrt{(2(x_g - x)^T(x - x_c))^2 - 4 |x_g - x|(|x - x_c| - \gamma_c^2) }}{2|x - x_g|} \\
          # t_1 = \frac{(2(x - x_g)^T(x - x_c)) - \sqrt{(2(x_g - x)^T(x - x_c))^2 - 4 |x_g - x|(|x - x_c| - \gamma_c^2) }}{2|x - x_g|}
          t1 = 2.*dot_products[obj_id][idx] - np.sqrt((2.*dot_products[obj_id][idx])**2 - 4.*goal_distance*(dist - self.collision_cost_weights[obj_id]['gamma_c_t'][idx]*self.collision_cost_weights[obj_id]['gamma_c_t'][idx]))
          t1 = t1/(2.*goal_distance)

          t2 = 2.*dot_products[obj_id][idx] + np.sqrt((2.*dot_products[obj_id][idx])**2 - 4.*goal_distance*(dist - self.collision_cost_weights[obj_id]['gamma_c_t'][idx]*self.collision_cost_weights[obj_id]['gamma_c_t'][idx]))
          t2 = t2/(2.*goal_distance)
          if (t1 < 0. and t2 < 0.) or (t1 > 1. and t2 > 1.):
            # We intersect the sphere behind us but it's not along the path ahead. (if both t's negative)
            # We intersect the sphere in front of us, but the sphere comes after the goal position x_g (if both t's greater than 1.)
            value += (self.collision_cost_weights[obj_id]['C_c_t'][idx] + self.collision_cost_weights[obj_id]['lambda_c_t'][idx])*goal_distance/self.N_c
          elif dist < self.collision_cost_weights[obj_id]['gamma_c_t'][idx]:
            # We're within this collision sphere of radius gamma_c_t.
            first_term = (2.*self.collision_cost_weights[obj_id]['beta_c_t'][idx] + self.collision_cost_weights[obj_id]['C_c_t'][idx] - self.collision_cost_weights[obj_id]['lambda_c_t'][idx])*goal_distance/self.N_c
            second_term = (self.collision_cost_weights[obj_id]['beta_c_t'][idx] - self.collision_cost_weights[obj_id]['lambda_c_t'][idx])*dot_products[obj_id][idx]/self.N_c
            third_term = (self.collision_cost_weights[obj_id]['beta_c_t'][idx] - self.collision_cost_weights[obj_id]['lambda_c_t'][idx])*np.sqrt(dot_products[obj_id][idx]*dot_products[obj_id][idx] - goal_distance*(dist - self.collision_cost_weights[obj_id]['gamma_c_t'][idx]*self.collision_cost_weights[obj_id]['gamma_c_t'][idx]))/self.N_c
            value += first_term + second_term + third_term
          elif np.abs(t2 - t1) <= 10.**(-6):
            # we get the same value for t_1 and t_2, meaning our path lies tangent to the sphere at one point
            value += (self.collision_cost_weights[obj_id]['C_c_t'][idx] + self.collision_cost_weights[obj_id]['lambda_c_t'][idx])*goal_distance/self.N_c
          elif dist >= self.collision_cost_weights[obj_id]['gamma_c_t'][idx]:
            # We are outside the sphere, and based on the previous conditionals, t1 and t2 are both positive, and our path intersects the sphere twice
            first_term = (self.collision_cost_weights[obj_id]['C_c_t'][idx] + self.collision_cost_weights[obj_id]['lambda_c_t'][idx])*goal_distance/self.N_c
            second_term = -2.*(self.collision_cost_weights[obj_id]['beta_c_t'][idx] - self.collision_cost_weights[obj_id]['lambda_c_t'][idx])*np.sqrt(dot_products[obj_id][idx]*dot_products[obj_id][idx] - goal_distance*(dist - self.collision_cost_weights[obj_id]['gamma_c_t'][idx]*self.collision_cost_weights[obj_id]['gamma_c_t'][idx]))/self.N_c
            value += first_term + second_term
            
    return value

  def get_value_rotations(self,object_distances=None,goal_distance=None,dot_products=None):
    # There's not really a collision quaternion to think about here. That's why the value function for rotations is different than for translations
    if goal_distance is None:
      goal_distance = self.dist_rotation
    if object_distances is None:
      object_distances = self.collision_quat_dists
    if dot_products is None:
      dot_products = self.collision_quat_dot
    value = 0.
    for obj_id, dist_list in object_distances.items():
      for idx,dist in enumerate(dist_list):
        value += self.collision_cost_weights[obj_id]['C_c_r'][idx]*goal_distance/self.N_c
    return value
  
  def get_value(self):
    return self.get_value_translations() + self.get_value_rotations()

  def get_qvalue(self):
    return self.get_qvalue_translation() + self.get_qvalue_rotation()

  def get_qnovalue(self):
    return self.get_qnovalue_translation() + self.get_qnovalue_rotation()

  def get_q_derivative(self):
    q_rot = self.get_qderivative_rotation()
    q_trans = self.get_qderivative_translation()
    
    return np.append(q_trans, q_rot)
  '''
  #parts split into translation and rotation
  def get_value_translation(self, dist_translation=None):
    if dist_translation is None:
      dist_translation = self.dist_translation

    if dist_translation <= self.TRANSLATION_DELTA_SWITCH:
      return self.TRANSLATION_QUADRATIC_COST_MULTPLIER_HALF * dist_translation*dist_translation + self.TRANSLATION_CONSTANT_ADD*dist_translation;
    else:
      return self.TRANSLATION_LINEAR_COST_MULT_TOTAL * dist_translation - self.TRANSLATION_LINEAR_COST_SUBTRACT
  '''
  '''
  def get_cost_translation(self, dist_translation=None):
    if dist_translation is None:
      dist_translation = self.dist_translation

    if dist_translation > self.TRANSLATION_DELTA_SWITCH:
      return self.ACTION_APPLY_TIME * (self.TRANSLATION_LINEAR_COST_MULT_TOTAL)
    else:
      return self.ACTION_APPLY_TIME * (self.TRANSLATION_QUADRATIC_COST_MULTPLIER * dist_translation + self.TRANSLATION_CONSTANT_ADD)
  '''
  def get_qvalue_translation(self):
    return self.get_cost_translations() + self.get_value_translations(self.object_distances_after_action,self.dist_translation_aftertrans,self.collision_goal_dot_after_action)

  def get_qnovalue_translation(self):
    return self.get_cost_translations() + self.get_value_translations(self.object_distances_no_action,self.dist_translation_afternotrans,self.collision_goal_dot_no_action)

  def get_qderivative_translation(self):
    ee_trans = self.robot_state_after_action.ee_trans
    x_minus_g = ee_trans[:3,3] - self.goal_pos
    weird_term = 2.*ee_trans[:3,3] - self.goal_pos
    goal_distance = np.linalg.norm(x_minus_g)
    dot_products = self.collision_goal_dot_after_action
    q_deriv = np.zeros(3)
    for obj_id,obj_dists in self.object_distances_after_action.items():
      for idx,dist in enumerate(obj_dists):
        negative_term = goal_distance*(dist - self.collision_cost_weights[obj_id]['gamma_c_t'][idx]*self.collision_cost_weights[obj_id]['gamma_c_t'][idx])
        positive_term = goal_distance*goal_distance*dist*dist
        if negative_term >= positive_term:
          # Then straight-line path doesn't intersect this object's collision sphere
          q_deriv += (self.collision_cost_weights[obj_id]['C_c_t'][idx] + self.collision_cost_weights[obj_id]['lambda_c_t'][idx])*x_minus_g/(goal_distance*self.N_c)
        else:
          # We get at least one real value for $t$.
          # t_2 = \frac{(2(x - x_g)^T(x - x_c)) + \sqrt{(2(x_g - x)^T(x - x_c))^2 - 4 |x_g - x|(|x - x_c| - \gamma_c^2) }}{2|x - x_g|} \\
          # t_1 = \frac{(2(x - x_g)^T(x - x_c)) - \sqrt{(2(x_g - x)^T(x - x_c))^2 - 4 |x_g - x|(|x - x_c| - \gamma_c^2) }}{2|x - x_g|}
          t1 = 2.*dot_products[obj_id][idx] - np.sqrt((2.*dot_products[obj_id][idx])**2 - 4.*goal_distance*(dist - self.collision_cost_weights[obj_id]['gamma_c_t'][idx]*self.collision_cost_weights[obj_id]['gamma_c_t'][idx]))
          t1 = t1/(2.*goal_distance)

          t2 = 2.*dot_products[obj_id][idx] + np.sqrt((2.*dot_products[obj_id][idx])**2 - 4.*goal_distance*(dist - self.collision_cost_weights[obj_id]['gamma_c_t'][idx]*self.collision_cost_weights[obj_id]['gamma_c_t'][idx]))
          t2 = t2/(2.*goal_distance)
          if (t1 < 0. and t2 < 0.) or (t1 > 1. and t2 > 1.):
             # We intersect the sphere behind us but it's not along the path ahead. (if both t's negative)
             # We intersect the sphere in front of us, but the sphere comes after the goal position x_g (if both t's greater than 1.)
             q_deriv += (self.collision_cost_weights[obj_id]['C_c_t'][idx] + self.collision_cost_weights[obj_id]['lambda_c_t'][idx])*x_minus_g/(goal_distance*self.N_c)
          elif dist < self.collision_cost_weights[obj_id]['gamma_c_t'][idx]:
            # We're within this collision sphere of radius gamma_c_t.
            x_minus_c = ee_trans[:3,3] - self.object_positions[obj_id][idx]
            first_term = (2.*self.collision_cost_weights[obj_id]['beta_c_t'][idx] + self.collision_cost_weights[obj_id]['C_c_t'][idx] - self.collision_cost_weights[obj_id]['lambda_c_t'][idx])/(self.N_c*goal_distance)
            second_term = (self.collision_cost_weights[obj_id]['beta_c_t'][idx] - self.collision_cost_weights[obj_id]['lambda_c_t'][idx])/self.N_c
            sqrt_term = np.sqrt(self.collision_cost_weights[obj_id]['gamma_c_t'][idx]*self.collision_cost_weights[obj_id]['gamma_c_t'][idx]*goal_distance - dist*goal_distance + dot_products[obj_id][idx]*dot_products[obj_id][idx])
            third_term = (self.collision_cost_weights[obj_id]['beta_c_t'][idx] - self.collision_cost_weights[obj_id]['lambda_c_t'][idx])*(dot_products[obj_id][idx] + (self.collision_cost_weights[obj_id]['gamma_c_t'][idx]*self.collision_cost_weights[obj_id]['gamma_c_t'][idx] - dist)/(2.*goal_distance))/(self.N_c*sqrt_term)
            
            x_xg_scalar = first_term + second_term + third_term

            first_term = (self.collision_cost_weights[obj_id]['beta_c_t'][idx] - self.collision_cost_weights[obj_id]['lambda_c_t'][idx])/self.N_c
            second_term = (self.collision_cost_weights[obj_id]['beta_c_t'][idx] - self.collision_cost_weights[obj_id]['lambda_c_t'][idx])*(dot_products[obj_id][idx] - goal_distance/(2.*dist))/(self.N_c*sqrt_term)
            x_xc_scalar = first_term + second_term

            q_deriv += x_minus_g*x_xg_scalar + x_minus_c*x_xc_scalar
          elif np.abs(t2 - t1) <= 10.**(-6):
            # we get the same value for t_1 and t_2, meaning our path lies tangent to the sphere at one point
            q_deriv += (self.collision_cost_weights[obj_id]['C_c_t'][idx] + self.collision_cost_weights[obj_id]['lambda_c_t'][idx])*x_minus_g/(goal_distance*self.N_c)
          elif dist >= self.collision_cost_weights[obj_id]['gamma_c_t'][idx]:
            # We are outside the sphere, and based on the previous conditionals, t1 and t2 are both positive, and our path intersects the sphere twice
            x_minus_c = ee_trans[:3,3] - self.object_positions[obj_id][idx]

            sqrt_term = np.sqrt(self.collision_cost_weights[obj_id]['gamma_c_t'][idx]*self.collision_cost_weights[obj_id]['gamma_c_t'][idx]*goal_distance - dist*goal_distance + dot_products[obj_id][idx]*dot_products[obj_id][idx])
            
            first_term = (self.collision_cost_weights[obj_id]['C_c_t'][idx] + self.collision_cost_weights[obj_id]['lambda_c_t'][idx])/(self.N_c*goal_distance)
            second_term = -2.*(self.collision_cost_weights[obj_id]['beta_c_t'][idx] - self.collision_cost_weights[obj_id]['lambda_c_t'][idx])*dot_products[obj_id][idx]/(self.N_c*sqrt_term)
            third_term = -1.*(self.collision_cost_weights[obj_id]['beta_c_t'][idx] - self.collision_cost_weights[obj_id]['lambda_c_t'][idx])*(self.collision_cost_weights[obj_id]['gamma_c_t'][idx]*self.collision_cost_weights[obj_id]['gamma_c_t'][idx] - dist)/(self.N_c*goal_distance*sqrt_term)
            x_xg_scalar = first_term + second_term + third_term

            first_term = -2.*(self.collision_cost_weights[obj_id]['beta_c_t'][idx] - self.collision_cost_weights[obj_id]['lambda_c_t'][idx])*dot_products[obj_id][idx]/(self.N_c*sqrt_term)
            second_term = -1.*(self.collision_cost_weights[obj_id]['beta_c_t'][idx] - self.collision_cost_weights[obj_id]['lambda_c_t'][idx])*goal_distance/(self.N_c*dist*sqrt_term)

            x_xc_scalar = first_term + second_term
            q_deriv += x_minus_g*x_xg_scalar + x_minus_c*x_xc_scalar
    return q_deriv

  def get_qderivative_rotation(self):
    xg_quat = transmethods.quaternion_multiply(self.goal_quat, transmethods.quaternion_inverse(self.quat_after_trans))
    xg_quat_dist =  QuaternionDistance(self.quat_after_trans, self.goal_quat)
    goal_distance = xg_quat_dist
    q_deriv = np.zeros(3)
    # We don't have a collision quaternion or whatever because that doesn't make sense
    for obj_id,obj_dists in self.object_distances_after_action.items():
      for idx,dist in enumerate(obj_dists):
        q_deriv += self.collision_cost_weights[obj_id]['C_c_r'][idx]*np.array(xg_quat[:3])/(goal_distance*self.N_c)
    return q_deriv
          
  
  '''
  def get_qderivative_translation(self):
    translation_diff = self.robot_state_after_action.ee_trans[0:3,3] - self.goal_pos
    dist_to_go = np.linalg.norm(translation_diff)
    
    if dist_to_go > self.TRANSLATION_DELTA_SWITCH:
      translation_derivative = self.TRANSLATION_LINEAR_COST_MULT_TOTAL*(translation_diff/dist_to_go)
    else:
      translation_derivative = self.TRANSLATION_CONSTANT_ADD*(translation_diff/dist_to_go)
      translation_derivative += self.TRANSLATION_QUADRATIC_COST_MULTPLIER*translation_diff

    #hacky part to make it not jumpy
    dist_translation_limit = 2e-2
    if (dist_to_go < dist_translation_limit):
      translation_derivative *= dist_to_go/dist_translation_limit

    return translation_derivative / self.ROBOT_TRANSLATION_COST_MULTIPLIER
  '''
  '''
  def get_value_rotation(self, dist_rotation=None):
    if dist_rotation is None:
      dist_rotation = self.dist_rotation

    if dist_rotation <= self.ROTATION_DELTA_SWITCH:
      return self.ROTATION_MULTIPLIER * (self.ROTATION_QUADRATIC_COST_MULTPLIER_HALF * dist_rotation*dist_rotation + self.ROTATION_CONSTANT_ADD*dist_rotation)
    else:
      return self.ROTATION_MULTIPLIER * (self.ROTATION_LINEAR_COST_MULT_TOTAL * dist_rotation - self.ROTATION_LINEAR_COST_SUBTRACT)
  '''
  '''
  def get_cost_rotation(self, dist_rotation=None):
    if dist_rotation is None:
      dist_rotation = self.dist_rotation

    if dist_rotation > self.ROTATION_DELTA_SWITCH:
      return self.ACTION_APPLY_TIME * self.ROTATION_MULTIPLIER * self.ROTATION_LINEAR_COST_MULT_TOTAL
    else:
      return self.ACTION_APPLY_TIME * self.ROTATION_MULTIPLIER * (self.ROTATION_QUADRATIC_COST_MULTPLIER * dist_rotation + self.ROTATION_CONSTANT_ADD)
  '''
  
  def get_qvalue_rotation(self):
    return self.get_cost_rotations() + self.get_value_rotations(self.collision_quat_dists_after_action,self.dist_rotation_aftertrans,self.collision_quat_dot_after_action)

  def get_qnovalue_rotation(self):
    return self.get_cost_rotations() + self.get_value_rotations(self.collision_quat_dists_no_action,self.dist_rotation_afternotrans,self.collision_quat_dot_no_action)

  """
  def get_qderivative_rotation(self):
    quat_between = transmethods.quaternion_multiply(self.goal_quat, transmethods.quaternion_inverse(self.quat_after_trans))

    rotation_derivative = quat_between[0:-1]
    rotation_derivative /= np.linalg.norm(rotation_derivative)

    if self.dist_rotation_aftertrans > self.ROTATION_DELTA_SWITCH:
      rotation_derivative_magnitude = self.ROTATION_LINEAR_COST_MULT_TOTAL
    else:
      rotation_derivative_magnitude = self.ROTATION_CONSTANT_ADD
      rotation_derivative_magnitude += self.ROTATION_QUADRATIC_COST_MULTPLIER*self.dist_rotation_aftertrans

    rotation_derivative *= self.ROTATION_MULTIPLIER * rotation_derivative_magnitude / self.ROBOT_ROTATION_COST_MULTIPLIER
    if (np.sum(np.array(self.goal_quat) * np.array(self.quat_after_trans))) > 0:
      rotation_derivative *= -1

    #check to make sure direction is correct
#    quat_thisdir = transition_quaternion(self.quat_curr, rotation_derivative, self.ACTION_APPLY_TIME)
#    val_thisdir = self.get_value_rotation(dist_rotation=QuaternionDistance(quat_thisdir, self.goal_quat))
#    quat_negdir = transition_quaternion(self.quat_curr, -1.*rotation_derivative, self.ACTION_APPLY_TIME)
#    val_negdir = self.get_value_rotation(dist_rotation=QuaternionDistance(quat_negdir, self.goal_quat))
#    if (val_thisdir < val_negdir):
#      print 'ROT DIRECTION ERROR vals this dir: ' + str(val_thisdir) + '  neg dir: ' + str(val_negdir)
#    else:
#      print 'rotdir good'

    #hacky part to make it not jumpy
    dist_rotation_limit = np.pi/12.
    #print 'dist rotation: ' + str(self.dist_rotation_aftertrans)
    if (self.dist_rotation_aftertrans < dist_rotation_limit):
      rotation_derivative *= self.dist_rotation_aftertrans/dist_rotation_limit;

    return rotation_derivative
    """

  COST_MULTIPLIER = 1.0

  #HUBER CONSTANTS
  #Values used when assistance always on
  TRANSLATION_LINEAR_MULTIPLIER = 2.25
  TRANSLATION_DELTA_SWITCH = 0.07
  TRANSLATION_CONSTANT_ADD = 0.2

  ROTATION_LINEAR_MULTIPLIER = 0.20
  #ROTATION_DELTA_SWITCH = np.pi/7.
  ROTATION_DELTA_SWITCH = np.pi/32.
  ROTATION_CONSTANT_ADD = 0.01
  ROTATION_MULTIPLIER = 0.07

  #ROBOT_TRANSLATION_COST_MULTIPLIER = 14.5
  #ROBOT_ROTATION_COST_MULTIPLIER = 0.10

  ROBOT_TRANSLATION_COST_MULTIPLIER = 40.0
  ROBOT_ROTATION_COST_MULTIPLIER = 0.05

  #HUBER CACHED CONSTANTS that will be calculated soon
  TRANSLATION_LINEAR_COST_MULT_TOTAL = 0.0
  TRANSLATION_QUADRATIC_COST_MULTPLIER = 0.0
  TRANSLATION_QUADRATIC_COST_MULTPLIER_HALF = 0.0
  TRANSLATION_LINEAR_COST_SUBTRACT = 0.0

  ROTATION_LINEAR_COST_MULT_TOTAL = 0.0
  ROTATION_QUADRATIC_COST_MULTPLIER = 0.0
  ROTATION_QUADRATIC_COST_MULTPLIER_HALF = 0.0
  ROTATION_LINEAR_COST_SUBTRACT = 0.0
  

  def set_constants(self, 
                    huber_translation_linear_multiplier, 
                    huber_translation_delta_switch, 
                    huber_translation_constant_add, 
                    huber_rotation_linear_multiplier, 
                    huber_rotation_delta_switch, 
                    huber_rotation_constant_add, 
                    huber_rotation_multiplier, 
                    robot_translation_cost_multiplier=None, 
                    robot_rotation_cost_multiplier=None):
    self.TRANSLATION_LINEAR_MULTIPLIER = huber_translation_linear_multiplier
    self.TRANSLATION_DELTA_SWITCH = huber_translation_delta_switch
    self.TRANSLATION_CONSTANT_ADD = huber_translation_constant_add

    self.ROTATION_LINEAR_MULTIPLIER = huber_rotation_linear_multiplier
    self.ROTATION_DELTA_SWITCH = huber_rotation_delta_switch
    self.ROTATION_CONSTANT_ADD = huber_rotation_constant_add
    self.ROTATION_MULTIPLIER = huber_rotation_multiplier

    if robot_translation_cost_multiplier:
      self.ROBOT_TRANSLATION_COST_MULTIPLIER = robot_translation_cost_multiplier
    if robot_rotation_cost_multiplier:
      self.ROBOT_ROTATION_COST_MULTIPLIER = robot_rotation_cost_multiplier
    
    self.calculate_cached_constants()

  #other constants that are cached for faster computation
  def calculate_cached_constants(self):
    TRANSLATION_LINEAR_COST_MULT_TOTAL
    self.TRANSLATION_LINEAR_COST_MULT_TOTAL = self.COST_MULTIPLIER * (self.TRANSLATION_LINEAR_MULTIPLIER + self.TRANSLATION_CONSTANT_ADD) # alpha + C
    self.TRANSLATION_QUADRATIC_COST_MULTPLIER = self.COST_MULTIPLIER * self.TRANSLATION_LINEAR_MULTIPLIER/self.TRANSLATION_DELTA_SWITCH # alpha/delta
    self.TRANSLATION_QUADRATIC_COST_MULTPLIER_HALF = 0.5 * self.TRANSLATION_QUADRATIC_COST_MULTPLIER # 0.5* alpha/delta
    self.TRANSLATION_LINEAR_COST_SUBTRACT = self.COST_MULTIPLIER * self.TRANSLATION_LINEAR_MULTIPLIER * self.TRANSLATION_DELTA_SWITCH * 0.5 # 0.5*alpha*delta

    self.ROTATION_LINEAR_COST_MULT_TOTAL = self.COST_MULTIPLIER * (self.ROTATION_LINEAR_MULTIPLIER + self.ROTATION_CONSTANT_ADD)
    self.ROTATION_QUADRATIC_COST_MULTPLIER = self.COST_MULTIPLIER * self.ROTATION_LINEAR_MULTIPLIER/self.ROTATION_DELTA_SWITCH
    self.ROTATION_QUADRATIC_COST_MULTPLIER_HALF = 0.5 * self.ROTATION_QUADRATIC_COST_MULTPLIER
    self.ROTATION_LINEAR_COST_SUBTRACT = self.COST_MULTIPLIER * self.ROTATION_LINEAR_MULTIPLIER * self.ROTATION_DELTA_SWITCH * 0.5

def UserInputToRobotAction(user_input):
  return np.append(user_input, np.zeros(3))

def transition_quaternion(quat, angular_vel, action_apply_time):
  norm_vel = np.linalg.norm(angular_vel)
  return transmethods.quaternion_multiply( transmethods.quaternion_about_axis(action_apply_time*norm_vel, angular_vel/norm_vel) , quat)

