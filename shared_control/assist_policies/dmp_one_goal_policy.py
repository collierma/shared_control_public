#WE DON'T EXPECT TO USE THIS CLASS, BUT RATHER ONE THAT INHERITS FROM IT
#Generic assistance policy for one target
import numpy as np
import copy
#import IPython
import concurrent.futures

from shared_control.assist_policies.dmp_target_policy import DMPTargetPolicy
from shared_control.assist_policies.dmp_code.obstacle_superquadric import Obstacle_Static
from shared_control.assist_policies.dmp_code.dmp_cartesian import DMPs_cartesian as TranslationalDMP

class DMPOneGoalPolicy(object):
  def __init__(self, goal,collision_objects,ellipsoid_data,control_hz,action_apply_time):
    self.goal = goal
    self.goal_pose = goal.pose
    self.goal_pos = goal.pose[:3,3]
    self.control_hz = control_hz
    self.trans_delta_switch = 0.05
    self.trans_beta = 2.
    self.action_apply_time = action_apply_time

  for obj in self.collision_objects:
    ellipsoids[obj.id] = []
    obj_positions[obj.id] = []
    #obj_quats[obj.id] = []
    for idx,(primitive_shape,primitive_pose) in enumerate(zip(obj.primitives,obj.primitive_poses)):
      obj_positions[obj.id].append([primitive_pose.position.x,primitive_pose.position.y,primitive_pose.position.z])
      #rot_mat = transmethods.quaternion_matrix([primitive_pose.orientation.x,primitive_pose.orientation.y,primitive_pose.orientation.z, primitive_pose.orientation.w])
      #obj_quats[obj.id].append(transmethods.quaternion_from_matrix(rot_mat))
      #N_c += 1
      center,radii,rotation = ellipsoid_data[obj.id][idx]
      axes = np.array([[radii[0],0.0,0.0],
                   [0.0,radii[1],0.0],
                   [0.0,0.0,radii[2]]])
      # rotate accordingly
      for i in range(len(axes)):
        axes[i] = np.dot(axes[i], rotation)
      #print(axes)
      ellipsoids[obj.id].append(Obstacle_Static(center=center,axis=radii,A=10.))
                  
    self.object_positions = obj_positions
    self.ellipsoids = ellipsoids

    self.dmp_future = None
    self.executor = concurrent.futures.ProcessPoolExecutor()
    self.target_executor = concurrent.futures.ProcessPoolExecutor()
    self.value_trans = None
    self.value_trans_after_action = None
    self.value_trans_after_inaction = None

    self.target_assist_policies = []
    for pose in self.goal.target_poses:
      self.target_assist_policies.append(DMPTargetPolicy(pose,collision_objects,ellipsoid_data,control_hz,action_apply_time))
    self.min_val_ind = 0
  
  def computeDMPstuff(self,x_init,v0,dt,K=1050.0,tol=0.01):
    dmp = TranslationalDMP(n_dmps=3,K=K,dt=dt,tol=tol,x_0=x_init,x_goal=self.goal_pos)
    t_span = np.linspace(0.0, 1.0, 100)
    x_t = np.array([t*(self.goal_pos - x_init) + x_init for t in t_span])
    force = dmp.imitate_path(t_des=t_span, x_des=x_t)
    
    dmp.reset_state(v0=v0.flatten())
  
    rollout = self.rollout_dmp(dmp)
    value_trans = self.get_value_translations(rollout)
    return dmp,rollout,value_trans

  def compute_new_value(self,rollout,old_value,x_state):
    x_states = rollout[0]
    x_minus_states = x_states - x_state
    norms = np.linalg.norm(x_minus_states,axis=1)
    min_idx = np.argmin(norms)
    if min_idx == 0:
      first_vec = x_minus_states[0]
      second_vec = x_minus_states[1]
      if np.dot(first_vec,second_vec) > 0.:
        # vecs in same directions: x_state is 'before' x_states[0]
        value = np.insert(old_value,0,self.get_cost_translations(x_state))
      else:
        # vecs in oppposite directions: x_state is 'after' x_state[0]
        value = np.insert(old_value[1:],0,self.get_cost_translations(x_state))
    elif min_idx == len(norms) - 1:
      first_vec = x_minus_states[-1]
      second_vec = x_minus_states[-2]
      if np.dot(first_vec,second_vec) > 0.:
        # vecs in same direction: x_state is 'after' x_states[-1]
        value = np.array([self.get_cost_translations(x_state)])
      else:
        value = np.array([self.get_cost_translations(x_state),old_value[-1]])
    else:
      first_vec = x_minus_states[min_idx]
      second_vec = x_minus_states[min_idx + 1]
      if np.dot(first_vec,second_vec) > 0.:
        # same direction, x_state is in front of x_states[min_idx]
        value = np.insert(old_value[min_idx:],0,self.get_cost_translations(x_state))
      else:
        value = np.insert(old_value[min_idx+1:],0,self.get_cost_translations(x_state))
    return value,min_idx
  
  def update(self,robot_state,user_action,current_twist):
    self.last_robot_state = robot_state
    self.last_user_action = user_action
    self.robot_state = robot_state
    self.user_action = user_action
    self.position_after_action = self.state_after_action(robot_state,user_action)
    
    
    if self.dmp_future is None:
      x_init = robot_state.ee_trans[:3,3]
      v0 = current_twist[:3]
      self.dmp_future = self.executor.submit(self.computeDMPstuff,x_init.flatten(),v0.flatten(),dt=self.action_apply_time)
    if self.dmp_future.done():
      self.dmp,self.rollout,self.value_trans = self.dmp_future.result()
      x_states = self.rollout[0]
      x_states = np.array(x_states)
      
      self.value_trans_after_action,min_idx = self.compute_new_value(self.rollout,self.value_trans,self.position_after_action)
      
      self.value_trans_after_inaction = copy.deepcopy(self.value_trans)
      
      x_init = robot_state.ee_trans[:3,3]
      v0 = current_twist[:3]
      self.dmp_future = self.executor.submit(self.computeDMPstuff,x_init.flatten(),v0.flatten(),dt=self.action_apply_time)
      
      func_args = [(targ_policy,robot_state, user_action,current_twist,(self.value_trans,self.value_trans_after_action,self.value_trans_after_inaction,self.rollout[1][min_idx])) for targ_policy in self.target_assist_policies]
      results = self.target_executor.map(self.update_target_policy,func_args)
      
      values = [targ_policy.get_value() for targ_policy in self.target_assist_policies]
      self.min_val_ind = np.argmin(values)
    else:
      if not self.value_trans is None:
        self.value_trans,_ = self.compute_new_value(self.rollout,self.value_trans,robot_state.ee_trans[:3,3])

        self.value_after_trans,min_idx = self.compute_new_value(self.rollout,self.value_trans,self.position_after_trans)

        func_args = [(targ_policy,robot_state, user_action,current_twist,(self.value_trans,self.value_trans_after_action,self.value_trans_after_inaction,self.rollout[1][min_idx])) for targ_policy in self.target_assist_policies]
        results = self.target_executor.map(self.update_target_policy,func_args)
        #for target_policy in self.target_assist_policies:
        #  target_policy.update(robot_state, user_action,current_twist,(self.value_trans,self.value_trans_after_action,self.value_trans_after_inaction,self.rollout[1][min_idx]))

        values = [targ_policy.get_value() for targ_policy in self.target_assist_policies]
        self.min_val_ind = np.argmin(values)
      else:
        func_args = [(targ_policy,robot_state, user_action,current_twist,(self.value_trans,self.value_trans_after_action,self.value_trans_after_inaction,np.zeros(3))) for targ_policy in self.target_assist_policies]
        results = self.target_executor.map(self.update_target_policy,func_args)
        
        #for target_policy in self.target_assist_policies:
        #  target_policy.update(robot_state, user_action,current_twist,(self.value_trans,self.value_trans_after_action,self.value_trans_after_inaction,np.zeros(3)))

  def update_target_policy(self,target_policy,robot_state,user_action,current_twist,translational_values):
      target_policy.update(robot_state,user_action,current_twist,translational_values)
    
    
  def force_function(self,x,v):
    f = np.zeros(3)
    for obj_id,ellipsoids in self.ellipsoids.items():
      for ellipsoid in ellipsoids:
          f += ellipsoid.gen_external_force(x)
    return f

  def rollout_dmp(self,dmp):
    x_track = []
    dx_track = []
    ddx_track = []
    while(np.linalg.norm(dmp.x - dmp.x_goal) > dmp.tol):
      x,dx,ddx = dmp.step(external_force=self.force_function)
      x_track.append(x)
      dx_track.append(dx)
      ddx_track.append(ddx)
    return (x_track,dx_track,ddx_track)

  def get_value(self):
    return self.target_assist_policies[self.min_val_ind].get_value()

  def get_cost_translations(self,x_position):
    x_minus_g = x_position - self.goal_pos
    trans_dist = np.linalg.norm(x_minus_g)
    if trans_dist > self.trans_delta_switch:
      cost = self.trans_beta*self.action_apply_time
    else:
      cost = self.trans_beta*self.action_apply_time*trans_dist/self.trans_delta_switch
    return cost

  def get_value_translations(self,rollout):
    traj = rollout[0]
    value = np.array([self.get_cost_translations(x) for x in traj])
    return value

  def is_ready(self):
    if self.value_trans is None or not all([targ_policy.is_ready() for targ_policy in self.target_assist_policies]):
      return False
    else:
      return True
    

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

  def state_after_user_action(self,robot_state,user_action):
    ee_pos = robot_state.ee_trans[:3,3]
    twist = user_action.twist[:3]
    return ee_pos + twist*self.action_apply_time
    
