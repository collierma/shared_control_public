import numpy as np
import copy
import tf_transformations as transmethods
import copy
from shape_msgs.msg import SolidPrimitive
from quartet_robot.utils import quat_msg_to_array
from shared_control.assist_policies.utils import QuaternionDistance
from shared_control.assist_policies.dmp_code.obstacle_superquadric import Obstacle_Static
#from shared_control.assist_policies.dmp_code.dmp_cartesian import DMPs_cartesian as TranslationalDMP
from shared_control.assist_policies.dmp_code.dmp_quaternion import DMPs_quaternion as RotationalDMP
import concurrent.futures

class DMPOneTargetPolicy(object):
    #ACTION_APPLY_TIME = 0.1

    def __init__(self, pose,collision_objects,ellipsoid_data,control_hz,action_apply_time):
        self.control_hz = control_hz
        self.action_apply_time = action_apply_time
        self.collision_objects = collision_objects
        ellipsoids = {}
        obj_positions = {}
        #obj_quats = {}
        #N_c = 0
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
        self.executor = concurrent.futures.ProcessPoolExecutor()
        self.dmp_future = None
        self.dmp_future_after_action = None
        #self.object_transforms = object_transforms
        self.goal_pose = pose
        self.goal_quat = transmethods.quaternion_from_matrix(pose)
        self.goal_pos = pose[0:3,3]
        self.rollout = None
        #self.N_c = 1.

    def computeDMPstuff(self,q_init,v0,dt,K=1050.0,tol=0.01):
        quat_between = transmethods.quaternion_multiply(q_init,transmethods.quaternion_inverse(self.goal_quat))
        w = min(0.9999999, max(-0.999999, quat_between[-1]))
        phi = 2.*np.arccos(w)
        angle = min(phi, 2.* np.pi - phi)
        if np.abs(angle) <= 10.**(-6):
            axis = np.zeros(3)
        else:
            axis = quat_between[:3]/(np.sin(angle/2.))
        
        q_init =  np.append(q_init[-1],q_init[:3])
        goal_quat = np.append(self.goal_quat[-1],self.goal_quat[:3])
        dmp = RotationalDMP(n_dmps=3,K=K,dt=dt,tol=tol,q_0=q_init,q_goal=goal_quat)
        
        q_t = [transmethods.quaternion_about_axis(t*angle,axis) for t in t_span]
        q_t = np.array([np.append(q[-1],q[:3]) for q in q_t])
        force = dmp.imitate_path(t_des=t_span,q_des=q_t)
        
        dmp.reset_state(v0=v0.flatten())

        rollout_quats = self.rollout_quat_dmp(dmp)
        return dmp, rollout_quats

    def rollout_quat_dmp(self,dmp=None):
        if dmp is None:
            dmp = self.dmp
        q_track = []
        dq_track = []
        ddq_track = []
        while(np.linalg.norm(dmp.q - dmp.q_goal) > dmp.tol):
            q,dq,ddq = dmp.step()
            q_track.append(q)
            dq_track.append(dq)
            ddq_track.append(ddq)
        return (q_track,dq_track,ddq_track)

    def get_new_rollout(self,old_rollout,q_state):
        q_states = old_rollout[0]
        w_q_states = np.array([np.append(q[1:],q[0]) for q in q_states])
        angles = np.array([QuaternionDistance(q_state,q) for q in w_q_states])
        min_idx = np.argmin(np.abs(angles))
        r_q_state = np.append(q_state[-1],q_state[:3])
        new_rollout = (np.insert(old_rollout[0][min_idx:],0,r_q_state,axis=0),np.insert(old_rollout[1][min_idx:],0,np.zeros(3),axis=0),np.insert(old_rollout[2][min_idx:],0,np.zeros(3),axis=0))
        return new_rollout, min_idx
        
    def update(self, robot_state, user_action,current_twist,translational_values):
        self.robot_state = copy.deepcopy(robot_state)
        self.user_action = copy.deepcopy(user_action)
        self.robot_state_after_action = self.state_after_user_action(robot_state, user_action)

        self.trans_value = translational_values[0]
        self.trans_value_after_action = translational_values[1]
        self.trans_value_after_inaction = translational_values[2]
        self.dx = translational_values[3]
        
        if self.dmp_future is None:
            q_init = transmethods.quaternion_from_matrix(robot_state.ee_trans)
            v0 = current_twist[3:]
            self.dmp_future = self.executor.submit(self.computeDMPstuff,q_init,v0.flatten(),self.action_apply_time)
        if self.dmp_future.done():
            self.dmp,self.rollout = self.dmp_future.result()
            self.rollout_after_action,min_idx = self.get_new_rollout(self.rollout,transmethods.quaternion_from_matrix(self.robot_state_after_action.ee_trans))
            self.new_rollout = copy.deepcopy(self.rollout)
            self.new_rollout_after_action = copy.deepcopy(self.rollout_after_action)
            self.new_rollout_after_inaction = copy.deepcopy(self.new_rollout)
            q_init = transmethods.quaternion_from_matrix(robot_state.ee_trans)
            v0 = current_twist[3:]
            self.dmp_future = self.executor.submit(self.computeDMPstuff,q_init,v0.flatten(),self.action_apply_time)
        else:
            if not self.rollout is None:
                self.new_rollout, min_idx = self.get_new_rollout(self.rollout,transmethods.quaternion_from_matrix(robot_state.ee_trans))
                self.new_rollout_after_action, min_idx = self.get_new_rollout(self.new_rollout,transmethods.quaternion_from_matrix(self.robot_state_after_action.ee_trans))
                self.new_rollout_after_inaction = copy.deepcopy(self.new_rollout)
    
    def is_ready(self):
        if self.rollout is None:
            return False
        else:
            return True
        

    def get_action(self):
        ee_trans = self.last_ee_trans
        pos_diff = 5.*(self.goal_pose[0:3,3] - ee_trans[0:3,3])
        pos_diff_norm = np.linalg.norm(pos_diff)
        clip_norm_val = 0.02
        if (pos_diff_norm > clip_norm_val):
            pos_diff /= pos_diff_norm/clip_norm_val

        return pos_diff

    #def pose_after_user_action(self, ee_trans, user_action):
    def state_after_user_action(self, robot_state, user_action):
        return robot_state.state_after_action(user_action, self.action_apply_time)
