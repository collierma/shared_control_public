import numpy as np
import copy
import tf_transformations as transmethods
import copy
from shape_msgs.msg import SolidPrimitive
from quartet_robot.utils import quat_msg_to_array
from shared_control.assist_policies.utils import QuaternionDistance

class CollisionAwareOneTargetPolicy(object):
    ACTION_APPLY_TIME = 0.1

    def __init__(self, pose,collision_objects,collision_cost_weights):
        self.collision_objects = collision_objects
        self.collision_cost_weights = collision_cost_weights
        obj_positions = {}
        obj_quats = {}
        N_c = 0
        for obj in self.collision_objects:
            obj_positions[obj.id] = []
            obj_quats[obj.id] = []
            for primitive_shape,primitive_pose in zip(obj.primitives,obj.primitive_poses):
                obj_positions[obj.id].append([primitive_pose.position.x,primitive_pose.position.y,primitive_pose.position.z])
                rot_mat = transmethods.quaternion_matrix([primitive_pose.orientation.x,primitive_pose.orientation.y,primitive_pose.orientation.z, primitive_pose.orientation.w])
                obj_quats[obj.id].append(transmethods.quaternion_from_matrix(rot_mat))
                N_c += 1
                    
        self.object_positions = obj_positions
        self.object_quats = obj_quats
        #self.object_transforms = object_transforms
        self.goal_pose = pose
        self.goal_quat = transmethods.quaternion_from_matrix(pose)
        self.goal_pos = pose[0:3,3]
        self.N_c = 1.

    def update(self, robot_state, user_action):
        self.robot_state = copy.deepcopy(robot_state)
        self.user_action = copy.deepcopy(user_action)
        self.robot_state_after_action = self.state_after_user_action(robot_state, user_action)

        self.robot_no_state = copy.deepcopy(robot_state)
        self.user_inaction = copy.deepcopy(user_action)
        self.user_inaction.twist = np.zeros(self.user_inaction.twist.shape[0])
        self.robot_state_after_inaction = self.state_after_user_action(self.robot_no_state, self.user_inaction)
        #self.collision_distances = self.compute_dist_to_collisions(robot_state,user_action)
        #self.collision_distances_after_action = self.compute_dist_to_collisions(self.robot_state_after_action,user_action)
        #self.collision_distances_no_action = self.compute_dist_to_collisions(self.robot_state_after_inaction,self.user_inaction)
        self.object_distances = self.compute_object_distances(robot_state,user_action)
        self.object_distances_after_action = self.compute_object_distances(self.robot_state_after_action,user_action)
        self.object_distances_no_action = self.compute_object_distances(self.robot_state_after_inaction,self.user_inaction)
        self.collision_goal_dot = self.compute_dot_products(robot_state,user_action)
        self.collision_goal_dot_after_action = self.compute_dot_products(self.robot_state_after_action,user_action)
        self.collision_goal_dot_no_action = self.compute_dot_products(self.robot_state_after_inaction,self.user_inaction)
        self.collision_quat_dists = self.compute_quat_dists(robot_state,user_action)
        self.collision_quat_dists_after_action = self.compute_quat_dists(self.robot_state_after_action,user_action)
        self.collision_quat_dists_no_action = self.compute_quat_dists(self.robot_state_after_inaction,self.user_inaction)

    def compute_quat_dists(self,robot_state,user_action):
        ee_trans = robot_state.ee_trans
        ee_quat = transmethods.quaternion_from_matrix(ee_trans)
        
        quat_dists = {}
        for obj_id,quats in self.object_quats.items():
            quat_dists[obj_id] = []
            for idx,quat in enumerate(quats):
                quat_dists[obj_id].append(QuaternionDistance(ee_quat,quat))
        return quat_dists

    def compute_dot_products(self,robot_state,user_action):
        ee_trans = robot_state.ee_trans
        ee_pos = ee_trans[:3,3]
        ee_pos = ee_pos.flatten()
        x_to_goal = ee_pos - self.goal_pos.flatten()
        dot_prods = {}
        for obj_id,obj_positions in self.object_positions.items():
            obj_pos = np.array(obj_positions)
            x_to_collision = ee_pos - obj_pos
            big_x_to_goal = np.repeat(x_to_goal,x_to_collision.shape[0],axis=0)
            dot_prods[obj_id] = np.matmul(big_x_to_goal,x_to_collision.T)
        return dot_prods
            
        
    def compute_object_distances(self,robot_state,user_action):
        ee_trans = robot_state.ee_trans
        ee_position = ee_trans[:3,3]
        ee_position = ee_position.flatten()
        dists = {}
        for obj_id,obj_positions in self.object_positions.items():
            #dists[obj.id] = []
            obj_pos = np.array(obj_positions)
            diff = ee_position - obj_pos
            dists[obj_id] = np.linalg.norm(diff,axis=1)
        return dists

    def compute_dist_to_collisions(self,robot_state,user_action):
        dists = {}
        ee_trans = robot_state.ee_trans
        ee_position = ee_trans[:3,3]
        ee_position = ee_position.flatten()
        for obj in self.collision_objects:
            dists[obj.id] = []
            for primitive_shape,primitive_pose in zip(obj.primitives,obj.primitive_poses):
                prim_position = np.array([primitive_pose.position.x,primitive_pose.position.y,primitive_pose.position.z])
                prim_quat_array = quat_msg_to_array(primitive_pose.orientation)
                prim_transform = transmethods.quaternion_matrix(prim_quat_array)
                if primitive_shape.type == SolidPrimitive.BOX:
                    dimensions = primitive_shape.dimensions
                    
                    x_val_max = prim_position[0] + 0.5*dimensions[0]
                    x_val_min = prim_position[0] - 0.5*dimensions[0]
                    
                    y_val_max = prim_position[1] + 0.5*dimensions[1]
                    y_val_min = prim_position[1] - 0.5*dimensions[1]

                    z_val_max = prim_position[2] + 0.5*dimensions[2]
                    z_val_min = prim_position[2] - 0.5*dimensions[2]

                    vertex1 = np.matmul(prim_transform,np.array([[x_val_max],[y_val_max],[z_val_max]]))
                    vertex2 = np.matumul(prim_transform,np.array([[x_val_max],[y_val_min],[z_val_max]]))
                    vertex3 = np.matmul(prim_transform,np.array([[x_val_max],[y_val_max],[z_val_min]]))
                    vertex4 = np.matmul(prim_transform,np.array([[x_val_max],[y_val_min],[z_val_min]]))
                    vertex5 = np.matmul(prim_transform,np.array([[x_val_min],[y_val_max],[z_val_max]]))
                    vertex6 = np.matmul(prim_transform,np.array([[x_val_min],[y_val_min],[z_val_max]]))
                    vertex7 = np.matmul(prim_transform,np.array([[x_val_min],[y_val_max],[z_val_min]]))
                    vertex8 = np.matmul(prim_transform,np.array([[x_val_min],[y_val_min],[z_val_min]]))
                    
                    # X is backward and forward

                    vector1 = vertex1 - vertex5
                    vector2 = vertex1 - vertex3
                    left_face_normal = np.cross(vector1,vector2)
                    left_face_point = vertex1
                    left_face_D = - (left_face_normal[0]*left_face_point[0] + left_face_normal[1]*left_face_point[1] + left_face_normal[2]*left_face_point[2])

                    numerator = np.sqrt(left_face_normal[0]*ee_position[0] + left_face_normal[1]*ee_position[1] + left_face_normal[2]*ee_position[2] + left_face_D)
                    denominator = np.linalg.norm(left_face_normal)
                    dist_left_face = numerator/denominator
                    #dists.append(numerator/denominator)

                    vector1 = vertex1 - vertex5
                    vector2 = vertex1 - vertex2

                    top_face_normal = np.cross(vector1,vector2)
                    top_face_point = vertex1
                    top_face_D = - (top_face_normal[0]*top_face_point[0] + top_face_normal[1]*top_face_point[1] + top_face_normal[2]*top_face_point[2])
                   
                    numerator = np.sqrt(top_face_normal[0]*ee_position[0] + top_face_normal[1]*ee_position[1] + top_face_normal[2]*ee_position[2] + top_face_D)
                    denominator = np.linalg.norm(top_face_normal)
                    dist_top_face = numerator/denominator

                    vector1 = vertex1 - vertex2
                    vector2 = vertex1 - vertex3

                    front_face_normal = np.cross(vector1,vector2)
                    front_face_point = vertex1
                    front_face_D = - (front_face_normal[0]*front_face_point[0] + front_face_normal[1]*front_face_point[1] + front_face_normal[2]*front_face_point[2])

                    numerator = np.sqrt(front_face_normal[0]*ee_position[0] + front_face_normal[1]*ee_position[1] + front_face_normal[2]*ee_position[2] + front_face_D)
                    denominator = np.linalg.norm(front_face_normal)
                    dist_front_face = numerator/denominator

                    vector1 = vertex8 - vertex4
                    vector2 = vertex8 - vertex6
                    
                    right_face_normal = np.cross(vector1,vector2)
                    right_face_point = vertex8
                    right_face_D = - (right_face_normal[0]*right_face_point[0] + right_face_normal[1]*right_face_point[1] + right_face_normal[2]*right_face_point[2])

                    numerator = np.sqrt(right_face_normal[0]*ee_position[0] + right_face_normal[1]*ee_position[1] + right_face_normal[2]*ee_position[2] + right_face_D)
                    denominator = np.linalg.norm(right_face_normal)
                    dist_right_face = numerator/denominator

                    vector1 = vertex8 - vertex4
                    vector2 = vertex8 - vertex7
                    
                    bottom_face_normal = np.cross(vector1,vector2)
                    bottom_face_point = vertex8
                    bottom_face_D = - (bottom_face_normal[0]*bottom_face_point[0] + bottom_face_normal[1]*bottom_face_point[1] + bottom_face_normal[2]*bottom_face_point[2])

                    numerator = np.sqrt(bottom_face_normal[0]*ee_position[0] + bottom_face_normal[1]*ee_position[1] + bottom_face_normal[2]*ee_position[2] + bottom_face_D)
                    denominator = np.linalg.norm(bottom_face_normal)
                    dist_bottom_face = numerator/denominator

                    vector1 = vertex8 - vertex7
                    vector2 = vertex8 - vertex6

                    back_face_normal = np.cross(vector1,vector2)
                    back_face_point = vertex8
                    back_face_D = - (back_face_normal[0]*back_face_point[0] + back_face_normal[1]*back_face_point[1] + back_face_normal[2]*back_face_point[2])

                    numerator = np.sqrt(back_face_normal[0]*ee_position[0] + back_face_normal[1]*ee_position[1] + back_face_normal[2]*ee_position[2] + back_face_D)
                    denominator = np.linalg.norm(back_face_normal)
                    dist_back_face = numerator/denominator

                    prim_dists = np.array([dist_left_face,dist_top_face,dist_front_face,dist_right_face,dist_bottom_face,dist_back_face])
                    dists[obj.id].append(np.min(prim_dists))
                elif primitive_shape.type == SolidPrimitive.SPHERE:
                    radius = primitive_shape.dimensions[0]
                    dist_sphere = np.linalg.norm(prim_position - ee_position) - radius

                    dists[obj.id].append(dist_sphere)
                elif primitive_shape.type == SolidPrimitive.CYLINDER:
                    height,radius = primitive_shape.dimensions[0],primitive_shape.dimensions[1]
                    dims_as_array = np.array([radius,radius,0.5*height])
                    dims_as_array = dims_as_array.reshape((3,1))
                    #dims_transformed = np.matmul(prim_transform,dims_as_array)
                    
                    x_val_max = prim_position[0] + radius
                    x_val_min = prim_position[0] - radius
                    y_val_max = prim_position[1] + radius
                    y_val_min = prim_position[1] - radius
                    z_val_max = prim_position[2] + 0.5*height
                    z_val_min = prim_position[2] - 0.5*height

                    # Treat like box over cylinder
                    vertex1 = np.matmul(prim_transform,np.array([[x_val_max],[y_val_max],[z_val_max]]))
                    vertex2 = np.matmul(prim_transform,np.array([[x_val_max],[y_val_min],[z_val_max]]))
                    vertex3 = np.matmul(prim_transform,np.array([[x_val_max],[y_val_max],[z_val_min]]))
                    vertex4 = np.matmul(prim_transform,np.array([[x_val_max],[y_val_min],[z_val_min]]))
                    vertex5 = np.matmul(prim_transform,np.array([[x_val_min],[y_val_max],[z_val_max]]))
                    vertex6 = np.matmul(prim_transform,np.array([[x_val_min],[y_val_min],[z_val_max]]))
                    vertex7 = np.matmul(prim_transform,np.array([[x_val_min],[y_val_max],[z_val_min]]))
                    vertex8 = np.matmul(prim_transform,np.array([[x_val_min],[y_val_min],[z_val_min]]))

                    vector1 = vertex1 - vertex5
                    vector2 = vertex1 - vertex3
                    left_face_normal = np.cross(vector1,vector2)
                    left_face_point = vertex1
                    left_face_D = - (left_face_normal[0]*left_face_point[0] + left_face_normal[1]*left_face_point[1] + left_face_normal[2]*left_face_point[2])

                    numerator = np.sqrt(left_face_normal[0]*ee_position[0] + left_face_normal[1]*ee_position[1] + left_face_normal[2]*ee_position[2] + left_face_D)
                    denominator = np.linalg.norm(left_face_normal)
                    dist_left_face = numerator/denominator
                    #dists.append(numerator/denominator)

                    vector1 = vertex1 - vertex5
                    vector2 = vertex1 - vertex2

                    top_face_normal = np.cross(vector1,vector2)
                    top_face_point = vertex1
                    top_face_D = - (top_face_normal[0]*top_face_point[0] + top_face_normal[1]*top_face_point[1] + top_face_normal[2]*top_face_point[2])
                   
                    numerator = np.sqrt(top_face_normal[0]*ee_position[0] + top_face_normal[1]*ee_position[1] + top_face_normal[2]*ee_position[2] + top_face_D)
                    denominator = np.linalg.norm(top_face_normal)
                    dist_top_face = numerator/denominator

                    vector1 = vertex1 - vertex2
                    vector2 = vertex1 - vertex3

                    front_face_normal = np.cross(vector1,vector2)
                    front_face_point = vertex1
                    front_face_D = - (front_face_normal[0]*front_face_point[0] + front_face_normal[1]*front_face_point[1] + front_face_normal[2]*front_face_point[2])

                    numerator = np.sqrt(front_face_normal[0]*ee_position[0] + front_face_normal[1]*ee_position[1] + front_face_normal[2]*ee_position[2] + front_face_D)
                    denominator = np.linalg.norm(front_face_normal)
                    dist_front_face = numerator/denominator

                    vector1 = vertex8 - vertex4
                    vector2 = vertex8 - vertex6
                    
                    right_face_normal = np.cross(vector1,vector2)
                    right_face_point = vertex8
                    right_face_D = - (right_face_normal[0]*right_face_point[0] + right_face_normal[1]*right_face_point[1] + right_face_normal[2]*right_face_point[2])

                    numerator = np.sqrt(right_face_normal[0]*ee_position[0] + right_face_normal[1]*ee_position[1] + right_face_normal[2]*ee_position[2] + right_face_D)
                    denominator = np.linalg.norm(right_face_normal)
                    dist_right_face = numerator/denominator

                    vector1 = vertex8 - vertex4
                    vector2 = vertex8 - vertex7
                    
                    bottom_face_normal = np.cross(vector1,vector2)
                    bottom_face_point = vertex8
                    bottom_face_D = - (bottom_face_normal[0]*bottom_face_point[0] + bottom_face_normal[1]*bottom_face_point[1] + bottom_face_normal[2]*bottom_face_point[2])

                    numerator = np.sqrt(bottom_face_normal[0]*ee_position[0] + bottom_face_normal[1]*ee_position[1] + bottom_face_normal[2]*ee_position[2] + bottom_face_D)
                    denominator = np.linalg.norm(bottom_face_normal)
                    dist_bottom_face = numerator/denominator

                    vector1 = vertex8 - vertex7
                    vector2 = vertex8 - vertex6

                    back_face_normal = np.cross(vector1,vector2)
                    back_face_point = vertex8
                    back_face_D = - (back_face_normal[0]*back_face_point[0] + back_face_normal[1]*back_face_point[1] + back_face_normal[2]*back_face_point[2])

                    numerator = np.sqrt(back_face_normal[0]*ee_position[0] + back_face_normal[1]*ee_position[1] + back_face_normal[2]*ee_position[2] + back_face_D)
                    denominator = np.linalg.norm(back_face_normal)
                    dist_back_face = numerator/denominator

                    prim_dists = np.array([dist_left_face,dist_top_face,dist_front_face,dist_right_face,dist_bottom_face,dist_back_face])
                    dists[obj.id].append(np.min(prim_dists))
                elif primitive_shape.type == SolidPrimitive.CONE:
                    height,radius = primitive_shape.dimensions[0],primitive_shape.dimensions[1]
                    
                    x_val_max = prim_position[0] + radius
                    x_val_min = prim_position[0] - radius
                    y_val_max = prim_position[1] + radius
                    y_val_min = prim_position[1] - radius
                    z_val_max = prim_position[2] + 0.5*height
                    z_val_min = prim_position[2] - 0.5*height

                    # Treat like box over cone
                    vertex1 = np.matmul(prim_transform,np.array([[x_val_max],[y_val_max],[z_val_max]]))
                    vertex2 = np.matmul(prim_transform,np.array([[x_val_max],[y_val_min],[z_val_max]]))
                    vertex3 = np.matmul(prim_transform,np.array([[x_val_max],[y_val_max],[z_val_min]]))
                    vertex4 = np.matmul(prim_transform,np.array([[x_val_max],[y_val_min],[z_val_min]]))
                    vertex5 = np.matmul(prim_transform,np.array([[x_val_min],[y_val_max],[z_val_max]]))
                    vertex6 = np.matmul(prim_transform,np.array([[x_val_min],[y_val_min],[z_val_max]]))
                    vertex7 = np.matmul(prim_transform,np.array([[x_val_min],[y_val_max],[z_val_min]]))
                    vertex8 = np.matmul(prim_transform,np.array([[x_val_min],[y_val_min],[z_val_min]]))

                    vector1 = vertex1 - vertex5
                    vector2 = vertex1 - vertex3
                    left_face_normal = np.cross(vector1,vector2)
                    left_face_point = vertex1
                    left_face_D = - (left_face_normal[0]*left_face_point[0] + left_face_normal[1]*left_face_point[1] + left_face_normal[2]*left_face_point[2])

                    numerator = np.sqrt(left_face_normal[0]*ee_position[0] + left_face_normal[1]*ee_position[1] + left_face_normal[2]*ee_position[2] + left_face_D)
                    denominator = np.linalg.norm(left_face_normal)
                    dist_left_face = numerator/denominator
                    #dists.append(numerator/denominator)

                    vector1 = vertex1 - vertex5
                    vector2 = vertex1 - vertex2

                    top_face_normal = np.cross(vector1,vector2)
                    top_face_point = vertex1
                    top_face_D = - (top_face_normal[0]*top_face_point[0] + top_face_normal[1]*top_face_point[1] + top_face_normal[2]*top_face_point[2])
                   
                    numerator = np.sqrt(top_face_normal[0]*ee_position[0] + top_face_normal[1]*ee_position[1] + top_face_normal[2]*ee_position[2] + top_face_D)
                    denominator = np.linalg.norm(top_face_normal)
                    dist_top_face = numerator/denominator

                    vector1 = vertex1 - vertex2
                    vector2 = vertex1 - vertex3

                    front_face_normal = np.cross(vector1,vector2)
                    front_face_point = vertex1
                    front_face_D = - (front_face_normal[0]*front_face_point[0] + front_face_normal[1]*front_face_point[1] + front_face_normal[2]*front_face_point[2])

                    numerator = np.sqrt(front_face_normal[0]*ee_position[0] + front_face_normal[1]*ee_position[1] + front_face_normal[2]*ee_position[2] + front_face_D)
                    denominator = np.linalg.norm(front_face_normal)
                    dist_front_face = numerator/denominator

                    vector1 = vertex8 - vertex4
                    vector2 = vertex8 - vertex6
                    
                    right_face_normal = np.cross(vector1,vector2)
                    right_face_point = vertex8
                    right_face_D = - (right_face_normal[0]*right_face_point[0] + right_face_normal[1]*right_face_point[1] + right_face_normal[2]*right_face_point[2])

                    numerator = np.sqrt(right_face_normal[0]*ee_position[0] + right_face_normal[1]*ee_position[1] + right_face_normal[2]*ee_position[2] + right_face_D)
                    denominator = np.linalg.norm(right_face_normal)
                    dist_right_face = numerator/denominator

                    vector1 = vertex8 - vertex4
                    vector2 = vertex8 - vertex7
                    
                    bottom_face_normal = np.cross(vector1,vector2)
                    bottom_face_point = vertex8
                    bottom_face_D = - (bottom_face_normal[0]*bottom_face_point[0] + bottom_face_normal[1]*bottom_face_point[1] + bottom_face_normal[2]*bottom_face_point[2])

                    numerator = np.sqrt(bottom_face_normal[0]*ee_position[0] + bottom_face_normal[1]*ee_position[1] + bottom_face_normal[2]*ee_position[2] + bottom_face_D)
                    denominator = np.linalg.norm(bottom_face_normal)
                    dist_bottom_face = numerator/denominator

                    vector1 = vertex8 - vertex7
                    vector2 = vertex8 - vertex6

                    back_face_normal = np.cross(vector1,vector2)
                    back_face_point = vertex8
                    back_face_D = - (back_face_normal[0]*back_face_point[0] + back_face_normal[1]*back_face_point[1] + back_face_normal[2]*back_face_point[2])

                    numerator = np.sqrt(back_face_normal[0]*ee_position[0] + back_face_normal[1]*ee_position[1] + back_face_normal[2]*ee_position[2] + back_face_D)
                    denominator = np.linalg.norm(back_face_normal)
                    dist_back_face = numerator/denominator

                    prim_dists = np.array([dist_left_face,dist_top_face,dist_front_face,dist_right_face,dist_bottom_face,dist_back_face])
                    dists[obj.id].append(np.min(prim_dists))
                else:
                    raise NotImplementedError

        return dists

                    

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
        return robot_state.state_after_action(user_action, self.ACTION_APPLY_TIME)
