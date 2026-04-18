import numpy as np

import tf_transformations as transmethods

def QuaternionDistance(quat1, quat2):
    """Computes the 'distance' between two quaternions

    Parameters
    ----------
    quat1 : tf.transformations.quaternion
        The first quaternion
    quat2 : tf.transformations.quaternion
        The second quaternion

    Returns
    -------
    float
        Angle (in radians) between quat1 and quat2

    """
    quat_between = transmethods.quaternion_multiply(  quat2, transmethods.quaternion_inverse(quat1) )
    return AngleFromQuaternionW(quat_between[-1])

def AngleFromQuaternionW(w):
    w = min(0.9999999, max(-0.999999, w))
    phi = 2.*np.arccos(w)
    return min(phi, 2.* np.pi - phi)

# Goals for prediction and assistance
# pose corresponds to the pose of the goal object
# target poses corresponds to all the grasp locations for this object

class Goal:
    """Goal poses associated with goal objects. One object can have multiple goal poses.

    Attributes
    ----------
    name : str
        Name of the goal object
    pose : numpy.ndarray
        Pose of the goal object
    pos : numpy.ndarray
        Position of the goal object
    target_poses : list of numpy.ndarrays, default=[]
        List of goal poses end effector should reach that are associated with object
    target_iks : list of joint configurations, default=[]
        List of joint configurations associated with each target pose (not implemented)
    target_quaternions : list of tf.transformations.quaternions
        List of goal quaternions end effector should reach that are assocaited with object
    overlay pose : numpy.ndarray or None, default=None
        Pose to visualize in rviz (not implemented)
    
    Methods
    -------
    compute_quaternions_from_target_poses()
        Gets the quaternion associated with each target pose
    at_goal(end_effector_trans)
        Computes whether the end effector is at the goal within some translational and rotational tolerances

    """
    def __init__(self, name, pose, target_poses = list(), target_iks = list(), overlay_pose = None):
        self.name = name
        self.pose = pose
        self.pos = pose[0:3,3]

        if not target_poses:
            target_poses.append(pose)

        #copy the targets
        self.target_poses = list(target_poses)
        self.target_iks = list(target_iks)

        self.compute_quaternions_from_target_poses()

        self.overlay_pose = overlay_pose or pose
        self.is_sequence = False

    def compute_quaternions_from_target_poses(self):
        """Gets the quaternion associated with each target pose

        """
        self.target_quaternions = [transmethods.quaternion_from_matrix(target_pose) for target_pose in self.target_poses]
    
    def at_goal(self, end_effector_trans):
        """Computes whether the end effector is at the 
        goal within some translational and rotational tolerances

        Parameters
        ----------
        end_effector_trans : numpy.ndarray
            End effector's transformation matrix

        Returns
        -------
        bool
            Whether the end effector is within some translational AND rotational tolerance of one of the target poses
            
        """
        for pose,quat in zip(self.target_poses, self.target_quaternions):
            pos_diff =  pose[0:3,3] - end_effector_trans[0:3,3]
            trans_dist = np.linalg.norm(pos_diff)
            #print(self.name)
            #print(trans_dist)

            quat_dist = QuaternionDistance(transmethods.quaternion_from_matrix(end_effector_trans), quat)

            #if (trans_dist < 0.01) and (quat_dist < np.pi/48):
            #  return True
            if (trans_dist < 0.001) and (quat_dist < np.pi/48.):
                return True
        # if none of the poses in target_poses returned, then we are not at goal
        return False

    def quat_dist_to_goal(self,end_effector_trans):
        quat_dists = []
        for quat in self.target_quaternions:
            quat_dist = QuaternionDistance(transmethods.quaternion_from_matrix(end_effector_trans), quat)
            quat_dists.append(quat_dist)
        quat_dists = np.array(quat_dists)
        return np.min(quat_dists)

    def at_orientation_goal(self,end_effector_trans):
        for quat in self.target_quaternions:
            quat_dist = QuaternionDistance(transmethods.quaternion_from_matrix(end_effector_trans), quat)
            if quat_dist < np.pi/24.:
                return True
        return False

    def at_position_goal(self,end_effector_trans):
        for pose in self.target_poses:
            pos_diff =  pose[0:3,3] - end_effector_trans[0:3,3]
            trans_dist = np.linalg.norm(pos_diff)
            if trans_dist < 0.001:
                return True
        return False

    def __str__(self):
        """String representation of goal object

        Returns
        -------
        str
            String that will be printed for this object
        
        """
        return_str = "Goal Name: " + self.name + "\n"
        return_str += "Goal Pose: {}".format(self.pose)

        return return_str
        
