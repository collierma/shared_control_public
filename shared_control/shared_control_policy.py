
import numpy as np

from teleop_tools import RobotState,Action
import copy
#from AssistancePolicy import *

from shared_control.arbitration import ArbAction
import tf_transformations as transmethods

def convert_assist_twist(auton_twist,mode_map):
    please = np.zeros(6)
    for m_map in mode_map:
        please += np.array(m_map)

    non_zero_idxs = np.nonzero(please)
    non_zero_idxs = non_zero_idxs[0].tolist()

    final_auton_twist = np.zeros(6)
    for idx in non_zero_idxs:
        final_auton_twist[idx] = auton_twist[idx]
    return final_auton_twist

def scale_assist_twist(auton_twist,ee_trans,max_probable_goal):
    at_pos_goal = max_probable_goal.at_position_goal(ee_trans)
    at_or_goal = max_probable_goal.at_orientation_goal(ee_trans)

    if at_pos_goal:
        auton_twist[:3] = np.zeros(3)
    if at_or_goal:
        auton_twist[3:] = np.zeros(3)

    return auton_twist




class DirectTeleopPolicy:
    assist_type = 'teleop'
    def __init__(self, dof_assistance,mode_mappings,*args, **kwargs):
        self.dof_assistance = dof_assistance
        self.mode_mappings = mode_mappings
        #self.assist_type = 'None'

    def get_action(self, robot_state, direct_action, goals, goal_distribution, twist_candidates):
        max_prob_goal_ind = np.argmax(goal_distribution)
        total_action_twist = np.zeros(6)

        # take the expected robot action over the candidates
        for goal_action, goal_prob in zip(twist_candidates, goal_distribution):
            total_action_twist += goal_prob * goal_action
        total_action_twist /= np.sum(goal_distribution)

        auton_twist = copy.deepcopy(total_action_twist)
        log_data = {
            'auton_twist_expectation': auton_twist,
            'auton_twist_max_prob': twist_candidates[max_prob_goal_ind],
            'auton_twist': twist_candidates[max_prob_goal_ind],
            'linear_alpha': 0.,
            'angular_alpha': 0.
        }
        return direct_action, log_data


class BlendPolicy:
    assist_type = 'blend'
    def __init__(self, dof_assistance, mode_mappings,*args, **kwargs):
        #self.assist_type = 'blend'
        # TODO: set from config?
        self.dof_assistance = dof_assistance
        self.mode_mappings = mode_mappings
        self.check_confidence = BlendPolicy.blend_confidence_function_prob_diff 

    def get_action(self, robot_state, direct_action, goals, goal_distribution, twist_candidates):
        max_prob_goal_ind = np.argmax(goal_distribution)
        total_action_twist = np.zeros(6)

        # take the expected robot action over the candidates
        for goal_action, goal_prob in zip(twist_candidates, goal_distribution):
            total_action_twist += goal_prob * goal_action
        total_action_twist /= np.sum(goal_distribution)
        
        goal_distribution_sorted = np.sort(goal_distribution)
        log_data = {
            'auton_twist_expectation': total_action_twist,
            'auton_twist_max_prob': twist_candidates[max_prob_goal_ind],
            'auton_twist': twist_candidates[max_prob_goal_ind],
            'linear_alpha': 1.0,
            'angular_alpha': 1.0,
            'max_probability': goal_distribution[max_prob_goal_ind],
            'confidence': goal_distribution_sorted[-1] - goal_distribution_sorted[-2]
        }

        #check if we meet the confidence criteria which dictates whether or not assistance is provided
        #use the one from ancas paper - euclidean distance and some threshhold
        #if blend_confidence_function_euclidean_distance(self.robot_state, self.goals[max_prob_goal_ind]):
        if self.check_confidence(robot_state, goals[max_prob_goal_ind], goal_distribution):
            if np.linalg.norm(direct_action.twist) < 1e-10:
                return ArbAction(twist=np.zeros(6),
                                finger_vel=direct_action.finger_vel,
                                switch_mode_to=direct_action.switch_mode_to,
                                assist_change=direct_action.assist_change), log_data
            else:
                if self.dof_assistance == "single_mode":
                    mode_idx = robot_state.mode
                    mode_map = self.mode_mappings[mode_idx]
                    final_auton_twist = convert_assist_twist(twist_candidates[max_prob_goal_ind],mode_map)
                    log_data['auton_twist'] = final_auton_twist
                    
                elif self.dof_assistance == "trans_rot":
                    if np.linalg.norm(direct_action.twist[:3]) >= 1e-10:
                        auton_twist = twist_candidates[max_prob_goal_ind]
                        final_auton_twist = np.zeros(6)
                        final_auton_twist[:3] = auton_twist[:3]
                        log_data['auton_twist'] = final_auton_twist
                    else:
                        auton_twist = twist_candidates[max_prob_goal_ind]
                        final_auton_twist = np.zeros(6)
                        final_auton_twist[3:] = auton_twist[3:]
                        log_data['auton_twist'] = final_auton_twist
                elif self.dof_assistance == "full_dof":
                    final_auton_twist = twist_candidates[max_prob_goal_ind]
                    log_data['auton_twist'] = final_auton_twist

                return ArbAction(twist=final_auton_twist,
                                finger_vel=direct_action.finger_vel,
                                switch_mode_to=direct_action.switch_mode_to,
                                assist_change=direct_action.assist_change,
                                close_gripper=direct_action.close_gripper), log_data

        else:
            #if we don't meet confidence function, use direct teleop
            log_data['linear_alpha'] = 0.0
            log_data['angular_alpha'] = 0.0
            return direct_action, log_data

    @staticmethod
    def blend_confidence_function_prob_diff(robot_state, goal, goal_distribution, prob_diff_required=0.4):
        if len(goal_distribution) <= 1:
            return True

        goal_distribution_sorted = np.sort(goal_distribution)
        return goal_distribution_sorted[-1] - goal_distribution_sorted[-2] > prob_diff_required

    @staticmethod
    def blend_confidence_function_euclidean_distance(robot_state, goal, goal_distribution, distance_thresh=0.10):
        manip_pos = robot_state.get_pos()
        goal_poses = goal.target_poses
        goal_pose_distances = [np.linalg.norm(manip_pos - pose[0:3,3]) for pose in goal_poses]
        dist_to_nearest_goal = np.min(goal_pose_distances)
        return dist_to_nearest_goal < distance_thresh


class HindsightOptSharedAutonPolicy:
    """HARP Lab legacy code for Shervin's shared control approach. (He computes an expectation over all goals to get the autonomous command)

    Attributes
    ----------
    assist_type : str
        Name of the assistance type
    transition_function : callable
        A callable that takes the autonomous command and the direct command as paramters

    Methods
    -------
    get_action(robot_state,direct_action,goals,goal_distribution,twist_candidates)
        Combines the user and autonomous commands and returns the resulting command

    """
    assist_type = 'hindsight_opt_shared_auton'
    def __init__(self, dof_assistance, mode_mappings,*args, **kwargs):
        #self.assist_type = 'hindsight_opt_shared_auton'
        #self.transition_function = transition_function
        self.dof_assistance = dof_assistance
        self.mode_mappings = mode_mappings

    def get_action(self, robot_state, direct_action, goals, goal_distribution, twist_candidates):
        """Combines the user and autonomous commands and returns the resulting command
        
        Parameters
        ----------
        robot_state : RobotState
            RobotState defined in robot_state.py in quartet_teleop pkg
        direct_action : Action
            Action defined in robot_state.py in quartet_teleop
        goals : list of Goal object
            List of goals. Each element of the list is a Goal object as defined in shared control pkg
        goal_distribution : np.array
            Array of probabilities associated with each goal.
        twist_candidates : list of numpy arrays
            List of twist arrays for each goal.

        Returns
        -------
        Action
            Action object defined in robot_state.py in quartet_teleop pkg

        """
        #TODO how do we handle mode switch vs. not?
        max_prob_goal_ind = np.argmax(goal_distribution)
        total_action_twist = np.zeros(6)

        # take the expected robot action over the candidates
        for goal_action, goal_prob in zip(twist_candidates, goal_distribution):
            total_action_twist += goal_prob * goal_action
        total_action_twist /= np.sum(goal_distribution)

        auton_twist = copy.deepcopy(total_action_twist)

        log_data = {
            'auton_twist_expectation': auton_twist,
            'auton_twist_max_prob': twist_candidates[max_prob_goal_ind],
            'auton_twist': auton_twist,
            'linear_alpha': 0.5,
            'angular_alpha': 0.5,
            'auton_twist': auton_twist
        }
        """
        at_any_goals = [goal.at_goal(robot_state.ee_trans) for goal in goals]
        at_any_goals = [goals[max_prob_goal_ind].at_goal(robot_state.ee_trans)]

        # We only want to scale the auton twist if we're not at the goal
        if not any(at_any_goals):
            if np.linalg.norm(auton_twist[:3]) <= 0.00000001:
                auton_twist[:3] = np.zeros(3)
            else:
                auton_twist[:3] = np.linalg.norm(direct_action.twist[:3])*auton_twist[:3]/np.linalg.norm(auton_twist[:3])
            if np.linalg.norm(auton_twist[3:]) <= 0.00000001:
                auton_twist[3:] = np.zeros(3)
            else:
                auton_twist[3:] = np.linalg.norm(direct_action.twist[3:])*auton_twist[3:]/np.linalg.norm(auton_twist[3:])
        """
        if self.dof_assistance == "single_mode":
            mode_idx = robot_state.mode
            mode_map = self.mode_mappings[mode_idx]
            final_auton_twist = convert_assist_twist(auton_twist,mode_map)
            
        elif self.dof_assistance == "trans_rot":
            if np.linalg.norm(direct_action.twist[:3]) >= 1e-10:
                final_auton_twist = np.zeros(6)
                final_auton_twist[:3] = auton_twist[:3]
            else:
                final_auton_twist = np.zeros(6)
                final_auton_twist[3:] = auton_twist[3:]
        elif self.dof_assistance == "full_dof":
            final_auton_twist = auton_twist
        log_data['auton_twist'] = final_auton_twist

        to_ret_twist = final_auton_twist + direct_action.twist  # a + u from paper

        if np.linalg.norm(direct_action.twist) < 1e-10:
            to_ret_twist = np.zeros(6)
        
        return ArbAction(twist=to_ret_twist,
                    finger_vel=direct_action.finger_vel,
                    switch_mode_to=direct_action.switch_mode_to,
                    assist_change=direct_action.assist_change,
                    close_gripper=direct_action.close_gripper), log_data

class AdjustableAutonPolicy:
    """HARP Lab legacy code for Adjustable Shared Control

    Attributes
    ----------
    assist_type : str
        Name of the assistance type

    Methods
    -------
    get_action(robot_state, direct_action,goals,goal_distribution,twist_candidates)
        Combines the user and autonomous commands and returns the resulting command
    calculate_alpha(conf,thetas)
        Calculates the alpha value for the given confidence and thetas
    calculate_confidence_dist(robot_state,goal,distance_thresh=0.20)
        Calculate confidence value based on distance to goals
    calculate_confidence(goal_distribution)
        Calculate confidence metric based on goal probability distribution from goal predictor

    """
    assist_type = 'adjustable_auton'
    def __init__(self,dof_assistance,mode_mappings,*args,**kwargs):
        #self.assist_type = 'adjustable_auton'
        self.dof_assistance = dof_assistance
        self.mode_mappings = mode_mappings
        

    def get_action(self,robot_state,direct_action,goals,goal_distribution,twist_candidates):
        """Combines the user and autonomous commands and returns the resulting command

        Parameters
        ----------
        robot_state : ArbRobotState
            ArbRobotState defined in new_new_arb_input_mapper.py in shared control pkg
        direct_action : ArbAction
            ArbAction defined in new_new_arb_input_mapper.py in shared control
        goals : list of Goal object
            List of goals. Each element of the list is a Goal object as defined in shared control pkg
        goal_distribution : np.array
            Array of probabilities associated with each goal.
        twist_candidates : list of numpy arrays
            List of twist arrays for each goal.

        Returns
        -------
        ArbAction
            ArbAction object defined in new_arb_input_mapper.py in shared control pkg

        """
        arb_params = copy.deepcopy(robot_state.assist_state)
        max_prob_goal_ind = np.argmax(goal_distribution)
        conf = self.calculate_confidence(goal_distribution)

        alpha = self.calculate_alpha(conf,arb_params)

        total_action_twist = np.zeros(6)

        # take the expected robot action over the candidates
        for goal_action, goal_prob in zip(twist_candidates, goal_distribution):
            total_action_twist += goal_prob * goal_action
        total_action_twist /= np.sum(goal_distribution)

        auton_twist = copy.deepcopy(total_action_twist)

        #auton_twist = twist_candidates[max_prob_goal_ind]

        # TODO: check magnitudes of twist against robot linear and angular twist limits and rescale if necessary
        if np.linalg.norm(direct_action.twist) < 1e-10:
            to_ret_twist = np.zeros(6)
            final_auton_twist = auton_twist
        else:
            # We only want to scale the auton twist if we're not at the goal
            auton_twist = scale_assist_twist(auton_twist,robot_state.ee_trans,goals[max_prob_goal_ind])

            if np.linalg.norm(auton_twist[:3]) <= 0.00000001:
                auton_twist[:3] = np.zeros(3)
            else:
                auton_twist[:3] = np.linalg.norm(direct_action.twist[:3])*auton_twist[:3]/np.linalg.norm(auton_twist[:3])
            if np.linalg.norm(auton_twist[3:]) <= 0.00000001:
                auton_twist[3:] = np.zeros(3)
            else:
                auton_twist[3:] = np.linalg.norm(direct_action.twist[3:])*auton_twist[3:]/np.linalg.norm(auton_twist[3:])
            #print(conf)
            #print(alpha)
            #print('-----------')
            if self.dof_assistance == "single_mode":
                mode_idx = robot_state.mode
                mode_map = self.mode_mappings[mode_idx]
                final_auton_twist = convert_assist_twist(auton_twist,mode_map)
                
            elif self.dof_assistance == "trans_rot":
                if np.linalg.norm(direct_action.twist[:3]) >= 1e-10:
                    final_auton_twist = np.zeros(6)
                    final_auton_twist[:3] = auton_twist[:3]
                else:
                    final_auton_twist = np.zeros(6)
                    final_auton_twist[3:] = auton_twist[3:]
            elif self.dof_assistance == "full_dof":
                final_auton_twist = auton_twist

            to_ret_twist = alpha*final_auton_twist + (1. - alpha)*direct_action.twist
            #to_ret_twist = final_auton_twist + direct_action.twist
        """
        print('-------------------')
        print('direct_twist')
        print(direct_action.twist)
        print('auton_twist')
        print(auton_twist)
        print('combined')
        print(to_ret_twist)
        print('alpha')
        print(alpha)
        print('conf')
        print(goal_distribution)
        print('--------------------')
        """

        log_data = {
            'auton_twist_expectation': total_action_twist,
            'auton_twist_max_prob': twist_candidates[max_prob_goal_ind],
            'auton_twist': final_auton_twist,
            'confidence': conf,
            'alpha': alpha
        }

        return ArbAction(twist=to_ret_twist,
                         finger_vel=direct_action.finger_vel,
                         switch_mode_to=direct_action.switch_mode_to,
                         assist_change=direct_action.assist_change,
                         close_gripper=direct_action.close_gripper), log_data
    

    def calculate_alpha(self,conf,arb_params):
        """Calculates the alpha value for the given confidence and thetas

        Parameters
        ----------
        conf : float
            Confidence metric
        thetas : np.array
            Array of arbitration parameters

        Returns
        -------
        float
            Alpha value. Should be between 0 and 1

        """

        if conf >= float(arb_params.conf_max/100.):
            alpha = float(arb_params.alpha_max/100.)
        elif conf <= float(arb_params.conf_min/100.):
            alpha = float(arb_params.alpha_min/100.)
        else:
            # Between thetas[0] and thetas[1] is a line
            # Use point slope formula. Points are (thetas[0],thetas[2]) and (thetas[1],thetas[3])
            slope = (float(arb_params.alpha_min/100.)- float(arb_params.alpha_max/100.))/(float(arb_params.conf_min/100.) - float(arb_params.conf_max/100.))
            alpha = slope*(conf - float(arb_params.conf_min/100.)) + float(arb_params.alpha_min/100.)
        return alpha


    def calculate_confidence_dist(self,robot_state, goal, distance_thresh=0.20):
        """Calculate confidence value based on distance to goals

        Parameters
        ----------
        robot_state : ArbRobotState
            ArbRobotState defined in new_arb_input_mapper.py in shared control pkg
        goal : Goal
            Goal defined in goal.py in shared contro pkg
        distance_thresh : float, default=0.20
            Distance threshold to apply

        Returns
        -------
        float
            Confidence metric. Should be value between 0 and 1

        """
        manip_pos = robot_state.get_pos()
        goal_poses = goal.target_poses
        goal_pose_distances = [np.linalg.norm(manip_pos - pose[0:3,3]) for pose in goal_poses]
        dist_to_nearest_goal = np.min(goal_pose_distances)
        if dist_to_nearest_goal < distance_thresh:
            conf = 1. - dist_to_nearest_goal/distance_thresh
        else:
            conf = 0.
        return conf


    def calculate_confidence(self,goal_distribution):
        """Calculate confidence metric based on goal probability distribution from goal predictor

        Parameters
        ----------
        goal_distribution : np.array
            Array of probabilities associated with each goal

        Returns
        -------
        float
            Confidence metric. Should be value between 0 and 1

        """
        goal_distro = copy.deepcopy(goal_distribution)

        if len(goal_distro) <= 1:
            return 1.0
        goal_distro_sorted = np.sort(goal_distro)
        return goal_distro_sorted[-1] - goal_distro_sorted[-2]


class StaticAutonPolicy:
    assist_type = 'flat_alpha'
    def __init__(self,dof_assistance,mode_mappings,*args,**kwargs):
        self.dof_assistance = dof_assistance
        self.mode_mappings = mode_mappings

    def get_action(self,robot_state,direct_action,goals,goal_distribution,twist_candidates):

        arb_params = copy.deepcopy(robot_state.assist_state)
        max_prob_goal_ind = np.argmax(goal_distribution)

        total_action_twist = np.zeros(6)

        # take the expected robot action over the candidates
        for goal_action, goal_prob in zip(twist_candidates, goal_distribution):
            total_action_twist += goal_prob * goal_action
        total_action_twist /= np.sum(goal_distribution)

        auton_twist = copy.deepcopy(total_action_twist)
        
        auton_twist = scale_assist_twist(auton_twist,robot_state.ee_trans,goals[max_prob_goal_ind])

        if np.linalg.norm(auton_twist[:3]) <= 0.00000001:
            auton_twist[:3] = np.zeros(3)
        else:
            auton_twist[:3] = np.linalg.norm(direct_action.twist[:3])*auton_twist[:3]/np.linalg.norm(auton_twist[:3])
        if np.linalg.norm(auton_twist[3:]) <= 0.00000001:
            auton_twist[3:] = np.zeros(3)
        else:
            auton_twist[3:] = np.linalg.norm(direct_action.twist[3:])*auton_twist[3:]/np.linalg.norm(auton_twist[3:])
        
        if self.dof_assistance == "single_mode":
            mode_idx = robot_state.mode
            mode_map = self.mode_mappings[mode_idx]
            final_auton_twist = convert_assist_twist(auton_twist,mode_map)
            
        elif self.dof_assistance == "trans_rot":
            if np.linalg.norm(direct_action.twist[:3]) >= 1e-10:
                final_auton_twist = np.zeros(6)
                final_auton_twist[:3] = auton_twist[:3]
            else:
                final_auton_twist = np.zeros(6)
                final_auton_twist[3:] = auton_twist[3:]
        elif self.dof_assistance == "full_dof":
            final_auton_twist = auton_twist

        alpha = float(arb_params.alpha_max)/100.
        to_ret_twist = alpha*final_auton_twist + (1. - alpha)*direct_action.twist

        log_data = {
            'auton_twist_expectation': total_action_twist,
            'auton_twist_max_prob': twist_candidates[max_prob_goal_ind],
            'auton_twist': final_auton_twist,
            'alpha': alpha
        }

        return ArbAction(twist=to_ret_twist,
                         finger_vel=direct_action.finger_vel,
                         switch_mode_to=direct_action.switch_mode_to,
                         assist_change=direct_action.assist_change,
                         close_gripper=direct_action.close_gripper), log_data

class DisagreementSharedAutonPolicy:
    """Shared Auton Policy for disagreement shared control. The arbitration parameter alpha
        is computed as a function of the disagreement between the user's command and the auton
        command. Maggie Collier wrote this class
    
    Attributes
    ----------
    assist_type : str
        The type of assistance

    Methods
    -------
    get_action(robot_state,direct_action,goals,goal_distribution,twist_candidates)
        Combines the user and autonomous commands and returns the resulting command
    calculate_alphas(lin_sub_opt,ang_sub_opt)
        Calculates the linear and angular alphas using the provided suboptimality scores
    calculate_sub_opt(auton_twist,direct_twist,robot_state)
        Calculates the linear and angular suboptimality scores

    """
    assist_type = 'adjustable_disagree_auton'
    def __init__(self,dof_assistance,mode_mappings,*args,**kwargs):
        self.dof_assistance = dof_assistance
        self.mode_mappings = mode_mappings

    def get_action(self,robot_state,direct_action,goals,goal_distribution,twist_candidates):
        """Combines the user and autonomous commands and returns the resulting command

        Parameters
        ----------
        robot_state : ArbRobotState
            ArbRobotState defined in new_arb_input_mapper.py in shared control pkg
        direct_action : ArbAction
            ArbAction defined in new_arb_input_mapper.py in shared control
        goals : list of Goal object
            List of goals. Each element of the list is a Goal object as defined in shared control pkg
        goal_distribution : np.array
            Array of probabilities associated with each goal. (This isn't necessary for this class. It's included for consistency with other classes in this file.)
        twist_candidates : list of numpy arrays
            List of twist arrays for each goal.

        Returns
        -------
        ArbAction
            ArbAction object defined in new_arb_input_mapper.py in shared control pkg

        """
        arb_params = copy.deepcopy(robot_state.assist_state)
        max_prob_goal_ind = np.argmax(goal_distribution)

        auton_twist = twist_candidates[max_prob_goal_ind]
        lin_sub_opt,ang_sub_opt = self.calculate_sub_opt(auton_twist,direct_action.twist,robot_state)
        lin_alpha,ang_alpha = self.calculate_alphas(lin_sub_opt,ang_sub_opt,arb_params)

        # TODO: check magnitudes of twist against robot linear and angular twist limits and rescale if necessary
        if np.linalg.norm(direct_action.twist) < 1e-10:
            to_ret_twist = np.zeros(6)
        else:
            at_any_goals = [goal.at_goal(robot_state.ee_trans) for goal in goals]

            # We only want to scale the auton twist if we're not at the goal
            if not any(at_any_goals):
                if np.linalg.norm(auton_twist[:3]) <= 0.00000001:
                    auton_twist[:3] = np.zeros(3)
                else:
                    auton_twist[:3] = np.linalg.norm(direct_action.twist[:3])*auton_twist[:3]/np.linalg.norm(auton_twist[:3])
                if np.linalg.norm(auton_twist[3:]) <= 0.00000001:
                    auton_twist[3:] = np.zeros(3)
                else:
                    auton_twist[3:] = np.linalg.norm(direct_action.twist[3:])*auton_twist[3:]/np.linalg.norm(auton_twist[3:])
            #print(conf)
            #print(alpha)
            #print('-----------')
            to_ret_twist = np.zeros(6)
            if self.dof_assistance == "single_mode":
                mode_idx = robot_state.mode
                mode_map = self.mode_mappings[mode_idx]
                final_auton_twist = convert_assist_twist(auton_twist,mode_map)
                
            elif self.dof_assistance == "trans_rot":
                if np.linalg.norm(direct_action.twist[:3]) >= 1e-10:
                    final_auton_twist = np.zeros(6)
                    final_auton_twist[:3] = auton_twist[:3]
                else:
                    final_auton_twist = np.zeros(6)
                    final_auton_twist[3:] = auton_twist[3:]
            elif self.dof_assistance == "full_dof":
                final_auton_twist = auton_twist
            lin_ret_twist = lin_alpha*final_auton_twist[:3] + (1. - lin_alpha)*direct_action.twist[:3]
            ang_ret_twist = ang_alpha*final_auton_twist[3:] + (1. - ang_alpha)*direct_action.twist[3:]
            to_ret_twist[:3] = lin_ret_twist
            to_ret_twist[3:] = ang_ret_twist
            
            print('----------')
            print('direct_twist')
            print(direct_action.twist)
            print('auton_twist')
            print(auton_twist)
            print('executed_twist')
            print(to_ret_twist)
            print('alpha')
            if np.linalg.norm(direct_action.twist[:3]) <= 0.00000001:
                print(ang_alpha)
            else:
                print(lin_alpha)

            print('----------')
            

        log_data = {
            'auton_twist': final_auton_twist,
            'theta': arb_params,
            'lin_sub_opt': lin_sub_opt,
            'ang_sub_opt': ang_sub_opt,
            'lin_alpha': lin_alpha,
            'ang_alpha': ang_alpha
        }

        return ArbAction(twist=to_ret_twist,
                         finger_vel=direct_action.finger_vel,
                         switch_mode_to=direct_action.switch_mode_to,
                         assist_change=direct_action.assist_change,
                         close_gripper=direct_action.close_gripper), log_data


    def calculate_alphas(self,lin_sub_opt,ang_sub_opt,arb_params):
        """Calculates the linear and angular alphas using the provided suboptimality scores

        Parameters
        ----------
        lin_sub_opt : float
            The suboptimality score for the translational components
        ang_sub_opt : float
            The suboptimatlity score for the rotational components
        thetas : np.array
            An array of theta parameters. Theta[0] is the minimum suboptimality at which to start reducing assistance.
            Theta[1] is the maximum suboptimality at which to stop reducing alpha. Theta[2] is the maximum alpha.
            Theta[3] is the minimum alpha

        Returns
        -------
        float,float
            The alpha values for the translational and rotational components. They should both be values between 0 and 1

        """
        # LINEAR CALCULATIONS
        if lin_sub_opt >= float(arb_params.conf_max/100.):
            lin_alpha = float(arb_params.alpha_max/100.)
        elif lin_sub_opt <= float(arb_params.conf_min/100.):
            lin_alpha = float(arb_params.alpha_min/100.)
        else:
            # Between thetas[0] and thetas[1] is a line
            # Use point slope formula. Points are (thetas[0],thetas[2]) and (thetas[1],thetas[3])
            slope = (float(arb_params.alpha_min/100.)- float(arb_params.alpha_max/100.))/(float(arb_params.conf_min/100.) - float(arb_params.conf_max/100.))
            lin_alpha = slope*(lin_sub_opt - float(arb_params.conf_min/100.)) + float(arb_params.alpha_min/100.)

        # ANGULAR CALCULATIONS
        if ang_sub_opt >= float(arb_params.conf_max/100.):
            ang_alpha = float(arb_params.alpha_max/100.)
        elif ang_sub_opt <= float(arb_params.conf_min/100.):
            ang_alpha = float(arb_params.alpha_min/100.)
        else:
            # Between thetas[0] and thetas[1] is a line
            # Use point slope formula. Points are (thetas[0],thetas[2]) and (thetas[1],thetas[3])
            slope = (float(arb_params.alpha_min/100.)- float(arb_params.alpha_max/100.))/(float(arb_params.conf_min/100.) - float(arb_params.conf_max/100.))
            ang_alpha = slope*(ang_sub_opt - float(arb_params.conf_min/100.)) + float(arb_params.alpha_min/100.)

        return lin_alpha,ang_alpha


    def calculate_sub_opt(self,auton_twist,direct_twist,robot_state):
        """Calculates the linear and angular suboptimality scores

        Parameters
        ----------
        auton_twist : np.array
            The twist computed by the autonomous policy
        direct_twist : np.array
            The twist provided by the user
        robot_state : ArbRobotState
            ArbRobotState defined in new_arb_input_mapper.py in shared control pkg

        Returns
        -------
        float, float
            The suboptimality scores for translations and rotations. These values should be between 0 and 1

        """
        transform = copy.deepcopy(robot_state.ee_trans)

        # AUTONMOUS COMMAND CACULATIONS
        unit_auton_twist = np.zeros(6)
        if np.linalg.norm(auton_twist[:3]) <= 0.00000001:
            lin_unit_auton_twist = np.zeros(3)
        else:
            lin_unit_auton_twist = auton_twist[:3]/np.linalg.norm(auton_twist[:3])
        if np.linalg.norm(auton_twist[3:]) <= 0.00000001:
            #ang_unit_auton_twist = np.zeros(3)
            angle = 0.
            axis = np.zeros(3)
            transform[0:3,0:3] = np.dot(transmethods.rotation_matrix(angle, axis), transform)[0:3,0:3]
            q_auton = transmethods.quaternion_from_matrix(transform)
        else:
            # First we need to apply the twist to the current ee pose to get a resulting quaternion
            time = 1.
            
            angular_velocity = auton_twist[3:]
            angular_velocity_norm = np.linalg.norm(angular_velocity)
            angle = time*angular_velocity_norm
            axis = angular_velocity/angular_velocity_norm
           
            transform[0:3,0:3] = np.dot(transmethods.rotation_matrix(angle, axis), transform)[0:3,0:3]
            #print(transform)
            q_auton = transmethods.quaternion_from_matrix(transform)

        unit_auton_twist[:3] = lin_unit_auton_twist


        # DIRECT COMMAND CALCULATIONS
        unit_direct_twist = np.zeros(6)
        if np.linalg.norm(direct_twist[:3]) <= 0.00000001:
            lin_unit_direct_twist = np.zeros(3)
        else:
            lin_unit_direct_twist = direct_twist[:3]/np.linalg.norm(direct_twist[:3])
        if np.linalg.norm(direct_twist[3:]) <= 0.00000001:
            angle = 0.
            axis = np.zeros(3)
            transform[0:3,0:3] = np.dot(transmethods.rotation_matrix(angle, axis), transform)[0:3,0:3]
            q_direct = transmethods.quaternion_from_matrix(transform)
        else:
            # First we need to apply the twist to get a resulting quaternion
            time = 1.
            
            angular_velocity = direct_twist[3:]
            angular_velocity_norm = np.linalg.norm(angular_velocity)
            angle = time*angular_velocity_norm
            axis = angular_velocity/angular_velocity_norm
           
            transform[0:3,0:3] = np.dot(transmethods.rotation_matrix(angle, axis), transform)[0:3,0:3]
            q_direct = transmethods.quaternion_from_matrix(transform)
        unit_direct_twist[:3] = lin_unit_direct_twist
        
        # Here we compute the linear suboptimality score (normalized)
        lin_diff = unit_auton_twist[:3] - unit_direct_twist[:3]
        lin_sub_opt = np.linalg.norm(lin_diff)/np.sqrt(2.)


        # Here we compute the angular suboptimality score (normalized)
        # First compute the difference between two quaternions
        quat_between = transmethods.quaternion_multiply(  q_direct, transmethods.quaternion_inverse(q_auton) )
        # To get the resulting angle right
        w = min(0.9999999, max(-0.999999, quat_between[-1]))
        phi = 2.*np.arccos(w)
        angle_between = min(phi, 2.* np.pi - phi)

        # I got the denominator via experimentation. In theory, you should be able to compute the denom by using the max angular velocity of the end effector
        ang_sub_opt = np.abs(angle_between)/0.43635

        return lin_sub_opt, ang_sub_opt



class MultiGoalDisagreementSharedAutonPolicy:
    """Shared Auton Policy for disagreement shared control. The arbitration parameter alpha
        is computed as a function of the disagreement between the user's command and the auton
        command. Maggie Collier wrote this class
    
    Attributes
    ----------
    assist_type : str
        The type of assistance

    Methods
    -------
    get_action(robot_state,direct_action,goals,goal_distribution,twist_candidates)
        Combines the user and autonomous commands and returns the resulting command
    calculate_alphas(lin_sub_opt,ang_sub_opt)
        Calculates the linear and angular alphas using the provided suboptimality scores
    calculate_sub_opt(auton_twist,direct_twist,robot_state)
        Calculates the linear and angular suboptimality scores

    """
    assist_type = 'adjustable_disagree_auton_multi_goal'
    def __init__(self,dof_assistance,mode_mappings,*args,**kwargs):
        self.dof_assistance = dof_assistance
        self.mode_mappings = mode_mappings
        #self.assist_type = 'adjustable_disagree_auton_multi_goal'
        

    def get_action(self,robot_state,direct_action,goals,goal_distribution,twist_candidates):
        """Combines the user and autonomous commands and returns the resulting command

        Parameters
        ----------
        robot_state : ArbRobotState
            ArbRobotState defined in new_arb_input_mapper.py in shared control pkg
        direct_action : ArbAction
            ArbAction defined in new_arb_input_mapper.py in shared control
        goals : list of Goal object
            List of goals. Each element of the list is a Goal object as defined in shared control pkg
        goal_distribution : np.array
            Array of probabilities associated with each goal. (This isn't necessary for this class. It's included for consistency with other classes in this file.)
        twist_candidates : list of numpy arrays
            List of twist arrays for each goal.

        Returns
        -------
        ArbAction
            ArbAction object defined in new_arb_input_mapper.py in shared control pkg

        """
        arb_params = copy.deepcopy(robot_state.assist_state)

        #TODO how do we handle mode switch vs. not?
        total_auton_twist = np.zeros(6)
        # These next 3 lines are what make this multi-goal shared control
        # take the expected robot action over the candidates
        for goal_action, goal_prob in zip(twist_candidates, goal_distribution):
            total_auton_twist += goal_prob * goal_action
        total_auton_twist /= np.sum(goal_distribution)

        #max_prob_goal_ind = np.argmax(goal_distribution)

        #auton_twist = twist_candidates[max_prob_goal_ind]
        auton_twist = copy.deepcopy(total_auton_twist)



        lin_sub_opt,ang_sub_opt = self.calculate_sub_opt(auton_twist,direct_action.twist,robot_state)
        lin_alpha,ang_alpha = self.calculate_alphas(lin_sub_opt,ang_sub_opt,arb_params)

        # TODO: check magnitudes of twist against robot linear and angular twist limits and rescale if necessary
        if np.linalg.norm(direct_action.twist) < 1e-10:
            to_ret_twist = np.zeros(6)
        else:
            at_any_goals = [goal.at_goal(robot_state.ee_trans) for goal in goals]

            # We only want to scale the auton twist if we're not at the goal
            if not any(at_any_goals):
                if np.linalg.norm(auton_twist[:3]) <= 0.00000001:
                    auton_twist[:3] = np.zeros(3)
                else:
                    auton_twist[:3] = np.linalg.norm(direct_action.twist[:3])*auton_twist[:3]/np.linalg.norm(auton_twist[:3])
                if np.linalg.norm(auton_twist[3:]) <= 0.00000001:
                    auton_twist[3:] = np.zeros(3)
                else:
                    auton_twist[3:] = np.linalg.norm(direct_action.twist[3:])*auton_twist[3:]/np.linalg.norm(auton_twist[3:])
            #print(conf)
            #print(alpha)
            #print('-----------')
            if self.dof_assistance == "single_mode":
                mode_idx = robot_state.mode
                mode_map = self.mode_mappings[mode_idx]
                final_auton_twist = convert_assist_twist(auton_twist,mode_map)
                
            elif self.dof_assistance == "trans_rot":
                if np.linalg.norm(direct_action.twist[:3]) >= 1e-10:
                    final_auton_twist = np.zeros(6)
                    final_auton_twist[:3] = auton_twist[:3]
                else:
                    final_auton_twist = np.zeros(6)
                    final_auton_twist[3:] = auton_twist[3:]
            elif self.dof_assistance == "full_dof":
                final_auton_twist = aauton_twist

            to_ret_twist = np.zeros(6)
            lin_ret_twist = lin_alpha*final_auton_twist[:3] + (1. - lin_alpha)*direct_action.twist[:3]
            ang_ret_twist = ang_alpha*final_auton_twist[3:] + (1. - ang_alpha)*direct_action.twist[3:]
            to_ret_twist[:3] = lin_ret_twist
            to_ret_twist[3:] = ang_ret_twist
            

        log_data = {
            'auton_twist_expectation': total_auton_twist,
            'auton_twist_max_prob': twist_candidates[max_prob_goal_ind],
            'auton_twist': final_auton_twist,
            'lin_sub_opt': lin_sub_opt,
            'ang_sub_opt': ang_sub_opt,
            'linear_alpha': lin_alpha,
            'angular_alpha': ang_alpha
        }

        return ArbAction(twist=to_ret_twist,
                         finger_vel=direct_action.finger_vel,
                         switch_mode_to=direct_action.switch_mode_to,
                         assist_change=direct_action.assist_change,
                         close_gripper=direct_action.close_gripper), log_data


    def calculate_alphas(self,lin_sub_opt,ang_sub_opt,arb_params):
        """Calculates the linear and angular alphas using the provided suboptimality scores

        Parameters
        ----------
        lin_sub_opt : float
            The suboptimality score for the translational components
        ang_sub_opt : float
            The suboptimatlity score for the rotational components
        thetas : np.array
            An array of theta parameters. Theta[0] is the minimum suboptimality at which to start reducing assistance.
            Theta[1] is the maximum suboptimality at which to stop reducing alpha. Theta[2] is the maximum alpha.
            Theta[3] is the minimum alpha

        Returns
        -------
        float,float
            The alpha values for the translational and rotational components. They should both be values between 0 and 1

        """
        # LINEAR CALCULATIONS
        if lin_sub_opt >= float(arb_params.conf_max/100.):
            lin_alpha = float(arb_params.alpha_max/100.)
        elif lin_sub_opt <= float(arb_params.conf_min/100.):
            lin_alpha = float(arb_params.alpha_min/100.)
        else:
            # Between thetas[0] and thetas[1] is a line
            # Use point slope formula. Points are (thetas[0],thetas[2]) and (thetas[1],thetas[3])
            slope = (float(arb_params.alpha_min/100.)- float(arb_params.alpha_max/100.))/(float(arb_params.conf_min/100.) - float(arb_params.conf_max/100.))
            lin_alpha = slope*(lin_sub_opt - float(arb_params.conf_min/100.)) + float(arb_params.alpha_min/100.)

        # ANGULAR CALCULATIONS
        if ang_sub_opt >= float(arb_params.conf_max/100.):
            ang_alpha = float(arb_params.alpha_max/100.)
        elif ang_sub_opt <= float(arb_params.conf_min/100.):
            ang_alpha = float(arb_params.alpha_min/100.)
        else:
            # Between thetas[0] and thetas[1] is a line
            # Use point slope formula. Points are (thetas[0],thetas[2]) and (thetas[1],thetas[3])
            slope = (float(arb_params.alpha_min/100.)- float(arb_params.alpha_max/100.))/(float(arb_params.conf_min/100.) - float(arb_params.conf_max/100.))
            ang_alpha = slope*(ang_sub_opt - float(arb_params.conf_min/100.)) + float(arb_params.alpha_min/100.)

        return lin_alpha,ang_alpha


    def calculate_sub_opt(self,auton_twist,direct_twist,robot_state):
        """Calculates the linear and angular suboptimality scores

        Parameters
        ----------
        auton_twist : np.array
            The twist computed by the autonomous policy
        direct_twist : np.array
            The twist provided by the user
        robot_state : ArbRobotState
            ArbRobotState defined in new_arb_input_mapper.py in shared control pkg

        Returns
        -------
        float, float
            The suboptimality scores for translations and rotations. These values should be between 0 and 1

        """
        transform = copy.deepcopy(robot_state.ee_trans)

        # AUTONMOUS COMMAND CACULATIONS
        unit_auton_twist = np.zeros(6)
        if np.linalg.norm(auton_twist[:3]) <= 0.00000001:
            lin_unit_auton_twist = np.zeros(3)
        else:
            lin_unit_auton_twist = auton_twist[:3]/np.linalg.norm(auton_twist[:3])
        if np.linalg.norm(auton_twist[3:]) <= 0.00000001:
            #ang_unit_auton_twist = np.zeros(3)
            angle = 0.
            axis = np.zeros(3)
            transform[0:3,0:3] = np.dot(transmethods.rotation_matrix(angle, axis), transform)[0:3,0:3]
            q_auton = transmethods.quaternion_from_matrix(transform)
        else:
            # First we need to apply the twist to the current ee pose to get a resulting quaternion
            time = 1.
            
            angular_velocity = auton_twist[3:]
            angular_velocity_norm = np.linalg.norm(angular_velocity)
            angle = time*angular_velocity_norm
            axis = angular_velocity/angular_velocity_norm
           
            transform[0:3,0:3] = np.dot(transmethods.rotation_matrix(angle, axis), transform)[0:3,0:3]
            #print(transform)
            q_auton = transmethods.quaternion_from_matrix(transform)

        unit_auton_twist[:3] = lin_unit_auton_twist


        # DIRECT COMMAND CALCULATIONS
        unit_direct_twist = np.zeros(6)
        if np.linalg.norm(direct_twist[:3]) <= 0.00000001:
            lin_unit_direct_twist = np.zeros(3)
        else:
            lin_unit_direct_twist = direct_twist[:3]/np.linalg.norm(direct_twist[:3])
        if np.linalg.norm(direct_twist[3:]) <= 0.00000001:
            angle = 0.
            axis = np.zeros(3)
            transform[0:3,0:3] = np.dot(transmethods.rotation_matrix(angle, axis), transform)[0:3,0:3]
            q_direct = transmethods.quaternion_from_matrix(transform)
        else:
            # First we need to apply the twist to get a resulting quaternion
            time = 1.
            
            angular_velocity = direct_twist[3:]
            angular_velocity_norm = np.linalg.norm(angular_velocity)
            angle = time*angular_velocity_norm
            axis = angular_velocity/angular_velocity_norm
           
            transform[0:3,0:3] = np.dot(transmethods.rotation_matrix(angle, axis), transform)[0:3,0:3]
            q_direct = transmethods.quaternion_from_matrix(transform)
        unit_direct_twist[:3] = lin_unit_direct_twist
        
        # Here we compute the linear suboptimality score (normalized)
        lin_diff = unit_auton_twist[:3] - unit_direct_twist[:3]
        lin_sub_opt = np.linalg.norm(lin_diff)/np.sqrt(2.)


        # Here we compute the angular suboptimality score (normalized)
        # First compute the difference between two quaternions
        quat_between = transmethods.quaternion_multiply(  q_direct, transmethods.quaternion_inverse(q_auton) )
        # To get the resulting angle right
        w = min(0.9999999, max(-0.999999, quat_between[-1]))
        phi = 2.*np.arccos(w)
        angle_between = min(phi, 2.* np.pi - phi)

        # I got the denominator via experimentation. In theory, you should be able to compute the denom by using the max angular velocity of the end effector
        ang_sub_opt = np.abs(angle_between)/0.43635

        return lin_sub_opt, ang_sub_opt



class FixMagnitudeSharedAutonPolicy:
    __HUBER_CONSTS__ = {
        'huber_translation_linear_multiplier': 1.55,
        'huber_translation_delta_switch': 0.11,
        'huber_translation_constant_add': 0.2,
        'huber_rotation_linear_multiplier': 0.20,
        'huber_rotation_delta_switch': np.pi/72.,
        'huber_rotation_constant_add': 0.3,
        'huber_rotation_multiplier': 0.20,
        'robot_translation_cost_multiplier': 14.0,
        'robot_rotation_cost_multiplier': 0.05
    }
    assist_type = 'shared_auton_prop'
    def __init__(self, dof_assistance, mode_mappings,*args, **kwargs):
        self.shared_auton_policy = HindsightOptSharedAutonPolicy(dof_assistance,mode_mappings)
        #self.assist_type = 'shared_auton_prop'

    def get_action(self, robot_state, direct_action, goals, goal_distribution, twist_candidates):
        action = self.shared_auton_policy.get_action(
            robot_state, direct_action, goals, goal_distribution, twist_candidates)
        # fix the magnitude as requested
        action.twist *= np.linalg.norm(direct_action.twist) / np.linalg.norm(action.twist)
        return action


def get_assistance_policy(direct_teleop_only, blend_only, fix_magnitude_user_command, transition_function):
    if direct_teleop_only:
        return DirectTeleopPolicy()
    elif blend_only:
        return BlendPolicy()
    elif fix_magnitude_user_command:
        return FixMagnitudeSharedAutonPolicy(transition_function)
    else:
        return SharedAutonPolicy(transition_function)
