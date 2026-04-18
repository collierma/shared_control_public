
from teleop_tools import RobotState,Action,UserInputMapper
import numpy as np

import copy

from shared_control.arbitration import ArbKeyMapper



class ArbRobotState(RobotState):
    """Wrapper for RobotState class that also stores arbitration information

    Attributes
    ----------
    assist_state : shared_control.arbitration.arbitration_parameters.ArbitrationParameters
        Object containing values of arbitration parameters.
    ee_trans : numpy.ndarray
        Transformation matrix of end effector.
    finger_dofs : list of ints
        List of integers signifying location of finger_dofs in joint_states msg (DEPRECATED)
    mode : int, default=0
        Current control mode
    num_modes : int, default=2
        Number of control modes associated with input interface controlling end effector movement
    
    Methods
    -------
    state_after_action(action,time)
        Computes the state if action is taken over some time
    assist_after_action(action)
        Computes the assist_state that will result from taking action
    assist_params_after_action(action)
        Finds the assistance parameters (thetas or arbitration parameters) that will result from taking the provided action
    as_dict()
        Returns all attributes as a dictionary

    """
    def __init__(self,assistance_state,ee_trans,finger_dofs,mode=0,num_modes=2):
        super(ArbRobotState, self).__init__(ee_trans,finger_dofs,mode,num_modes)
        self.assist_state = assistance_state


    def state_after_action(self,action,time):
        """Computes the state if action is taken over some time

        Parameters
        ----------
        action : shared_control.arbitration.arbitration_input_mapper.ArbAction
            Action to apply to the state
        time : float
            Time in seconds over which action should be applied

        Returns
        -------
        shared_control.arbitration.arbitration_input_mapper.ArbRobotState
            The state resulting from action being applied over the specified time

        """
        action_copy = copy.deepcopy(action)
        action_copy.twist[0] = action.twist[1]
        action_copy.twist[1] = action.twist[2]
        action_copy.twist[2] = action.twist[0]
        super_state_copy = super(ArbRobotState, self).state_after_action(action_copy,time)
        state_copy = copy.deepcopy(self)
        state_copy.ee_trans = super_state_copy.ee_trans
        state_copy.finger_dofs = super_state_copy.finger_dofs
        state_copy.mode = super_state_copy.mode
        state_copy.num_modes = super_state_copy.num_modes
        state_copy.gripper_close_request = super_state_copy.gripper_close_request
        state_copy.assist_state = self.assist_after_action(action)
        return state_copy

    def assist_after_action(self,action):
        """Computes the assist_state that will result from taking action

        Parameters
        ----------
        action : shared_control.arbitration.arbitration_input_mapper.ArbAction
            Action to apply to the state

        Returns
        -------
        shared_control.arbitration.arbitration_parameters.ArbitrationParameters
            The arbitration parameters resulting from action being applied

        """
        new_assist_state = self.assist_state.assist_after_action(action)
        return new_assist_state

    def assist_params_after_action(self,action):
        """Finds the assistance parameters (thetas) that will result from taking action
        
        Parameters
        ----------
        action : shared_control.arbitration.arbitration_input_mapper.ArbAction
            Action to apply to the state

        Returns
        -------
        dict
            Dictionary of arbitration parameters

        """
        new_assist_state = self.assist_after_action(action)
        return new_assist_state.as_dict()


    def as_dict(self):
        """Returns all attributes as a dictionary

        Returns
        -------
        dict
            Dictionary of object's attributes

        """
        super_dict = super(ArbRobotState, self).as_dict()
        super_dict['assist_state'] = self.assist_state.as_dict()
        return super_dict


class ArbAction(Action):
    """Wrapper for Action class that also stores arbitration information

    Attributes
    ----------
    assist_change : int, numpy.ndarray, or None, default=None
        The change to be made to arbitration parameters (either theta1, theta2, and theta3, or alpha)

    Methods
    -------
    as_tuple()
        Returns each of the attributes inside a tuple
    is_no_action()
        Determines whether any action should be taken. No action means zero twist and no assistance change
    is_no_assist_change()
        Determines whether there's any change in assistance to be made
    as_dict()
        Returns attributes inside a dictionary
    from_super_action(cls,super_action,assist_change=no_assistance_change)
        Wrapper class method that converts a Action object (defined in quartet_teleop pkg under user_input_tools)
        into an ArbAction object
        
    """
    no_mode_switch=-1
    no_move = np.zeros(6)
    no_assistance_change = None
    no_close_gripper = False
    def __init__(self,twist=copy.copy(no_move),finger_vel=None,switch_mode_to=no_mode_switch,close_gripper=no_close_gripper,assist_change=no_assistance_change):
        """Instantiation
        
        Parameters
        ----------
        twist : numpy.ndarray, default=numpy.array([0.,0.,0.,0.,0.,0.])
            Twist to apply to robot's end effector. Remember from kinematics and dynamics, the twist is a 6 dimensional array containing linear and angular
            velocities.
        finger_vel : numpy.ndarray or None, default=None
            Velocity vector to apply to finger dofs (DEPRECATED)
        switch_mode_to : int, default=-1
            The mode to switch to. If no mode switch, this value is -1
        assist_change : dict
            Dictionary containing current level and arbitration parameter being controlled by dial
        close_gripper : bool
            Whether action contains request to close gripper or not

        """
        super(ArbAction, self).__init__(twist,finger_vel,switch_mode_to,close_gripper)
        self.assist_change = assist_change

    def as_tuple(self):
        """Returns each of the attributes inside a tuple

        Returns
        -------
        tuple
            Tuple containing object's attributes

        """
        super_tuple = super(ArbAction,self).as_tuple()
        super_list = list(super_tuple)
        super_list.append(self.assist_change)
        return tuple(super_list)

    def is_no_action(self):
        """Determines whether any action should be taken. No action means zero twist and no assistance change

        Returns
        -------
        bool
            Whether no action should be taken or not

        """
        super_result = super(ArbAction, self).is_no_action()
        return super_result and self.is_no_assist_change()

    def __eq__(self, other):
        """Determines if one ArbAction is equivalent to this ArbAction object

        Parameters
        ----------
        other : ArbAction
            The other action to compare this object to

        Returns
        -------
        bool
            Whether the action other is equivalent to this action

        """
        super_result = super(ArbAction, self).__eq__(other)
        return super_result and other.assist_change == self.assist_change

    def is_no_assist_change(self):
        """Determines whether there's any change in assistance to be made

        Returns
        -------
        bool
            Whether any change in assistance is in object

        """
        if self.assist_change is None:
            return True
        else:
            return not self.assist_change['is_diff']

    def __str__(self):
        """String representation of ArbAction object

        Returns
        -------
        str
            String representation of object

        """
        super_result = super(ArbAction,self).__str__()
        return super_result + 'assist_change:' + str(self.assist_change)

    def as_dict(self):
        """Returns attributes inside a dictionary

        Returns
        -------
        dict
            Object's attributes inside a dictionary

        """
        super_dict = super(ArbAction, self).as_dict()
        super_dict['assist_change'] = self.assist_change
        return super_dict

    @classmethod
    def from_super_action(cls,super_action,assist_change=no_assistance_change):
        """Wrapper class method that converts a Action object (defined in quartet_teleop pkg under user_input_tools)
           into an ArbAction object

        Parameters
        ----------
        super_action : Action
            Action as defined in quartet_teleop pkg under user_input_tools
        assist_change : int, numpy.ndarray, or None, default=None
            The change to be made to arbitration parameters (either theta1, theta2, and theta3, or alpha)

        Returns
        -------
        ArbAction
            Action to be taken. Includes twist and gripper command info and assistance change info.
        
        """
        return cls(twist=super_action.twist,finger_vel=super_action.finger_vel,switch_mode_to=super_action.switch_mode_to,close_gripper=super_action.close_gripper,assist_change=assist_change)


class ArbUserInputMapper(UserInputMapper):
    """Wrapper for UserInputMapper class that also store assistance change input mapping functionality

    Attributes
    ----------
    control_map : dict, default=ArbKeyMapper.DEFAULT_CONTROL_PARADIGM_MAPS['adjustable_assistance_dial']

    Methods
    -------
    input_to_action(user_input_data, robot_state, arb_input_data)
        Takes input data from user (e.g. from joystick and dial) and outputs an ArbAction object
    as_dict(denumpify=False)
        Outputs attributes inside a dictionary

    """
    def __init__(self,teleop_control_map,teleop_interface_map,arb_interface_input_map=ArbKeyMapper.DEFAULT_INTERFACE_MAP,arb_control_map=ArbKeyMapper.DEFAULT_CONTROL_PARADIGM_MAP['adjustable_assistance_dial']):
        """Instantiation

        Parameters
        ----------
        input_profile : InputProfile
            InputProfile class defined in user_input_tools pkg
        arb_control_map : dict, default=ArbKeyMapper.DEFAULT_CONTROL_PARADIGM_MAPS['adjustable_assistance_dial'])
            Dictionary mapping keys and axes of arbitration input interface (e.g. dial) to commands about arbitration
            parameter(s)

        """
        super(ArbUserInputMapper, self).__init__(teleop_control_map,teleop_interface_map)
        self.arb_control_map = {axes_name: cmd_name for cmd_name,axes_name in arb_control_map['axes'].items()}
        self.arb_control_map.update({button_name: cmd_name for cmd_name,button_name in arb_control_map['buttons'].items()})

    def __get_assist_changes(self,cmd_name,robot_state,val=0):
        """Gets the new arbitration parameter(s)
        
        Parameters
        ----------
        cmd_name : str
            The name of the command associated with the user's arbitration input. Should be in the arb_control map
        robot_state : ArbRobotState
            The state of the robot (end effector transformation matrix and mode and the assistance state)
        val : int, default=0
            If value is associated with command, this value is stored in val. Usually used to increment or decrement
            arbitration parameter(s)

        Returns
        -------
        int, numpy.ndarray, or None
            If int, the assistance level (or arbitration parameter alpha as a percent). If numpy.ndarray, the change to apply
            to the three arbitration parameters theta1, theta2, theta3. If None, no assistance change.

        """
        assist_change = robot_state.assist_state.get_arbitration_changes(cmd_name,val)
        return assist_change

    def input_to_action(self, user_input_data, robot_state, arb_input_data):
        """Takes input data from user (e.g. from joystick and dial) and outputs an ArbAction object

        Parameters
        ----------
        user_input_data : dict
            Dictionary with input data from interface users use to control end effector's movement (e.g. joystick)
        robot_state : ArbRobotState
            State of the robot and the assistance/arbitration parameters
        arb_input_data : dict
            Dictionary with input data from interface users use to control arbitration parameter(s) (e.g. dial)
        
        Returns
        -------
        ArbAction
            Action that includes changes to end effector movement based on input data from input interface (e.g. joystick)
            and changes to assistance/arbitration parameter(s) based on input data from other input interface (e.g. dial)

        """
        if user_input_data is None:
            super_action = Action()
        else:    
            super_action = super(ArbUserInputMapper, self).input_to_action(user_input_data,robot_state)

        button_names_to_map = list(self.arb_control_map.keys())
        

        assist_change = robot_state.assist_state.no_assistance_change
        
        if arb_input_data is not None:
            # Conditional below is used to distinguish if arb input coming from keyboard or dial
            
            if 'arb_change' in self.arb_control_map.values():
                for (axes_name, axes_val) in zip(arb_input_data.axes_names,arb_input_data.axes):
                    if axes_name == 'twist':
                        #print(axes_val)
                        assist_change = self.__get_assist_changes(self.arb_control_map[axes_name],robot_state,axes_val)
                        #print(assist_change)
                        break
                for (button_change,button_held,button_name,button_val) in zip(arb_input_data.button_changes,arb_input_data.buttons_held,arb_input_data.button_names,arb_input_data.buttons):
                    if button_name in button_names_to_map:
                        if button_val == 1:
                            assist_change = self.__get_assist_changes(self.arb_control_map[button_name],robot_state,button_val)
                            break
            else:
                for (button_change,button_held,button_name,button_val) in zip(arb_input_data.button_changes,arb_input_data.buttons_held,arb_input_data.button_names,arb_input_data.buttons):
                    if button_name in button_names_to_map:
                        if button_val == 1:
                            assist_change = self.__get_assist_changes(self.arb_control_map[button_name],robot_state,button_val)
                            break

        combined_action = ArbAction.from_super_action(super_action,assist_change)
        return combined_action

    def as_dict(self,denumpify=False):
        """Outputs attributes inside a dictionary

        Parameters
        ----------
        denumpify : bool, default=False
            Whether to convert attributes that are numpy objects into standard Python objects/data types

        Returns
        -------
        dict
            Dictionary of object's attributes

        """
        super_dict = super(ArbUserInputMapper, self).as_dict(denumpify)
        super_dict['arb_control_map'] = self.arb_control_map
        return super_dict
