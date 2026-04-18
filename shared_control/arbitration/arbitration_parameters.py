import copy

class ArbitrationParameters(object):
    """Class that tracks the current state of the arbitration parameters

    Parameters
    ----------
    alpha_min : float, default=0.
        Minimum allowable alpha (e.g. level of robot autonomy). Should be between 0 and 1.
    alpha_max : float, default=1.
        Maximum allowable alpha (e.g. level of robot autonomy). Should be between 0 and 1
    conf_min : float
        Minimum confidence at which to start increase alpha (e.g. level of robot autonomy). Should be between 0 and 1.
    conf_max : float
        Maximum confidence at which to stop increasing alpha (e.g. level of robot autonomy). Should be between 0 and 1.
    control_params : list of str
        List of arbitration parameters that can be set with the dial interface
    control_param : str
        The name of the arbitration parameter that can be set with the dial interface currently
    level : int
        The integer between 0 and 100 assigned to the active parameter being controlled by the dial currently
    num_level : int, default=101
        Number of levels. Should always be 101

    Methods
    -------
    get_arbitration_changes(cmd_name,val=0)
        Get the changes to the arbitration parameters indicated by the cmd_name and provided value
    set_level(level)
        Set the current `level` attribute to the provided level
    set_control_param(param_name)
        Set the current arbitration parameter being set by the dial
    assist_after_action(action)
        The state of the arbitration parameters after the provided action is taken
    is_no_assist_change(action)
        Checks the provided action if there is a change to the arbitration parameters at all
    as_dict()
        Returns the object as a dictionary
        
    """
    no_assistance_change = None
    def __init__(self, conf_min,conf_max,alpha_min=0.,alpha_max=1.):
        self.alpha_min = int(alpha_min*100.)
        self.alpha_max = int(alpha_max*100.)
        self.conf_min = int(conf_min*100.)
        self.conf_max = int(conf_max*100.)

        self.control_params = ["alpha_max","alpha_min","conf_min","conf_max"]

        self.control_param = self.control_params[0]

        self.level = self.alpha_max
        self.num_levels = 101

    def get_arbitration_changes(self,cmd_name,val=0):
        """Get the changes to the arbitration parameters indicated by the cmd_name and provided value

        Parameters
        ----------
        cmd_name : str
            The name of the command, which should map to some command in the axes and buttons to control mapping
        val : int, default=0
            The value by which to change the current level

        Returns
        -------
        dict
            Dictionary that lists next level if action is performed and which parameter is being controlled by the dial
        
        """
        if cmd_name == "arb_change":
            nxt_level = self.level + val
            if nxt_level < self.num_levels and nxt_level >= 0:
                return_dict = {
                    'nxt_level': nxt_level,
                    'control_param': self.control_param
                }
                if nxt_level == self.level:
                    return_dict['is_diff'] = False
                else:
                    return_dict['is_diff'] = True
                return return_dict
            elif nxt_level >= self.num_levels:
                return_dict = {
                    'nxt_level': self.num_levels - 1,
                    'control_param': self.control_param
                }
                if self.level == self.num_levels - 1:
                    return_dict['is_diff'] = False
                else:
                    return_dict['is_diff'] = True
                return return_dict
            elif nxt_level < 0:
                return_dict = { 
                    'nxt_level': 0,
                    'control_param': self.control_param
                }
                if self.level == 0:
                    return_dict['is_diff'] = False
                else:
                    return_dict['is_diff'] = True
                return return_dict
        elif cmd_name == "button_press":
            new_param_index = 0
            ctrl_param_index = self.control_params.index(self.control_param)
            if ctrl_param_index == len(self.control_params) - 1:
                new_param_index = 0
            else:
                new_param_index = ctrl_param_index + 1
            return_dict = {
                'nxt_level': self.level,
                'control_param': self.control_params[new_param_index]
            }
            if self.control_param == self.control_params[new_param_index]:
                return_dict['is_diff'] = False
            else:
                return_dict['is_diff'] = True
            return return_dict

    def set_level(self,level):
        """ Set the current `level` attribute to the provided level

        Parameters
        ----------
        level : int
            The integer to set the curren control param level to
        
        """
        if self.control_param == "alpha_max":
            self.level = level
            self.alpha_max = level
            if self.alpha_min > self.alpha_max:
                self.alpha_min = self.alpha_max

        elif self.control_param == "alpha_min":
            self.level = level
            self.alpha_min = level
            if self.alpha_max < self.alpha_min:
                self.alpha_max = self.alpha_min

        elif self.control_param == "conf_min":
            self.level = level
            self.conf_min = level
            if self.conf_max < self.conf_min:
                self.conf_max = self.conf_min

        elif self.control_param == "conf_max":
            self.level = level
            self.conf_max = level
            if self.conf_min > self.conf_max:
                self.conf_min = self.conf_max

    def set_control_param(self,param_name):
        """Set the current arbitration parameter being set by the dial

        Parameters
        ----------
        param_name : str
            The name of the arbitration parameter to control with the dial
        
        """
        self.control_param = param_name
        if self.control_param == "alpha_max":
            self.level = self.alpha_max
        elif self.control_param == "alpha_min":
            self.level = self.alpha_min
        elif self.control_param == "conf_max":
            self.level = self.conf_max
        elif self.control_param == "conf_min":
            self.level = self.conf_min

    def assist_after_action(self,action):
        """The state of the arbitration parameters after the provided action is taken
        
        Parameters
        ----------
        action : shared_control.arbitration.arb_input_mapper.ArbAction
            The shared control action to apply

        Returns
        -------
        shared_control.arbitration.arbitration_parameters.ArbitrationParameters
            The state of the arbitration parameters after the provided action is taken

`       """

        if self.is_no_assist_change(action):
            return copy.deepcopy(self)
        else:
            assist_obj_copy = copy.deepcopy(self)
            assist_obj_copy.set_level(action.assist_change['nxt_level'])
            assist_obj_copy.set_control_param(action.assist_change['control_param'])
            return assist_obj_copy


    def is_no_assist_change(self,action):
        """Checks the provided action if there is a change to the arbitration parameters at all

        Parameters
        ----------
        action : shared_control.arbitration.arb_input_mapper.ArbAction
            The shared control action to check

        Returns
        -------
        bool
            Whether there's a change to the arbitration parameters or not called for by the provided action
        
        """

        if action.assist_change is None:
            return True
        else:
            if (action.assist_change['nxt_level'] == self.level and action.assist_change['control_param'] == self.control_param):
                return True
            else:
                return False

    def as_dict(self):
        """Returns the object as a dictionary

        Returns
        -------
        dict
            Dictionary of object attributes
        
        """
        return {
            'alpha_min': float(self.alpha_min)/100.,
            'alpha_max': float(self.alpha_max)/100.,
            'conf_min': float(self.conf_min)/100.,
            'conf_max': float(self.conf_max)/100.,
            'control_param': self.control_param
        }
