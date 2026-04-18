from teleop_tools import UserInputListener


class ArbKeyMapper:
    # These are the maps if you're using the dial
    DIAL_AXES_MAPPING = {
        'twist': 0
    }
    DIAL_BUTTON_MAPPING = {
        'dial_button': 0
    }
    DEFAULT_INTERFACE_MAP = {
        'axes': DIAL_AXES_MAPPING,
        'buttons': DIAL_BUTTON_MAPPING
    }
    DEFAULT_CONTROL_PARADIGM_MAP = {}
    DEFAULT_CONTROL_PARADIGM_MAP['adjustable_assistance_dial'] = {
        'axes': {
            'arb_change': 'twist'
        },
        'buttons': {
            'button_press': 'dial_button'
        }
    }
    DEFAULT_CONTROL_PARADIGM_MAP['default'] = DEFAULT_CONTROL_PARADIGM_MAP['adjustable_assistance_dial']



class ArbInputListener(UserInputListener):
    def __init__(self,input_interface='dial'):

        #input_interface = 'up_down_keyboard_keys'
        input_topic_name = '/arbitration_joy'
        interface_input_map = {
            'axes': ArbKeyMapper.DIAL_AXES_MAPPING,
            'buttons': ArbKeyMapper.DIAL_BUTTON_MAPPING
        }

        super(ArbInputListener, self).__init__(input_interface,interface_input_map,input_topic_name)
