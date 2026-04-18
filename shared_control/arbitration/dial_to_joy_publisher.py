import argparse
from evdev import InputDevice,ecodes
import select
import time
import rclpy
import threading
import numpy as np
import yaml


from sensor_msgs.msg import Joy

DIAL_PATH = '/dev/input/by-id/usb-http:___iWit_USB_Controller-event-kbd'

class Dial(object):
    """Class for reading events from the dial

    Attributes
    ----------
    dev : InputDevice
        The input device object (from evdev Python pkg)

    Methods
    -------
    read_event(timeout)
        Read event from dial within provided time

    """
    BUTTON_PRESSED = 113
    BUTTON_HELD = 164
    CCW_ROTATE = 114
    CW_ROTATE = 115
    def __init__(self, path):
        self.dev = InputDevice(path)

    def read_event(self, timeout = None):
        """Read event from dial within provided time

        Parameters
        ----------
        timeout: float or None
            The duration within which to read the event from the dial

        Returns
        -------
        tuple or None
            Tuple with first element being the timestamp and the second being the event string name

        """
        if timeout == 0:
            return self.__poll_event()

        t0 = time.time()
        while True:
            if timeout is None:
                event = self.__read_event(None)
            else:
                elapsed = time.time() - t0
                if elapsed >= timeout:
                    #raise DialTimeoutException()
                    return None

                event = self.__read_event(max(timeout - elapsed, 0))
            if event is None:
                continue
            parsed_event = self.__parse_event_code(event)
            return parsed_event

    def __poll_event(self):
        """Polls for an event from the dial
        
        Returns
        -------
        tuple or None
            Tuple with first element being the timestamp and the second being the event string name

        """
        while True:
            event = self.dev.read_one()
            if event is None:
                return None
            parsed_event = self.__parse_event_code(event)
            return parsed_event

    def __read_event(self,timeout):
        """Reads event from the device

        Parameters
        ----------
        timeout : float or None
            The time (in seconds) within which to read from the device

        Returns
        -------
        Event object from evdev Python pkg (I THINK, unsure)
            The event read from the device

        """
        if timeout is None:
            (r, _, _) = select.select([self.dev.fileno()],[],[])
        else:
            (r, _, _) = select.select([self.dev.fileno()],[],[], timeout)
        return self.dev.read_one()

    def __parse_event_code(self,event):
        """Parses the event object into a human-readable tuple with the timestamp and the string representation of the event

        Parameters
        ----------
        event : Event object from evdev Python pkg (I THINK, unsure)

        Returns
        -------
        tuple or None
            Tuple with first element being the timestamp and the second being the event string name

        """
        if event.type == ecodes.EV_KEY:
            if event.code == self.BUTTON_PRESSED:
                return (event.timestamp(), 'BUTTON_PRESSED')
            elif event.code == self.BUTTON_HELD:
                return (event.timestamp(), 'BUTTON_HELD')
            elif event.code == self.CCW_ROTATE:
                return (event.timestamp(), 'CCW_ROTATE')
            elif event.code == self.CW_ROTATE:
                return (event.timestamp(), 'CW_ROTATE')
            else:
                return None

class DialState(object):
    """Class for tracking the state of the dial

    Attributes
    ----------
    msg_idx : int
        The index of the message being sent
    net_dial_change : int
        The net change of the dial since we last checked
    button_pressed : int
        Whether the button on the dial is being pressed. (0 or 1)
    button_held : int
        Whether the button on the dial is being held. (0 or 1)
    last_timestamp : None or rospy.Time object
        Last timestamp of evt
    
    Methods
    -------
    reset()
        Resets the status attributes to 0 or None
    update(evt_tuple)
        Updates the status attributes with the provided event tuple
    get_joy_msg()
        Converts the current status attributes to a joy message for ROS

    """
    def __init__(self):
        self._lock = threading.Lock()
        self.msg_idx = 0
        #self.button_pressed = 0
        #self.button_held = 0
        #self.button_press_idx = 0
        # Counterclockwise is negative and clockwise is positive
        self.reset()


    def reset(self):
        """Resets the status attributes to 0 or None

        """
        with self._lock:
            self.net_dial_change = 0
            self.button_pressed = 0
            self.button_held = 0
            self.last_timestamp = None

    def update(self, evt_tuple):
        """Updates the status attributes with the provided event tuple

        Parameters
        ----------
        evt_tuple : tuple
            Tuple with event information. The first element contains the event timestamp and the second element is a string detailing the event type

        """
        if evt_tuple is not None:
            if evt_tuple[1] == 'CCW_ROTATE':
                with self._lock:
                    self.net_dial_change += -1
                    self.last_timestamp = evt_tuple[0]
            if evt_tuple[1] == 'CW_ROTATE':
                with self._lock:
                    self.net_dial_change += 1
                    self.last_timestamp = evt_tuple[0]
            if evt_tuple[1] == 'BUTTON_PRESSED':
                with self._lock:
                    self.button_pressed = 1
                    self.last_timestamp = evt_tuple[0]
            if evt_tuple[1] == 'BUTTON_HELD':
                with self._lock:
                    self.button_held = 1
                    self.last_timestamp = evt_tuple[0]

    def get_joy_msg(self,stamp):
        """Converts the current status attributes to a joy message for ROS

        Returns
        -------
        sensor_msgs.msg.Joy
            Joystick message for ROS

        """

        with self._lock:
            if self.button_pressed == 1:
                btns = [1]
            else:
                btns = [0]
            msg = Joy(
                # dividing by 4 because dial sends 4 signals per dial turn
                axes = [int(self.net_dial_change)],
                buttons = btns
            )
            #if self.last_timestamp is None:
            #    stamp = rospy.Time.now()
            #else:
            #    stamp = rospy.Time.from_sec(self.last_timestamp)
        #stamp = rospy.Time.now()
        msg.header.stamp = stamp.to_msg()
        msg.header.frame_id = "{}".format(self.msg_idx)
        self.msg_idx += 1
        return msg

def dial_listening_loop(dial,dial_state):
    """Function for listening to the dial

    Parameters
    ----------
    dial : Dial as defined above
        The dial object
    dial_state : DialState as defined above
        The dial_state object
    
    """
    while True:
        try:
            evt = dial.read_event(timeout=None)
            dial_state.update(evt)
        except rclpy.exceptions.ROSInterruptException:
            break
        
def main(args=None):
    rclpy.init(args=args)
    parser = argparse.ArgumentParser(description="arbitration_keyboard_to_joy")
    parser.add_argument('--joy-topic', help="name of topic to publish joy messages on. If not specified, messages are published on '/arbitration_joy'", type=str, default='/arbitration_joy')
    parser.add_argument('--params-file', help='file where script arguments are',type=str,default='')

    args, _ = parser.parse_known_args()

    if len(args.params_file) != 0:
        with open(args.params_file, 'r') as f:
            params = yaml.full_load(f)
            params = params['/**']['ros__parameters']
        if 'joy-topic' not in params:
            args.joy_topic = "/arbitration_joy"
        else:
            args.joy_topic = params['joy-topic']
    
    

    dial = Dial(DIAL_PATH)

    node = rclpy.create_node("dial_to_joy_publisher")


    pub = node.create_publisher(Joy,args.joy_topic,1)

    dial_state = DialState()

    listener = threading.Thread(target=dial_listening_loop, args=(dial,dial_state))
    listener.start()
    
    def publishing_loop():
        msg = dial_state.get_joy_msg(node.get_clock().now())
        pub.publish(msg)
        dial_state.reset()

    timer = node.create_timer(1./50.,publishing_loop,clock=node.get_clock())
    #timer = rospy.Timer(rospy.Duration(1./50.), publishing_loop)
    
    logger = node.get_logger()
    logger.info("Dial input publisher ready")
    
    rclpy.spin(node)

    listener.join()
    del dial

    node.destroy_node()
    rclpy.shutdown()

if __name__ == "__main__":
    
    main()
