import sys
import rclpy
from rclpy.node import Node
import numpy as np
from threading import Lock
from shared_control_msgs.msg import Thetas,ThetasStamped, GoalDistribution
from rclpy.executors import MultiThreadedExecutor
import threading

CONTROL_HZ = 50.

class ArbitrationListener(Node):
    def __init__(self,input_topic_name="/arbitration_params"):
        super().__init__('arbitration_listener')
        self.inputlock = Lock()
        self.most_recent_message = None
        self.subscriber = self.create_subscription(ThetasStamped,input_topic_name, self.callback,10)
        self.subscriber

    def callback(self,data):
        with self.inputlock:
            self.most_recent_message = data

    def get_most_recent_msg(self):
        return self.most_recent_message

    def destroy_node(self):
        super().destroy_node()

class GoalProbListener(Node):
    def __init__(self,input_topic_name="/goal_distribution"):
        super().__init__('goal_distro_listener')
        self.inputlock = Lock()
        self.most_recent_message = None
        self.subscriber = self.create_subscription(GoalDistribution,input_topic_name, self.callback,10)
        self.subscriber

    def callback(self,data):
        with self.inputlock:
            self.most_recent_message = data

    def get_most_recent_msg(self):
        return self.most_recent_message

    def destroy_node(self):
        super().destroy_node()


class ArbitrationMonitor(Node):
    def __init__(self):
        super().__init__('arbitration_monitor')

        self.goal_distro_listener = GoalProbListener()
        self.arb_listener = ArbitrationListener()

        executor = MultiThreadedExecutor()
        executor.add_node(self.goal_distro_listener)
        executor.add_node(self.arb_listener)
        self.executor = executor
        self.executor_thread = threading.Thread(target=self.executor.spin, daemon=True)
        self.executor_thread.start()

        self.timer = self.create_timer(1./CONTROL_HZ,self.main_loop)

    def main_loop(self,evt=None):
        arb_params_msg = self.arb_listener.get_most_recent_msg()
        
        if arb_params_msg is not None:

            arb_params = arb_params_msg.thetas

            goal_distro_msg = self.goal_distro_listener.get_most_recent_msg()
            goal_distro = goal_distro_msg.probability

            out_text = "|"
            for distro in goal_distro:
                out_text += " {:.2f} |".format(distro)

            #print(out_text)
            #out_text += "\n"
            #out_text += "linear alpha: {:.2f} | angular alpha: {:.2f}".format(arb_params.linear_alpha,arb_params.angular_alpha)
            arb_text = self.display_arb_params(arb_params)
            out_text = arb_text + out_text

            sys.stdout.write(out_text + '\r')
            sys.stdout.flush()


    def display_arb_params(self,arb_params):
        float_array = [0.,0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9,1.]
        float_array_rev = [1.,0.9,0.8,0.7,0.6,0.5,0.4,0.3,0.2,0.1,0.]

        text_array_y = []
        for i in float_array_rev:
            text_array_y.append("{:.1f}-|".format(i))

        conf_min = arb_params.conf_min

        diff_conf_min = np.array(float_array) - conf_min
        conf_min_idx = np.argmin(np.abs(diff_conf_min))

        alpha_min = arb_params.alpha_min

        diff_alpha_min = np.array(float_array_rev) - alpha_min
        alpha_min_idx = np.argmin(np.abs(diff_alpha_min))

        x_space = text_array_y[alpha_min_idx]
        for i in range(conf_min_idx):
            x_space += "---"

        x_space += "-*"
        text_array_y[alpha_min_idx] = x_space

        conf_max = arb_params.conf_max

        diff_conf_max = np.array(float_array) - conf_max
        conf_max_idx = np.argmin(np.abs(diff_conf_max))

        alpha_max = arb_params.alpha_max

        diff_alpha_max = np.array(float_array_rev) - alpha_max
        alpha_max_idx = np.argmin(np.abs(diff_alpha_max))

        x_space = text_array_y[alpha_max_idx]
        for i in range(conf_max_idx):
            x_space += "   "

        x_space += " *-"
        for i in range(conf_max_idx+1,len(diff_conf_max)):
            x_space += "---"
        text_array_y[alpha_max_idx] = x_space

        final_text = ""

        for text in text_array_y:
            final_text += text + "\n"

        final_text += "     0. .1 .2 .3 .4 .5 .6 .7 .8 .9 1.\n"
        final_text += "     ==========confidence============\n"
        final_text += "alpha_min: {:.1f}   conf_min: {:.1f}\n".format(alpha_min,conf_min)
        final_text += "alpha_max: {:.1f}   conf_max: {:.1f}\n".format(alpha_max,conf_max)
        final_text += "Controllable parameter: " + arb_params.control_param + "\n"
        final_text += "linear_alpha: {:.1f}   angular_alpha: {:.1f}\n".format(arb_params.linear_alpha,arb_params.angular_alpha)
        return final_text

    def destroy_node(self):
        self.executor.shutdown()
        self.executor_thread.join()

        self.goal_distro_listener.destroy_node()
        self.arb_listener.destroy_node()
        super().destroy_node()


def main(args=None):
    rclpy.init(args=args)

    arb_monitor = ArbitrationMonitor()

    rclpy.spin(arb_monitor)

    arb_monitor.destroy_node()

    rclpy.shutdown()

if __name__ == '__main__':
    main()