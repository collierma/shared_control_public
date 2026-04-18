import rclpy
from rclpy.node import Node
from threading import Lock
import argparse

import sys


from shared_control_msgs.msg import Thetas,ThetasStamped

class bcolors:
  OKGREEN = '\033[92m'
  ENDC = '\033[0m'


class ThetasSubscriber(Node):
  def __init__(self,sub_topic='/thetas'):
    super().__init__('thetas_subscriber')
    self.sub = self.create_subscription(ThetasStamped,sub_topic,self.callback)
    self.most_recent_message = None
    self.lock = Lock()



  def callback(self,data):
    with self.lock:
      self.most_recent_message = data

    # TODO FIX LIN_ALPHA IN NEXT LINE
    alpha = int(self.most_recent_message.thetas.lin_alpha*100.)
    if alpha == 0:
      str_print = '[' + '|'*100 + ']' + '0%'
    elif alpha == 100:
      str_print = '[' + bcolors.OKGREEN + '|'*100 + bcolors.ENDC + ']' + '100%'
    else:
      str_print = '[' + bcolors.OKGREEN + '|'*alpha + bcolors.ENDC + '|'*(100 - alpha) + ']' + str(alpha) + '%'
    
    sys.stdout.write(str_print + '\r')
    sys.stdout.flush()



  def get_most_recent_cmd(self):
    with self.lock:
      msg = self.most_recent_message
      if msg is not None:
        return msg.thetas
      else:
        return None

  def destroy_node(self):
    super().destroy_node()

def main(args=None):
  parser = argparse.ArgumentParser(description="arbitration_screen_display")
  parser.add_argument('--joy-topic', help="name of topic to monitor for arbitration parameters. Default topic is '/thetas'", type=str, default='/thetas')

  args = parser.parse_args(args)

  rclpy.init(args)
  listener = ThetasSubscriber(args.joy_topic)
  rclpy.spin(listener)

  listener.destroy_node()
  rclpy.shutdown()


if __name__ == "__main__":
  main()
  
