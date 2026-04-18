import os
from ament_index_python.packages import get_package_share_directory
import yaml
from shared_control import get_object
from geometry_msgs.msg import Pose

DEFAULT_CONFIG_PATH = os.path.join(get_package_share_directory("shared_control"),"config","default_objects.yaml")


def get_all_objects(config_path=DEFAULT_CONFIG_PATH,logger=None):
    with open(config_path,"r") as file:
        objects_dict = yaml.safe_load(file)
    env_objects = []
    goal_objects = []
    goal_offsets = {}
    goal_poses = []
    for object_id,object_dict in objects_dict['objects'].items():
        desired_pose = Pose()
        desired_pose.position.x = object_dict['pose']['position'][0]
        desired_pose.position.y = object_dict['pose']['position'][1]
        desired_pose.position.z = object_dict['pose']['position'][2]

        desired_pose.orientation.x = object_dict['pose']['orientation'][0]
        desired_pose.orientation.y = object_dict['pose']['orientation'][1]
        desired_pose.orientation.z = object_dict['pose']['orientation'][2]
        desired_pose.orientation.w = object_dict['pose']['orientation'][3]

        try:
            obj = get_object(object_id,object_dict['generic_name'],desired_pose)
            if object_dict['is_goal']:
                goal_objects.append(obj)
                goal_offsets[object_id] = object_dict['offset']
                goal_poses.append(desired_pose)
            else:
                env_objects.append(obj)
        except ValueError:
            if logger is None:
                print("Couldn't make object " + object_id + ". Didn't recognize the generic_name (" + object_dict['generic_name'] + ") provided. Is there a function assigned to that generic name yet?")
            else:
                logger.warn("Couldn't make object " + object_id + ". Didn't recognize the generic_name (" + object_dict['generic_name'] + ") provided. Is there a function assigned to that generic name yet?")
            continue

    return goal_objects,goal_offsets, goal_poses, env_objects
