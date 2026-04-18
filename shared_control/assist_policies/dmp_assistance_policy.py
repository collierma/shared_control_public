
import numpy as np
#import IPython
from shape_msgs.msg import SolidPrimitive
import concurrent.futures

from shared_control.assist_policies.dmp_one_goal_policy import DMPOneGoalPolicy
from shared_control.assist_policies.dmp_code.ellipsoid import EllipsoidTool
from quartet_robot.utils import pose_msg_to_transform

class DMPAssistancePolicy:
  def __init__(self, goals,collision_objects,control_hz,action_apply_time):
    self.goals = goals
    self.ellipsoids = self.compute_ellipsoids(collision_objects)
    self.goal_assist_policies = []
    for goal in goals:
      coll_objs = []
      for obj in collision_objects:
        if obj.id == goal.name:
          continue
        else:
          coll_objs.append(obj)
      self.goal_assist_policies.append(DMPOneGoalPolicy(goal,coll_objs,self.ellipsoids,control_hz,action_apply_time))
      self.goal_executor = concurrent.futures.ProcessPoolExecutor()

  def compute_ellipsoids(self,collision_objects):
    el_tool = EllipsoidTool()
    ellipsoid_data = {}
    for obj in collision_objects:
      ellipsoid_data[obj.id] = []
      for idx,prim in enumerate(obj.primitives):
        points = []
        prim_pose = pose_msg_to_transform(obj.primitive_poses[idx])
        prim_pos = prim_pose[:3,3]
        prim_pos = prim_pos.flatten()
        if prim.type == SolidPrimitive.BOX:
          dims = prim.dimensions
          x_min = prim_pos[0] - dims[0]*0.5
          x_max = prim_pos[0] + dims[0]*0.5
          y_min = prim_pos[1] - dims[1]*0.5
          y_max = prim_pos[1] + dims[1]*0.5
          z_min = prim_pos[2] - dims[2]*0.5
          z_max = prim_pos[2] + dims[2]*0.5
          points.append([x_min,y_min,z_min])
          points.append([x_min,y_max,z_min])
          points.append([x_min,y_min,z_max])
          points.append([x_min,y_max,z_max])
          points.append([x_max,y_min,z_min])
          points.append([x_max,y_max,z_min])
          points.append([x_max,y_min,z_max])
          points.append([x_max,y_max,z_max])
          points = np.array(points)
          tr_points = np.matmul(prim_pose[:3,:3],points.T)
          center,radii,rotation = el_tool.getMinVolEllipse(P=tr_points.T)
          ellipsoid_data[obj.id].append((center,radii,rotation))
        elif prim.type == SolidPrimitive.SPHERE:
          radius = prim.dimensions[0]
          x_min = prim_pos[0] - radius
          x_max = prim_pos[0] + radius
          y_min = prim_pos[1] - radius
          y_max = prim_pos[1] + radius
          z_min = prim_pos[2] - radius
          z_max = prim_pos[2] + radius

          points.append([x_min,prim_pos[1],prim_pos[2]])
          points.append([x_max,prim_pos[1],prim_pos[2]])
          points.append([prim_pos[0],y_min,prim_pos[2]])
          points.append([prim_pos[0],y_max,prim_pos[2]])
          points.append([prim_pos[0],prim_pos[1],z_min])
          points.append([prim_pos[0],prim_pos[1],z_max])

          center,radii,rotation = el_tool.getMinVolEllipse(P=np.array(points))
          ellipsoid_data[obj.id].append((center,radii,rotation))
        elif prim.type == SolidPrimitive.CYLINDER:
          height = prim.dimensions[0]
          radius = prim.dimensions[1]

          x_max = prim_pos[0] + radius
          x_min = prim_pos[0] - radius
          y_max = prim_pos[1] + radius
          y_min = prim_pos[1] - radius
          z_max = prim_pos[2] + height*0.5
          z_min = prim_pos[2] - height*0.5

          points.append([x_min,prim_pos[1],z_min])
          points.append([x_max,prim_pos[1],z_min])
          points.append([x_min,prim_pos[1],z_max])
          points.append([x_max,prim_pos[1],z_max])
          points.append([prim_pos[0],y_min,z_min])
          points.append([prim_pos[0],y_max,z_min])
          points.append([prim_pos[0],y_min,z_max])
          points.append([prim_pos[0],y_max,z_max])

          points = np.array(points)
          tr_points = np.matmul(prim_pose[:3,:3],points.T)
          center,radii,rotation = el_tool.getMinVolEllipse(P=tr_points.T)
          ellipsoid_data[obj.id].append((center,radii,rotation))
        elif prim.type == SolidPrimitive.CONE:
          height = prim.dimensions[0]
          radius = prim.dimensions[1]

          x_max = prim_pos[0] + radius
          x_min = prim_pos[0] - radius
          y_max = prim_pos[1] + radius
          y_min = prim_pos[1] - radius
          z_max = prim_pos[2] + height*0.5
          z_min = prim_pos[2] - height*0.5

          points.append([x_min,prim_pos[1],z_min])
          points.append([x_max,prim_pos[1],z_min])
          points.append([prim_pos[0],y_min,z_min])
          points.append([prim_pos[0],y_max,z_min])
          points.append([prim_pos[0],prim_pos[1],z_max])
          
          points = np.array(points)
          tr_points = np.matmul(prim_pose[:3,:3],points.T)
          center,radii,rotation = el_tool.getMinVolEllipse(P=tr_points.T)
          ellipsoid_data[obj.id].append((center,radii,rotation))
        else:
          raise ValueError("Getting ellipsoids for collision objects only implemented for boxes, spheres, cylinders, and cones")
    return ellipsoid_data
  
  def update(self, robot_state, user_action,current_twist):
    self.robot_state = robot_state
    #user action corresponds to the effect of direct teleoperation on the robot
    #self.user_action = self.user_input_mapper.input_to_action(user_input, robot_state)
    self.user_action = user_action

    func_args = [(goal_policy,robot_state, user_action,current_twist) for goal_policy in self.goal_assist_policies]
    results = self.goal_executor.map(self.update_goal_policy,func_args)

    #for goal_policy in self.goal_assist_policies:
    #  goal_policy.update(robot_state, self.user_action,current_twist)

  def update_goal_policy(self,goal_policy,robot_state,user_action,current_twist):
    goal_policy.update(robot_state,user_action,current_twist)

  def is_goal_policies_ready(self):
    my_bool = True
    for goal_policy in self.goal_assist_policies:
      my_bool = my_bool and goal_policy.is_ready()
    return my_bool

  def get_values(self):
    values = np.ndarray(len(self.goal_assist_policies))
    qvalues = np.ndarray(len(self.goal_assist_policies))
    for ind,goal_policy in enumerate(self.goal_assist_policies):
      values[ind] = goal_policy.get_value()
      qvalues[ind] = goal_policy.get_qvalue()

    return values,qvalues

  def get_novalues(self):
    qnovalues = np.ndarray(len(self.goal_assist_policies))
    qvalues = np.ndarray(len(self.goal_assist_policies))
    for ind,goal_policy in enumerate(self.goal_assist_policies):
      qnovalues[ind] = goal_policy.get_qnovalue()
      qvalues[ind] = goal_policy.get_qvalue()

    return qnovalues,qvalues

  def get_robot_actions(self):
      return [ g.get_action() for g in self.goal_assist_policies ]

  def get_constants(self):
    constants = {}
    for idx,policy in enumerate(self.goal_assist_policies):
      constants[self.goals[idx].name] = policy.get_constants()
    return constants
