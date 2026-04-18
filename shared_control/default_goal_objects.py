from geometry_msgs.msg import Pose, Quaternion, Point,PoseStamped

from moveit_msgs.msg import CollisionObject

from shape_msgs.msg import SolidPrimitive
from ament_index_python.packages import get_package_share_directory

import numpy as np
import os

from quartet_robot import utils
import copy


def get_table(name='table',desired_pose=None):
    pose_array = []

    surface = SolidPrimitive()
    surface.type = SolidPrimitive.BOX
    surface.dimensions = [1.5,0.8,0.03]
    new_pose = utils.pre_filled_pose_msg()
    new_pose.position.z = 1.0
    new_pose.orientation.w = 1.0
    pose_array.append(new_pose)

    leg_shape = SolidPrimitive()
    leg_shape.type = SolidPrimitive.CYLINDER
    leg_shape.dimensions = [1.0,0.02]


    table = CollisionObject()
    table.operation = CollisionObject.ADD
    table.id = name
    table.primitives = [surface,leg_shape,copy.deepcopy(leg_shape),copy.deepcopy(leg_shape),copy.deepcopy(leg_shape)]


    new_pose = utils.pre_filled_pose_msg()
    new_pose.position.x = 0.68
    new_pose.position.y = 0.38
    new_pose.position.z = 0.5
    new_pose.orientation.w = 1.0

    pose_array.append(new_pose)

    next_pose = copy.deepcopy(new_pose)
    next_pose.position.x = 0.68
    next_pose.position.y = -0.38
    next_pose.position.z = 0.5

    pose_array.append(next_pose)

    next_pose = copy.deepcopy(new_pose)
    #next_pose.position = Point(-0.68,0.38,0.5)
    next_pose.position.x = -0.68
    next_pose.position.y = 0.38
    next_pose.position.z = 0.5

    pose_array.append(next_pose)

    next_pose = copy.deepcopy(new_pose)
    next_pose.position.x = -0.68
    next_pose.position.y = -0.38
    next_pose.position.z = 0.5

    pose_array.append(next_pose)

    table.primitive_poses = pose_array

    if desired_pose is not None:
        table.primitive_poses = utils.transform_primitive_poses(table.primitive_poses,pose_array[0],desired_pose)

    table.header.frame_id = "world"
    #table.header.stamp = rospy.Time.now()

    return table


def get_kinova_tool(name='kinova_holder',desired_pose=None):
    pose_array = []

    bottom = SolidPrimitive()
    bottom.type = SolidPrimitive.BOX
    bottom.dimensions = [0.0826,0.0826,0.010795]
    new_pose = utils.pre_filled_pose_msg()
    #new_pose.position.z = bottom.dimensions[2]
    new_pose.orientation.w = 1.0
    pose_array.append(new_pose)

    middle = SolidPrimitive()
    middle.type = SolidPrimitive.BOX
    middle.dimensions = [0.0826,0.0635,0.03175]

    new_pose = utils.pre_filled_pose_msg()
    new_pose.position.z = bottom.dimensions[2]*2.
    new_pose.orientation.w = 1.0
    pose_array.append(new_pose)

    top = SolidPrimitive()
    top.type = SolidPrimitive.BOX
    top.dimensions = [0.0826,0.0826,0.010795]

    new_pose = utils.pre_filled_pose_msg()
    new_pose.position.z = bottom.dimensions[2] + middle.dimensions[2]
    new_pose.orientation.w = 1.0
    pose_array.append(new_pose)

    kinova_tool = CollisionObject()
    kinova_tool.operation = CollisionObject.ADD
    kinova_tool.id = name
    kinova_tool.primitives = [bottom,middle,top]

    kinova_tool.primitive_poses = pose_array

    if desired_pose is not None:
        kinova_tool.primitive_poses = utils.transform_primitive_poses(kinova_tool.primitive_poses,pose_array[0],desired_pose)
        
    kinova_tool.header.frame_id = "world"
    #kinova_tool.header.stamp = rospy.Time.now()

    return kinova_tool

def get_fork(name='fork',desired_pose=None):
    handle = SolidPrimitive()
    handle.type = SolidPrimitive.CYLINDER
    height = 0.06
    radius = 0.025
    handle.dimensions = [height,radius]

    handle_pose = utils.pre_filled_pose_msg()
    handle_pose.orientation.w = 1.0

    body = SolidPrimitive()
    body.type = SolidPrimitive.BOX
    body.dimensions = [0.0125,0.03,0.005]
    body_pose = utils.pre_filled_pose_msg()
    body_pose.position.x = 0.
    body_pose.position.y = 0.03
    body_pose.position.z = 0.
    body_pose.orientation.w = 1.0


    tines = SolidPrimitive()
    tines.type = SolidPrimitive.BOX
    tines.dimensions = [0.0125,0.0255,0.005]

    tines_pose = utils.pre_filled_pose_msg()
    tines_pose.position.x = 0.
    tines_pose.position.y = 0.1
    tines_pose.position.z = 0.018
    tines_pose.orientation.w = 1.0

    fork = CollisionObject()
    fork.operation = CollisionObject.ADD
    fork.id = name

    fork.primitives = [handle,body,tines]
    fork.primitive_poses = [handle_pose,body_pose,tines_pose]

    if desired_pose is not None:
        fork.primitive_poses = utils.transform_primitive_poses(fork.primitive_poses,handle_pose,desired_pose)

    fork.header.frame_id = "world"
    #fork.header.stamp = rospy.Time.now()
    return fork

def get_saucepan(name="saucepan",desired_pose=None):
    saucepan = SolidPrimitive()
    saucepan.type = SolidPrimitive.CYLINDER
    saucepan.dimensions = [0.058,0.127]

    saucepan_pose = utils.pre_filled_pose_msg()
    saucepan_pose.orientation.w = 1.0

    saucepan_cobject = CollisionObject()
    saucepan_cobject.operation = CollisionObject.ADD
    saucepan_cobject.id = name

    saucepan_cobject.primitives = [saucepan]
    saucepan_cobject.primitive_poses = [saucepan_pose]

    if desired_pose is not None:
        saucepan_cobject.primitive_poses = utils.transform_primitive_poses(saucepan_cobject.primitive_poses,saucepan_pose,desired_pose)
        
    saucepan_cobject.header.frame_id = "world"
    #saucepan_cobject.header.stamp = rospy.Time.now()
    return saucepan_cobject

def get_tomato_can(name='tomato_can',desired_pose=None):
    can = SolidPrimitive()
    can.type = SolidPrimitive.CYLINDER
    can.dimensions = [0.100,0.023]

    can_pose = utils.pre_filled_pose_msg()
    can_pose.orientation.w = 1.0

    can_col_object = CollisionObject()
    can_col_object.operation = CollisionObject.ADD
    can_col_object.id = name
    can_col_object.primitives = [can]
    can_col_object.primitive_poses = [can_pose]

    if desired_pose is not None:
        can_col_object.primitive_poses = transform_primitive_poses(can_col_object.primitive_poses,can_pose,desired_pose)

    can_col_object.header.frame_id = "world"
    #can_col_object.header.stamp = rospy.Time.now()
    return can_col_object

def get_pringles_can(name='pringles_can',desired_pose=None):
    can = SolidPrimitive()
    can.type = SolidPrimitive.CYLINDER
    can.dimensions = [0.300,0.04]

    can_pose = utils.pre_filled_pose_msg()
    can_pose.orientation.w = 1.0

    can_col_object = CollisionObject()
    can_col_object.operation = CollisionObject.ADD
    can_col_object.id = name
    can_col_object.primitives = [can]
    can_col_object.primitive_poses = [can_pose]

    if desired_pose is not None:
        can_col_object.primitive_poses = utils.transform_primitive_poses(can_col_object.primitive_poses,can_pose,desired_pose)

    can_col_object.header.frame_id = "world"
    #can_col_object.header.stamp = rospy.Time.now()
    return can_col_object

def get_tall_can(name='tall_can',desired_pose=None):
    can = SolidPrimitive()
    can.type = SolidPrimitive.CYLINDER
    can.dimensions = [0.24765,0.015875]

    can_pose = utils.pre_filled_pose_msg()
    can_pose.orientation.w = 1.0

    can_col_object = CollisionObject()
    can_col_object.operation = CollisionObject.ADD
    can_col_object.id = name
    can_col_object.primitives = [can]
    can_col_object.primitive_poses = [can_pose]

    if desired_pose is not None:
        can_col_object.primitive_poses = utils.transform_primitive_poses(can_col_object.primitive_poses,can_pose,desired_pose)
        
    can_col_object.header.frame_id = "world"
    #can_col_object.header.stamp = rospy.Time.now()
    return can_col_object

def get_golf_ball(name='golf_ball',desired_pose=None):
    ball = SolidPrimitive()
    ball.type = SolidPrimitive.SPHERE
    ball.dimensions = [0.02159]

    ball_pose = utils.pre_filled_pose_msg()
    ball_pose.orientation.w = 1.0

    ball_col_object = CollisionObject()
    ball_col_object.operation = CollisionObject.ADD
    ball_col_object.id = name
    ball_col_object.primitives = [ball]
    ball_col_object.primitive_poses = [ball_pose]

    if desired_pose is not None:
        ball_col_object.primitive_poses = utils.transform_primitive_poses(ball_col_object.primitive_poses,ball_pose,desired_pose)

    ball_col_object.header.frame_id = "world"
    #ball_col_object.header.stamp = rospy.Time.now()
    return ball_col_object

def get_mug(name='mug',desired_pose=None):
    mug = SolidPrimitive()
    mug.type = SolidPrimitive.CYLINDER
    
    height = 0.075
    radius = 0.04
    mug.dimensions = [height,radius]

    mug_pose = utils.pre_filled_pose_msg()
    mug_pose.orientation.w = 1.0

    mug_col_object = CollisionObject()
    mug_col_object.operation = CollisionObject.ADD
    mug_col_object.id = name
    mug_col_object.primitives = [mug]
    mug_col_object.primitive_poses = [mug_pose]
    if desired_pose is not None:
        mug_col_object.primitive_poses = utils.transform_primitive_poses(mug_col_object.primitive_poses,mug_pose,desired_pose)

    mug_col_object.header.frame_id = "world"
    #ball_col_object.header.stamp = rospy.Time.now()
    return mug_col_object


DEFAULT_OBJECTS = {
    'table': get_table,
    'kinova_holder': get_kinova_tool,
    'fork': get_fork,
    'tomato_can': get_tomato_can,
    'pringles_can': get_pringles_can,
    'tall_can': get_tall_can,
    'golf_ball': get_golf_ball,
    'mug': get_mug
}


def get_object(name,generic_object_name,desired_pose=None):
    if generic_object_name not in DEFAULT_OBJECTS.keys():
        raise ValueError("Unknown generic_object_name passed through function: " + generic_object_name + " These are the known generic object names: " + ", ".join(list(DEFAULT_OBJECTS.keys())))
    return DEFAULT_OBJECTS[generic_object_name](name,desired_pose)
