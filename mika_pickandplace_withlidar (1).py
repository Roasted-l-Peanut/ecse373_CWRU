# -*- coding: utf-8 -*-
"""
Created on Sat Nov 21 12:23:15 2026

@author: Mika
"""

import time
import numpy as np
import coppeliasim_zmqremoteapi_client as zmq
from scipy.spatial.transform import Rotation as R




#scene var

robot = '/RecycleBot'
robot_script = '/RecycleBot/script1'
lidar = '/fastHokuyo'
lidar_script = '/hoku_script'
cube = '/lil_cube'
pickup_park = '/PickupPark'
ik_target = '/RecycleBot/Sawyer_Recycle/target'
ik_tip = '/RecycleBot/Sawyer_Recycle/tip'
trash_park = '/TrashPark'
trash_bin = '/TrashBin'

#grasp pad singal vars.
grip_signal = 'RecycleBot_grip'
held_signal = 'RecycleBot_heldObject'


#vars for lidar rep/att  eq driving

stop_dist =0.1
K_att =1.5
d_switch =1
c_rep = 0.1
d_min = 0.5
d_max =1
max_f =10


#vars for arm

gripper_hover =0.15 
drop_z = 0.35 
arm_speed =0.09
gripper_z = 0.03


client = zmq.RemoteAPIClient()
sim = client.getObject('sim')
world = sim.handle_world


def get_pos(h):
    return np.array(sim.getObjectPosition(h, world))


#lidar points in world frame (x, y)
def get_range_data():
    
    data = sim.callScriptFunction('getMeasuredData', lidar_script_h)
    
    if not data:
        return np.zeros((0, 2))
    
    pose = sim.getObjectPose(lidar_h, world)

    pts = np.array(data, dtype=float).reshape((-1, 3))
    pts = R.from_quat(pose[3:]).apply(pts) + np.array(pose[0:3])
    
    return pts[:,0:2]


def set_wheel_velocity(F):
    sim.callScriptFunction('set_F', robot_script_h, [float(F[0]),float(F[1])])


#potential field
def attractive_force(goal, robot_pos):
    
    diff = goal -robot_pos
    dist = np.linalg.norm(diff)
    
    if dist < d_switch:
        return K_att*diff #quadratic equation
    
    return d_switch*K_att*diff/dist #conic equation


def repulsive_force(points, robot_pos):
    
    if points.shape[0] == 0:
        return np.zeros(2)
    
    diff = robot_pos -points
    d= np.linalg.norm(diff,axis=1)
    d = np.maximum(d, d_min)
        
    check = d<= d_max
    
    return np.sum(c_rep *diff[check] /d [ check, None]**3, axis=0)


#drive to goal_h
def drive_to(goal_h):
    
    while True:
        robot_xy = get_pos(robot_h)[0:2]
        goal_xy = get_pos(goal_h)[0:2]
        
        if np.linalg.norm(goal_xy - robot_xy) < 0.1:
            break

        points = get_range_data()

        F = attractive_force(goal_xy, robot_xy) + repulsive_force(points, robot_xy)
       
        n = np.linalg.norm(F)
        
        if n > max_f:
            F = F*max_f/n
        set_wheel_velocity(F)

    set_wheel_velocity([0, 0])
    time.sleep(1)


#slide the IK target to goal, the tip follows it
def move_target(goal):
    
    start = get_pos(target_h)
    goal = np.array(goal, dtype=float)
    dt = 0.05
    n = max(1, int(np.linalg.norm(goal - start) / (arm_speed * dt)))
   
    for k in range(1, n + 1):
        sim.setObjectPosition(target_h, list(start +(goal -start)* k/n), world)
        time.sleep(dt)


#move to resting position
def tuck_arm():
    
    pose = sim.getObjectPose(robot_h, world)
    move_target(R.from_quat(pose[3:]).apply([0,0,0.5]) + np.array(pose[:3]))


#attach the cube to the gripper 
def grab():
    
    sim.setInt32Signal(grip_signal,1)
    time.sleep(0.4)
    return sim.getInt32Signal(held_signal) == cube_h

# drop cube fucntion 

def release():
    
   sim.setInt32Signal(grip_signal, 0)
   time.sleep(0.3)

def pick_cube():
    
    c = get_pos(cube_h)
    t = get_pos(tip_h)
    gripper_top = c[2] + 0.4

    move_target([t[0], t[1], gripper_top]) 
    move_target([c[0], c[1], gripper_top])  
    move_target([c[0], c[1], c[2] + gripper_hover])
    move_target([c[0], c[1], c[2] + gripper_z]) 

    if not grab():
        return False

    move_target([c[0], c[1], gripper_top])
    return True


#obj sim
robot_h = sim.getObject(robot)
robot_script_h = sim.getObject(robot_script)
lidar_h = sim.getObject(lidar)
lidar_script_h = sim.getObject(lidar_script)
cube_h = sim.getObject(cube)
pickup_park_h = sim.getObject(pickup_park)
target_h = sim.getObject(ik_target)
tip_h = sim.getObject(ik_tip)
trash_park_h = sim.getObject(trash_park)
trash_bin_h = sim.getObject(trash_bin)



# drive to the cube
print("driving to the cube")
drive_to(pickup_park_h)

# pick up cube function
if pick_cube():
    print("picked up cube")
    tuck_arm()

    #drive to the trash
    drive_to(trash_park_h)
    print("reached trash can")

    #drop
    b = get_pos(trash_bin_h)
    move_target([b[0], b[1],b[2]+drop_z])
    release()
    print("dropped into trashcan")
else:
    print("failed to pick up cube")