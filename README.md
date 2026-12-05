# Autonomous Recycling and Trash Sorting Robots

## Team Members

Zach Blue - Worked on the hardware and coppelia sim design
Tim Ng - Worked on the computer vision software as well as predicting object position
Mika Sridhar - Worked on the navigation and inverse kinematics software
Vivian Chuang - Integrated the software together, debugging to connect different files

## Introduction

This project implements a dual-robot recycling and trash sorting system in CoppeliaSim. Two mobile robots, **RecycleBot** and **TrashBot**, work together to identify, collect, and sort objects transported along a conveyor belt.

The system combines computer vision, autonomous navigation, obstacle avoidance, and robotic manipulation. Python handles vision, navigation, and coordination, while Lua scripts in CoppeliaSim handle the robot picker mechanisms.

Both robots operate independently using multiprocessing.

## Approach

The system is divided into three main components:

1. **Vision:** Detects objects on the conveyor belt and estimates their world positions.
2. **Navigation:** Moves each robot toward its assigned pickup or drop-off location while avoiding obstacles.
3. **Coordination:** Manages robot states and coordinates navigation and pickup operations.

The Python scripts communicate with CoppeliaSim through the ZeroMQ Remote API. Lua scripts handle the lower-level picker behavior and robot state management.

### `main.py` — Robot Coordination

The main script coordinates the overall system and manages the two robot processes.

Responsibilities:
- Starts RecycleBot and TrashBot in separate processes
- Connects each robot to the CoppeliaSim simulation
- Retrieves the necessary robot, sensor, and target handles
- Coordinates navigation between pickup and drop-off locations
- Communicates with the Lua picker scripts to monitor and update robot states
- Manages the robots' return to their pickup positions

Each robot runs through the shared `general_bot()` function, with robot-specific settings passed in for RecycleBot and TrashBot.

### `navigate.py` — Autonomous Navigation

Contains the `Navigator` class, which handles mobile robot movement using potential field-based navigation.

Responsibilities:
- Calculates the direction and magnitude of movement toward a target
- Uses attractive forces to move toward the destination
- Uses repulsive forces from LiDAR readings to avoid obstacles
- Smooths navigation forces to reduce sudden movement changes
- Sends wheel velocity commands to the robot through CoppeliaSim
- Determines when the robot has reached its target

The navigation system uses LiDAR data for obstacle avoidance rather than relying on the known positions of individual obstacles. We used attraction and repulsion maps as we did in class to help the robot interact with
randomly moving obstacles like Bill. The strategies used here reflect the force map which we learned in class with additional specific changes to re-orient the robot. Lastly due to Bill we wanted the min obstacle distance to be pretty close to zero. However, when we experimented with that, the trash cans started to interfere with the arrival of the robot at the track point. Therefore we originally experimented with removing specific obstacles but resulted in finding the best value for the min_thresh.

### `vision.py` — Conveyor Belt Vision

Contains the vision system responsible for detecting objects on the conveyor belt and determining their positions.

Responsibilities:
- Connects to the CoppeliaSim camera
- Uses YOLO-based object detection to identify items
- Converts detected image coordinates into world coordinates
- Estimates object positions for robotic pickup
- Assigns detected objects to the appropriate robot
- Sends detection information to the corresponding Lua controller
- Displays the camera feed and detection results

The vision system provides the object location information needed for the robots to approach and collect items. We used calculations from our computer vision class to locate the item being picked up. We also used computer vision as our extension from class topics to recognize recyclable and trash items as they travel along the conveyor belt.

## Results
[![Video Title](https://img.youtube.com/vi/HOdvGXCcrpc/0.jpg)](https://www.youtube.com/watch?v=HOdvGXCcrpc)

We initially wanted to measure performance in terms of number of items correctly sorted. Then, due to time
restricitons, we ended up measuring performance by how many inacuracies were in each bucket.


|  | Missed Items | Iteration Time |
| --- | --- | --- |
| 1 Robot | 80% | 3 mins |
| 2 Robots - In Progress | 60% | 1 min|
| 2 Robots Final | 55% | 40 secs |



## Conclusion

During implementation we ran into some limitations due to what our computer can handle. In the future,
expansions could play with using more active obstacles like Bill and faster movement of the robot in order to collect all of the items that go on the conveyor belt. Additionally, the navigation code could be altered to have more filters in order to create smoother interactions between the robot and obstacles.

