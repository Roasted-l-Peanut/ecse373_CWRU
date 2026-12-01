# Autonomous Recycling and Trash Sorting Robots

## Overview

This project implements a dual-robot recycling and trash sorting system in CoppeliaSim. Two mobile robots, **RecycleBot** and **TrashBot**, work together to identify, collect, and sort objects transported along a conveyor belt.

The system combines computer vision, autonomous navigation, obstacle avoidance, and robotic manipulation. Python handles vision, navigation, and coordination, while Lua scripts in CoppeliaSim handle the robot picker mechanisms.

Both robots operate independently using multiprocessing.

## Project Structure

```text
project/
│
├── main.py       # coordinates both robots and their tasks
├── navigate.py   # autonomous navigation and obstacle avoidance
└── vision.py     # conveyor belt object detection and localization
```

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

The navigation system uses LiDAR data for obstacle avoidance rather than relying on the known positions of individual obstacles.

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

The vision system provides the object location information needed for the robots to approach and collect items.

## System Architecture

The system is divided into three main components:

1. **Vision:** Detects objects on the conveyor belt and estimates their world positions.
2. **Navigation:** Moves each robot toward its assigned pickup or drop-off location while avoiding obstacles.
3. **Coordination:** Manages robot states and coordinates navigation and pickup operations.

The Python scripts communicate with CoppeliaSim through the ZeroMQ Remote API. Lua scripts handle the lower-level picker behavior and robot state management.

## Requirements

### Software
- CoppeliaSim
- Python 3.11 or compatible version
- A configured CoppeliaSim scene containing both robots, the conveyor belt, cameras, and sensors

### Python Libraries

Install the required Python packages:

```bash
pip install numpy scipy opencv-python
pip install coppeliasim-zmqremoteapi-client
pip install ultralytics
```

The vision system also requires the YOLO model weights and any configuration files referenced by the code.

## CoppeliaSim Setup

Before running the Python scripts:

1. Open the project scene in CoppeliaSim.
2. Confirm that RecycleBot and TrashBot are present.
3. Confirm that the conveyor belt, cameras, and LiDAR sensors are configured.
4. Ensure that the Lua scripts required for navigation and picking are attached to the appropriate objects.
5. Verify that the object paths used in `main.py` match the scene hierarchy.
6. Start the simulation.

The Python scripts depend on the expected CoppeliaSim object paths, including:

- `/RecycleBot`
- `/TrashBot`
- `/RecycleBotPicker`
- `/TrashBotPicker`
- `/RecyclePark`
- `/TrashPark`
- `/RecycleBin`
- `/TrashBin`
- `/RecyclePickupPark`
- `/TrashPickupPark`
- `/hoku_script`

The exact paths must match the names in the CoppeliaSim scene.

## Running the Project

1. Open the CoppeliaSim scene.
2. Start the simulation.
3. Activate the Python environment containing the required dependencies.
4. Run the main script from the project directory:

```bash
python main.py
```

The main script launches both robots in separate processes. The vision system detects conveyor belt objects while the robots navigate and perform their assigned pickup and drop-off tasks.

## Robot Workflow

Each robot follows a general task sequence:

1. Waits for the simulation and picker controller to become ready.
2. Navigates to the designated pickup location.
3. Coordinates with the picker controller to collect an item.
4. Travels to the assigned drop-off location.
5. Releases the item into the appropriate bin.
6. Returns to the pickup area.
7. Repeats the process as new items become available.

RecycleBot and TrashBot execute these tasks independently, allowing both robots to operate simultaneously.

## Communication

The system uses the following communication methods:

| Component | Communication |
|---|---|
| Python and CoppeliaSim | ZeroMQ Remote API |
| Python and robot navigation scripts | CoppeliaSim Lua script calls |
| Python and picker controllers | Lua controller functions |
| Vision and picker controllers | Detection data passed through Lua functions |
| Robot processes | Python multiprocessing |

## Notes

- The CoppeliaSim scene must be running before the Python system can operate.
- Object paths and script function names must match the simulation.
- YOLO model weights must be available at the paths specified in the vision code.
- Both robots share the same general navigation and coordination logic, with robot-specific scene handles and targets.
- Navigation and pickup behavior depend on the corresponding Lua scripts being configured correctly.

