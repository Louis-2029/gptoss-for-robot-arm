In this new branch, a new problem is defined as here:
```text
In a simulation environment, there is a robot holding a camera and two canned food items. Currently the camera is looking at the first canned food and we want the camera to look at the second canned food.
```

specific task: Implement the whole process

Camera direction: defined as right below the gripper(top view), like the following:

<img src="./language-models-trajectory-generators/top_view.png" alt="camera_direction" width="200" height="200"/>

## initialize
```bash
touch .env
OPENAI_API_KEY=""
cd language-model-trajectory-generation
mkdir XMem/saves
mkdir -p images/trajectory
wget -P XMem/saves https://github.com/hkchengrex/XMem/releases/download/v1.0/XMem.pth

```

# Simulation Environment 
initial image:

<img src="./language-models-trajectory-generators/initial_scene.png" alt="initial_env" width="200" height="200"/>

## Environment ground plane
path: ~/language-model-trajectory-generation/env.py
```python
import pybullet_data, os
import pybullet as p

urdf_path = pybullet_data.getDataPath()  # '/home/ylu174/Anaconda3/envs/LLM_traj/lib/python3.11/site-packages/pybullet_data'
p.setAdditionalSearchPath(pybullet_data.getDataPath())
p.loadURDF("plane.urdf")

```
We can change the floor by modifying the urdf file here.

## objects
### first object: master_chef_can
path: "~/language-model-trajectory-generation/ycb_assets/002_master_chef_can.urdf"

initial position: [-0.1, 0.6, 0.1]

image: 

<img src="./language-models-trajectory-generators/ycb_assets/002_master_chef_can/google_16k/texture_map.png" alt="master_chef_can" width="200" height="200"/>

### second object: cracker_box
path: "~/language-model-trajectory-generation/ycb_assets/003_cracker_box.urdf"

initial position: [0.2, 0.4, 0.1]

image: [0.1, -0.3, 0.3]

<img src="./language-models-trajectory-generators/ycb_assets/003_cracker_box/google_16k/texture_map.png" alt="master_chef_can" width="200" height="200"/>

## Robot
robot type: remain the same as the sawyer robot in the original code

path: "./language-models-trajectory-generators/sawyer_robot/sawyer_description/urdf/sawyer.urdf"

initial position: together with the first canned food(master_chef_can) at [-0.1, 0.6, 0.55]

## Camera
it is in the same camera setting as the original code

head_camera_position = [0.0, 1.2, 0.6]

head_camera_orientation_e = [0.0, 3 / 4.5 * math.pi, -math.pi / 2]

camera_distance = 0.8

camera_yaw = 225.0

camera_pitch = -30.0

camera_target_position = [0.0, 0.6, 0.3]

wrist_camera_offset_sawyer = 0.125

# Experiments
command: "switch from right above the `master chef can` to right above the `cracker box`"

success rate: 80%(8/10)

success figure:

<img src="./language-models-trajectory-generators/success_switch_camera.png" alt="success_switch_camera" width="200" height="200"/>

## current limitation
the cracker box can't be far away that the camera can't capture it

## add an extra camera
task: Add an extra camera beneath the gripper to represent the robot arm's point of view
### camera in pybullet environment
- projection matrix
- view matrix

original camera:
- head camera
- wrist camera

added camera: bottom
- bottom camera
