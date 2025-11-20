In this new branch, a new problem is defined as here:
```text
In a simulation environment, there is a robot holding a camera and two canned food items. 

Currently the camera is looking at the first canned food and we want the camera to look at the second canned food.

Additionally, integrate another camera beneath the gripper into the program.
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



# Experiments
command: "switch from right above the `master chef can` to right above the `cracker box`"

success rate: 80%(8/10)

success figure:

<img src="./language-models-trajectory-generators/success_switch_camera.png" alt="success_switch_camera" width="200" height="200"/>

## current limitation
the cracker box can't be far away that the camera can't capture it

## Camera
### camera in pybullet environment
input parameters:
- fov: field of view
- aspect: aspect ratio
- near_plane: min depth the camera can see
- far_plane: max depth the camera can see
- camera position: specified in advance, or together with the robot arm
- camera orientation: specified in advance
- initial camera vector: specified in advance
- initial up vector: specified in advance

Then we compute: 
- projection matrix

- rotation matrix

- view matrix

Finally we get the image captured
```pythonc
# derive projection matrix and rotation matrix 
projection_matrix = p.computeProjectionMatrixFOV(fov, aspect, near_plane, far_plane)
rotation_matrix = np.array(p.getMatrixFromQuaternion(camera_orientation_q)).reshape(3, 3)

# compute up vector, camera vector from rotation matrix
camera_vector = rotation_matrix.dot(init_camera_vector)
up_vector = rotation_matrix.dot(init_up_vector)

# projection matrix
proj_mat = p.computeViewMatrix(camera_position, camera_position + camera_vector, up_vector)

# view matrix
view_matrix = p.computeViewMatrix(camera_position, camera_position + camera_vector, up_vector)

# derive the image given both view matrix and projection matrix
image = p.getCameraImage(config.image_width, config.image_height, viewMatrix=view_matrix, projectionMatrix=projection_matrix, renderer=p.ER_BULLET_HARDWARE_OPENGL)

```

### original designed camera

1. head camera

```pythonc -configure.py 
import math
# head camera position and orientation
head_camera_position = [0.0, 1.2, 0.6]

head_camera_orientation_e = [0.0, 3 / 4.5 * math.pi, -math.pi / 2]

# field of view, aspect ratio, min/max depth the camera can see
fov, aspect, near_plane, far_plane = 60, 1.0, 0.01, 100
```

```pythonc -robot.py
camera_position = config.head_camera_position
camera_orientation_q = p.getQuaternionFromEuler(config.head_camera_orientation_e)
```

initial captured image: 
<img src="./img/rgb_image_head.png" alt="head_camera_initial" width="200" height="200"/>

location: fixed, not move with the robot arm

captured image after movement of the robot arm:
<img src="./img/rgb_image_head_move.png" alt="head_camera_after_move" width="200" height="200"/>
2. wrist camera
```pythonc -configure.py
wrist_camera_offset_sawyer = 0.125
```

```pythonc -robot.py
camera_position = list(p.getLinkState(self.id, self.ee_index, computeForwardKinematics=True)[0])
if self.robot == "sawyer":
    camera_position[2] -= config.wrist_camera_offset_sawyer
camera_orientation_q = p.getLinkState(self.id, self.ee_index, computeForwardKinematics=True)[1]
```


initial captured image: 
<img src="./img/rgb_image_wrist.png" alt="head_camera_initial" width="200" height="200"/>

location: flexible, move with the robot arm

captured image after movement of the robot arm:
<img src="./img/rgb_image_wrist_move.png" alt="head_camera_after_move" width="200" height="200"/>

### add an extra camera beneath the gripper
3. bottom camera
designed to be on the same (x,y) position as the wrist camera, but in the opposite looking direction
```pythonc -configure.py
bottom_camera_offset = 0.05
```

```pythonc -robot.py
ee_pos, ee_orient_q = p.getLinkState(self.id, self.ee_index, computeForwardKinematics=True)[:2]

camera_position = list(ee_pos)
camera_position[2] -= config.bottom_camera_offset  # downward offset

camera_orientation_q = p.getQuaternionFromEuler([-math.pi, 0, 0])
```


initial captured image: 
<img src="./img/rgb_image_bottom.png" alt="head_camera_initial" width="200" height="200"/>

location: flexible, move with the robot arm

captured image after movement of the robot arm:
<img src="./img/rgb_image_bottom_move.png" alt="head_camera_after_move" width="200" height="200"/>