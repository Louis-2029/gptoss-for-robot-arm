In this new branch, a new problem is defined as here:
```text
In a simulation environment, there is a robot holding a camera and two canned food items. Currently the camera is looking at the first canned food and we want the camera to look at the second canned food.
```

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

initial position: [-0.1, 0.6, 0.1]

image: [0.1, -0.3, 0.3]

<img src="./language-models-trajectory-generators/ycb_assets/003_cracker_box/google_16k/texture_map.png" alt="master_chef_can" width="200" height="200"/>

## Robot
robot type: remain the same as the sawyer robot in the original code

path: "./language-models-trajectory-generators/sawyer_robot/sawyer_description/urdf/sawyer.urdf"

initial position: together with the first canned food(master_chef_can) at [-0.1, 0.6, 0.55]

# Experiments
command: "switch from right above the `master chef can` to right above the `cracker box`"

success rate: 

success figure:

<img src="./language-models-trajectory-generators/success_switch_camera.png" alt="success_switch_camera" width="200" height="200"/>

## current limitation
the cracker box can't be far away that the camera can't capture it