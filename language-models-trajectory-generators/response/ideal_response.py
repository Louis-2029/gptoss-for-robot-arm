IDEAL_RESPONSE={}
CORREPONDING_OUTPUT={}

IDEAL_RESPONSE[1]="""
The best place for the gripper to grasp a can is one of its lateral edges – the side of the can is usually about 8 cm in diameter, which matches the gripper’s maximum side length of 0.08 m.  
Below is the Python call to detect the canned food in the environment and print its properties.

```python
# Detect the canned food in the workspace
# The function returns a list: [width, length, height, orientation]
canned_food_info = detect_object("canned food")

# Print the detection result for later use
print(f"Detected canned food: {canned_food_info}")
```

After receiving the printed output, we can proceed with selecting the specific object and planning the pick‑up trajectory.
"""
CORREPONDING_OUTPUT[1]="""
 Predicting 1 masks Predicted 1 masks Position of canned food: [0.176,
0.562, 0.057] Dimensions: Width: 0.071 Length: 0.076 Height: 0.109
Orientation along shorter side (width): 0.168 Orientation along longer side
(length): -1.403 Detected canned food: [(0.071, 0.076, 0.109, 0.168)]
"""

IDEAL_RESPONSE[2]="""
```python
# 1. Detect the canned food  (this will print the position, orientation and dimensions)
detect_object("canned food")

# 2. Define constants extracted from the detection output
x, y, z = canned_food_info[0][0], canned_food_info[0][1], canned_food_info[0][2]          # Cartesian position of the object (metres)
orientation = canned_food_info[0][3]                  # Orientation along the shorter side (radians)
adj_x, adj_y = 0.0, 0.0              # Small adjustment if needed
motion_points = 20                   # Number of interpolation points for the trajectory

# 3. Compute the approach trajectory – 10 cm above the object
approach_height_above = z + 0.10           # 0.157 m
traj_approach = trajectory_approach(
    position=[x, y, z],
    height=approach_height_above,
    orientation=orientation,
    adj_x=adj_x,
    adj_y=adj_y,
    motion_points=motion_points
)

# 4. Execute the approach trajectory
execute_trajectory(traj_approach)

# 5. Move straight down to the object surface
traj_to_object = trajectory_approach(
    position=[x, y, approach_height_above],
    height=z,                     # Move to the object's top surface
    orientation=orientation,
    adj_x=adj_x,
    adj_y=adj_y,
    motion_points=motion_points
)
execute_trajectory(traj_to_object)

# 6. Close the gripper to grasp the canned food
close_gripper()

# 7. Lift the object 30 cm (0.3 m) upward
lift_height = z + 0.30            # 0.357 m
traj_lift = trajectory_approach(
    position=[x, y, z],
    height=lift_height,
    orientation=orientation,
    adj_x=adj_x,
    adj_y=adj_y,
    motion_points=motion_points
)
execute_trajectory(traj_lift)

# 8. Task completed
api.completed_task = True
```
"""
CORREPONDING_OUTPUT[2]="""
 Predicting 1 masks Predicted 1 masks Position of canned food: [0.176,
0.562, 0.057] Dimensions: Width: 0.071 Length: 0.076 Height: 0.109
Orientation along shorter side (width): 0.168 Orientation along longer side
(length): -1.403
"""

IDEAL_RESPONSE[3]=""


IDEAL_RESPONSE[4]=""


IDEAL_RESPONSE[5]=""