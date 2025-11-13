LINK_PROMPT = """
Notice that you can call the function including:
1. detect_object(object_or_object_part: str) -> None: This function will not return anything, but only print the position, orientation, and dimensions of any object or object part in the environment. This information will be printed for as many instances of the queried object or object part in the environment. If there are multiple objects or object parts to detect, call one function for each object or object part, all before executing any trajectories. The unit is in metres.
2. trajectory_approach(position: list, height: float, orientation: float, adj_x: float, adj_y: float, motion_points: int): 
Move to the approach position above the canned food and height, with certain orientation, return the trajectory
3. execute_trajectory(trajectory: list) -> None: This function will execute the list of trajectory points on the robot arm end-effector, and will also not return anything.
4. open_gripper() -> None: This function will open the gripper on the robot arm, and will also not return anything.
5. close_gripper() -> None: This function will close the gripper on the robot arm, and will also not return anything.
6. task_completed() -> None: Call this function only when the task has been completed. This function will also not return anything.

basic procedure:
1. generate ```python detect_object("cracker_box")``` 
2. generate ```python trajectory_approach(cracker_box_position, approach_height, orientation)```
3. generate ```python execute_trajectory(trajectory)```

for instance:
you get the cracker_box_position and orientation by calling detect_object("cracker can")
trajectory_1 = trajectory_approach(
    cracker_box_position, approach_height, orientation,
)

execute_trajectory(trajectory_1)
"""