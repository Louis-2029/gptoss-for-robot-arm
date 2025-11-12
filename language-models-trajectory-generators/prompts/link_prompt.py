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
1.detect the object, get the position, (x,y,z), and the orientation along shorter side
2.move to the approach position 10cm above the object, namely (x, y, z+0.1)
3.adjust slightly on x,y axis, if needed
3.move down to the object
4.close the gripper
5.move up 30 cm
6.call task_completed
Detect whether the object is grabbed successfully, if yes, call task_completed() to finish the task, 
if not, open the gripper, and adjust the position slightly, then move down to the object again, and close the gripper again

If you think you already finish the task, just generate text without code

Note: 
1. execute_trajectory function takes an input of list, where each element is a list of length 4 instead of 3.
If you failed to grab the object, open the gripper, adjust the location again, and try to grab it again.

Please refer to the following print statement and generate python code covered by ```python ```.
"""