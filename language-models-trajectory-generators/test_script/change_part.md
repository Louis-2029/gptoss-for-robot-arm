1.for object detection
models.get_lang_sam() function
Original:  
```python
masks, boxes, phrases, logits = model.predict(image, segmentation_texts)
```
Changed:
```python
res = model.predict(image, segmentation_texts)[0]
masks, boxes, phrases, logits = (
        torch.from_numpy(res["masks"]), # a tensor with shape (k, 256, 256)
        torch.from_numpy(res["boxes"]), # a tensor with shape (k, 4)
        segmentation_texts, # a list with text label
        torch.from_numpy(res["scores"]), # a tensor with shape (k, )
    )
mask=mask.bool()
```

2. for api.trajectory_approach()
add the function(gpt-oss can't define this function)
```python
def trajectory_approach(self,position, height, orientation):
    # Move to the approach position above the canned food
    # approach_position = [position[0], position[1], height]
    if orientation > 0:
        approach_position = [position[0]-0.01, position[1], height]
    else:
        approach_position = [position[0]-0.01, position[1], height]
    trajectory = [
        approach_position + [orientation]
    ] * 100  # 100 points for smooth motion
    return trajectory
```

3. add prompt
prompts.link_prompt.py
```python
LINK_PROMPT = """
Now please generate python code, covered by ```python ```, according to the following print statement output.\n
Notice that you can call the function including:
1. detect_object(object_or_object_part: str) -> None: This function will not return anything, but only print the position, orientation, and dimensions of any object or object part in the environment. This information will be printed for as many instances of the queried object or object part in the environment. If there are multiple objects or object parts to detect, call one function for each object or object part, all before executing any trajectories. The unit is in metres.
2. execute_trajectory(trajectory: list) -> None: This function will execute the list of trajectory points on the robot arm end-effector, and will also not return anything.
3. open_gripper() -> None: This function will open the gripper on the robot arm, and will also not return anything.
4. close_gripper() -> None: This function will close the gripper on the robot arm, and will also not return anything.
5. task_completed() -> None: Call this function only when the task has been completed. This function will also not return anything.
6. trajectory_approach(position: list, height: float, orientation: float): Move to the approach position above the canned food and height, with certain orientation, return the trajectory
basic procedure:
1.detect the object, get the position
2.move to the approach position above the object
3.move down to the object
4.close the gripper
5.move up
Please refer to the following print statement.
Note: execute_trajectory function takes an input of list, where each element is a list of length 4 instead of 3. Don't move too fast, use 200 points for smooth motion.
"""
```

