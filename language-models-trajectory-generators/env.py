import time

import numpy as np
import pybullet as p
import pybullet_data
from PIL import Image

import config
from config import (CAPTURE_IMAGES, ADD_BOUNDING_CUBES, ADD_TRAJECTORY_POINTS, EXECUTE_TRAJECTORY,
                    OPEN_GRIPPER, CLOSE_GRIPPER, TASK_COMPLETED, RESET_ENVIRONMENT, SAVE_IMAGE_WITH_NAME)
from config import OK, PROGRESS, ENDC
from robot import Robot


class Environment:

    def __init__(self, args):

        self.mode = args.mode

    def load(self):

        p.resetDebugVisualizerCamera(config.camera_distance, config.camera_yaw, config.camera_pitch, config.camera_target_position)

        # load first canned food-master chef can
        object_start_position = config.object_start_position_1
        object_start_orientation_q = p.getQuaternionFromEuler(config.object_start_orientation_e_1)
        p.loadURDF("ycb_assets/002_master_chef_can.urdf", object_start_position, object_start_orientation_q, useFixedBase=False, globalScaling=config.global_scaling)

        # load second canned food-cracker box
        object_start_position = config.object_start_position_2
        object_start_orientation_q = p.getQuaternionFromEuler(config.object_start_orientation_e_2)
        p.loadURDF("ycb_assets/003_cracker_box.urdf", object_start_position, object_start_orientation_q,
                   useFixedBase=False, globalScaling=config.global_scaling)

        if self.mode == "default":

            p.configureDebugVisualizer(p.COV_ENABLE_GUI, 0)
            p.configureDebugVisualizer(p.COV_ENABLE_SHADOWS, 0)



    def update(self):

        p.stepSimulation()
        time.sleep(config.control_dt)



def run_simulation_environment(args, env_connection, logger):

    # Environment set-up
    logger.info(PROGRESS + "Setting up environment..." + ENDC)

    physics_client = p.connect(p.GUI)
    # physics_client = p.connect(p.DIRECT) # Use this for non-graphical version
    p.setAdditionalSearchPath(pybullet_data.getDataPath())
    p.setGravity(0, 0, -9.81)
    p.loadURDF("plane.urdf")
    # p.loadURDF("plane_transparent.urdf")

    env = Environment(args)
    env.load()

    robot = Robot(args)
    robot.move(env, robot.ee_start_position, robot.ee_start_orientation_e, gripper_open=True, is_trajectory=False)

    env_connection_message = OK + "Finished setting up environment!" + ENDC
    env_connection.send([env_connection_message])
    # save_last_pybullet_image("./experiment_result/image/test_start.png")
    while True:

        if env_connection.poll():

            env_connection_received = env_connection.recv()

            if env_connection_received[0] == CAPTURE_IMAGES:

                _, _ = robot.get_camera_image("head", env, save_camera_image=True, rgb_image_path=config.rgb_image_trajectory_path.format(step=0), depth_image_path=config.depth_image_trajectory_path.format(step=0))
                head_camera_position, head_camera_orientation_q = robot.get_camera_image("head", env, save_camera_image=True, rgb_image_path=config.rgb_image_head_path, depth_image_path=config.depth_image_head_path)
                wrist_camera_position, wrist_camera_orientation_q = robot.get_camera_image("wrist", env, save_camera_image=True, rgb_image_path=config.rgb_image_wrist_path, depth_image_path=config.depth_image_wrist_path)
                # add the camera beneath the gripper
                bottom_camera_position, bottom_camera_orientation_q = robot.get_camera_image("bottom", env,
                                                                                             save_camera_image=True,
                                                                                             rgb_image_path=config.rgb_image_bottom_path,
                                                                                             depth_image_path=config.depth_image_bottom_path)

                env_connection_message = OK + "Finished capturing head camera image!" + ENDC
                # env_connection.send([head_camera_position, head_camera_orientation_q, wrist_camera_position, wrist_camera_orientation_q, env_connection_message])
                env_connection.send([head_camera_position, head_camera_orientation_q, wrist_camera_position, wrist_camera_orientation_q, bottom_camera_position, bottom_camera_orientation_q, env_connection_message])

            elif env_connection_received[0] == ADD_BOUNDING_CUBES:

                bounding_cubes_world_coordinates = env_connection_received[1]

                for bounding_cube_world_coordinates in bounding_cubes_world_coordinates:
                    p.addUserDebugLine(bounding_cube_world_coordinates[0], bounding_cube_world_coordinates[1], [0, 1, 0], lifeTime=0)
                    p.addUserDebugLine(bounding_cube_world_coordinates[1], bounding_cube_world_coordinates[2], [0, 1, 0], lifeTime=0)
                    p.addUserDebugLine(bounding_cube_world_coordinates[2], bounding_cube_world_coordinates[3], [0, 1, 0], lifeTime=0)
                    p.addUserDebugLine(bounding_cube_world_coordinates[3], bounding_cube_world_coordinates[0], [0, 1, 0], lifeTime=0)
                    p.addUserDebugLine(bounding_cube_world_coordinates[5], bounding_cube_world_coordinates[6], [0, 1, 0], lifeTime=0)
                    p.addUserDebugLine(bounding_cube_world_coordinates[6], bounding_cube_world_coordinates[7], [0, 1, 0], lifeTime=0)
                    p.addUserDebugLine(bounding_cube_world_coordinates[7], bounding_cube_world_coordinates[8], [0, 1, 0], lifeTime=0)
                    p.addUserDebugLine(bounding_cube_world_coordinates[8], bounding_cube_world_coordinates[5], [0, 1, 0], lifeTime=0)
                    p.addUserDebugLine(bounding_cube_world_coordinates[0], bounding_cube_world_coordinates[5], [0, 1, 0], lifeTime=0)
                    p.addUserDebugLine(bounding_cube_world_coordinates[1], bounding_cube_world_coordinates[6], [0, 1, 0], lifeTime=0)
                    p.addUserDebugLine(bounding_cube_world_coordinates[2], bounding_cube_world_coordinates[7], [0, 1, 0], lifeTime=0)
                    p.addUserDebugLine(bounding_cube_world_coordinates[3], bounding_cube_world_coordinates[8], [0, 1, 0], lifeTime=0)
                    p.addUserDebugPoints(bounding_cube_world_coordinates, [[0, 1, 0]] * len(bounding_cube_world_coordinates), pointSize=5, lifeTime=0)

                env_connection_message = OK + "Finished adding bounding cubes to the environment!" + ENDC
                env_connection.send([env_connection_message])

            elif env_connection_received[0] == ADD_TRAJECTORY_POINTS:

                trajectory = env_connection_received[1]
                print(f"Adding trajectory points: {trajectory[0]}...")
                trajectory_points = [point[:3] for point in trajectory]
                p.addUserDebugPoints(trajectory_points, [[0, 1, 1]] * len(trajectory_points), pointSize=5, lifeTime=0)

                logger.info(OK + "Finished adding trajectory points to the environment!" + ENDC)

            elif env_connection_received[0] == EXECUTE_TRAJECTORY:

                trajectory = env_connection_received[1]
                print(f"current executable trajectory: {trajectory[0]}...")
                for point in trajectory:
                    robot.move(env, point[:3], np.array(robot.ee_start_orientation_e) + np.array([0, 0, point[3]]), gripper_open=robot.gripper_open, is_trajectory=True)

                for _ in range(100):
                    env.update()

                logger.info(OK + "Finished executing generated trajectory!" + ENDC)

            elif env_connection_received[0] == OPEN_GRIPPER:

                ee_current_position = p.getLinkState(robot.id, robot.ee_index, computeForwardKinematics=True)[0]
                ee_current_orientation_q = p.getLinkState(robot.id, robot.ee_index, computeForwardKinematics=True)[1]
                ee_current_orientation_e = p.getEulerFromQuaternion(ee_current_orientation_q)

                robot.move(env, ee_current_position, ee_current_orientation_e, gripper_open=True, is_trajectory=False)

                robot.gripper_open = True

                logger.info(OK + "Finished opening gripper!" + ENDC)

            elif env_connection_received[0] == CLOSE_GRIPPER:

                ee_current_position = p.getLinkState(robot.id, robot.ee_index, computeForwardKinematics=True)[0]
                ee_current_orientation_q = p.getLinkState(robot.id, robot.ee_index, computeForwardKinematics=True)[1]
                ee_current_orientation_e = p.getEulerFromQuaternion(ee_current_orientation_q)

                robot.move(env, ee_current_position, ee_current_orientation_e, gripper_open=False, is_trajectory=False)

                robot.gripper_open = False

                logger.info(OK + "Finished closing gripper!" + ENDC)

            elif env_connection_received[0] == TASK_COMPLETED:

                env_connection_message = OK + "Finished executing all generated trajectories!" + ENDC
                env_connection.send([env_connection_message])
                # save_last_pybullet_image()

            elif env_connection_received[0] == RESET_ENVIRONMENT:

                robot.move(env, robot.ee_start_position, robot.ee_start_orientation_e, gripper_open=True, is_trajectory=False)
                robot.gripper_open = True
                robot.trajectory_step = 1

                for _ in range(100):
                    env.update()

                env_connection_message = OK + "Finished resetting environment!" + ENDC
                env_connection.send([env_connection_message])
            elif env_connection_received[0] == SAVE_IMAGE_WITH_NAME:

                filename = env_connection_received[1]
                save_last_pybullet_image(filename=filename)
                env_connection_message = OK + f"Finished saving image as {filename}!" + ENDC
                env_connection.send([env_connection_message])

        env.update()


def save_last_pybullet_image(filename="last_image.png", width=640, height=480):
    view_matrix = p.computeViewMatrixFromYawPitchRoll(
        cameraTargetPosition=[0, 0, 0],
        distance=1.5,
        yaw=50,
        pitch=-35,
        roll=0,
        upAxisIndex=2,
    )

    projection_matrix = p.computeProjectionMatrixFOV(
        fov=60,
        aspect=width / height,
        nearVal=0.1,
        farVal=100,
    )

    img_arr = p.getCameraImage(
        width=width,
        height=height,
        viewMatrix=view_matrix,
        projectionMatrix=projection_matrix,
        renderer=p.ER_BULLET_HARDWARE_OPENGL,  # or p.ER_TINY_RENDERER
    )

    # img_arr[2] is the color image (BGRA)
    img_data = img_arr[2]  # raw image data, BGRA format

    # Convert to proper numpy array with uint8 type
    rgb_array = np.reshape(np.uint8(img_data), (height, width, 4))[:, :, :3]  # Drop alpha
    # rgb_array = rgb_array[:, :, ::-1]  # BGR → RGB

    image = Image.fromarray(rgb_array)
    image.save(filename)
    print(f"✅ Saved PyBullet image to: {filename}")