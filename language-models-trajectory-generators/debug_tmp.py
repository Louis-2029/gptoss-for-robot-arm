import argparse
import functools
import multiprocessing
import os
import sys
from multiprocessing import Process, Pipe

import openai
import torch
from dotenv import load_dotenv
from lang_sam import LangSAM

import config
import models
from api import API
from config import PROGRESS, ENDC
from env import run_simulation_environment

load_dotenv()

# clear GPU memory

sys.path.append("./XMem/")
print = functools.partial(print, flush=True)

from XMem.model.network import XMem

# set default arguments for parser
sys.argv = ["program_name", "-lm", "gpt-oss", "-r", "sawyer", "-m", "default"]


if __name__ == "__main__":

    openai.api_key = os.getenv("OPENAI_API_KEY")
    client = openai.OpenAI()

    # Parse args, determine language model, robot and mode
    parser = argparse.ArgumentParser(description="Main Program.")
    parser.add_argument("-lm", "--language_model",
                        choices=["gpt-4o", "gpt-4o-mini", "gpt-4-turbo", "gpt-4", "gpt-3.5-turbo", "gpt-oss"],
                        default="gpt-4o", help="select language model")
    parser.add_argument("-r", "--robot", choices=["sawyer", "franka"], default="sawyer", help="select robot")
    parser.add_argument("-m", "--mode", choices=["default", "debug"], default="default", help="select mode to run")
    args = parser.parse_args()

    # Logging
    logger = multiprocessing.log_to_stderr()

    # Device
    if torch.cuda.is_available():
        logger.info("Using GPU.")
        device = torch.device("cuda")
    else:
        logger.info("CUDA not available. Please connect to a GPU instance if possible.")
        device = torch.device("cpu")

    torch.set_grad_enabled(False)

    # Load models
    # LangSAM model: language-conditioned object segmentation, used to detect and
    # segment objects to obtain bounding boxes and provide object poses to the LLM
    langsam_model = LangSAM()

    # XMem model: object tracking model will be used at the end of each task execution for success detection,
    # by obtaining the poses of the relevant objects over the duration of the task execution and providing them
    # to the LLM to determine whether the task was completed successfully or not
    xmem_model = XMem(config.xmem_config, "./XMem/saves/XMem.pth", device).eval().to(device)

    # API set-up
    # check whether it is gpt-oss


    # model_id = "openai/gpt-oss-20b"

    # pipe = pipeline(
    #     "text-generation",
    #     model=model_id,
    #     dtype="auto",
    #     device_map="auto",
    # )
    # clear_gpu_memory()
    main_connection, env_connection = Pipe()
    api = API(args, main_connection, logger, client, langsam_model, xmem_model, device)

    detect_object = api.detect_object
    execute_trajectory = api.execute_trajectory
    open_gripper = api.open_gripper
    close_gripper = api.close_gripper
    task_completed = api.task_completed

    env_process = Process(target=run_simulation_environment, name="EnvProcess", args=[args, env_connection, logger])
    env_process.start()
    [env_connection_message] = main_connection.recv()

    # detect_object("canned food")
    # ====================================================================
    # parameter values
    segmentation_text = "canned food"
    CAPTURE_IMAGES = 1
    # import tmp
    from PIL import Image
    import numpy as np

    ## part of detect_object function
    api.main_connection.send([CAPTURE_IMAGES])
    [head_camera_position, head_camera_orientation_q, wrist_camera_position, wrist_camera_orientation_q,
     env_connection_message] = api.main_connection.recv()
    api.logger.info(env_connection_message)

    api.head_camera_position = head_camera_position
    api.head_camera_orientation_q = head_camera_orientation_q
    api.wrist_camera_position = wrist_camera_position
    api.wrist_camera_orientation_q = wrist_camera_orientation_q

    rgb_image_head = Image.open(config.rgb_image_head_path).convert("RGB")
    depth_image_head = Image.open(config.depth_image_head_path).convert("L")
    depth_array = np.array(depth_image_head) / 255.

    if api.segmentation_count == 0:
        xmem_image = Image.fromarray(np.zeros_like(depth_array)).convert("L")
        xmem_image.save(config.xmem_input_path)

    segmentation_texts = [segmentation_text]

    api.logger.info(PROGRESS + "Segmenting head camera image..." + ENDC)
    # image, gdino model, ["canned food"], 0

    # model_predictions, boxes, segmentation_texts = (models.get_langsam_output(rgb_image_head, api.langsam_model,segmentation_texts,api.segmentation_count))
    ## get_
    model = api.langsam_model
    image = rgb_image_head
    segmentation_texts = " . ".join(segmentation_texts)
    # add
    segmentation_texts = [segmentation_texts]
    image=[image]

    # masks, boxes, phrases, logits = model.predict(image, segmentation_texts)
    res = model.predict(image, segmentation_texts)[0]
    print("res:", res)
    masks, boxes, phrases, logits = res["masks"], res["boxes"], segmentation_texts, res["scores"]
    print(masks, boxes, phrases, logits)
    # gdino_results = model.gdino.predict([image], segmentation_texts, 0.25, 0.3)
    # print("gdino_results:", gdino_results)
