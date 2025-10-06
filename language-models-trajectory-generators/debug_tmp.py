import math
import openai
import torch
import os
import sys
import argparse
import traceback
import multiprocessing
import logging
import functools
import models
import config
from numpy import pi
from lang_sam import LangSAM
from multiprocessing import Process, Pipe
from io import StringIO
from contextlib import redirect_stdout
from api import API
from env import run_simulation_environment
from prompts.main_prompt import MAIN_PROMPT
from prompts.error_correction_prompt import ERROR_CORRECTION_PROMPT
from prompts.print_output_prompt import PRINT_OUTPUT_PROMPT
from prompts.task_failure_prompt import TASK_FAILURE_PROMPT
from prompts.task_summary_prompt import TASK_SUMMARY_PROMPT
from transformers import pipeline
from config import OK, PROGRESS, FAIL, ENDC
from dotenv import load_dotenv
load_dotenv()

# clear GPU memory
from utils import clear_gpu_memory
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
    parser.add_argument(
        "-lm",
        "--language_model",
        choices=[
            "gpt-4o",
            "gpt-4o-mini",
            "gpt-4-turbo",
            "gpt-4",
            "gpt-3.5-turbo",
            "gpt-oss",
        ],
        default="gpt-4o",
        help="select language model",
    )
    parser.add_argument(
        "-r",
        "--robot",
        choices=["sawyer", "franka"],
        default="sawyer",
        help="select robot",
    )
    parser.add_argument(
        "-m",
        "--mode",
        choices=["default", "debug"],
        default="default",
        help="select mode to run",
    )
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
    xmem_model = (
        XMem(config.xmem_config, "./XMem/saves/XMem.pth", device).eval().to(device)
    )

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

    env_process = Process(
        target=run_simulation_environment,
        name="EnvProcess",
        args=[args, env_connection, logger],
    )
    env_process.start()
    [env_connection_message] = main_connection.recv()

    # test detect_object function
    # detect_object("canned_food")
    # ====================================================================
    # parameter values
    # segmentation_text = "canned_food"
    # CAPTURE_IMAGES = 1
    # # import tmp
    # from PIL import Image
    # import numpy as np

    # ## code of detect_object
    # api.main_connection.send([CAPTURE_IMAGES])
    # [
    #     head_camera_position,
    #     head_camera_orientation_q,
    #     wrist_camera_position,
    #     wrist_camera_orientation_q,
    #     env_connection_message,
    # ] = api.main_connection.recv()
    # api.logger.info(env_connection_message)

    # api.head_camera_position = head_camera_position
    # api.head_camera_orientation_q = head_camera_orientation_q
    # api.wrist_camera_position = wrist_camera_position
    # api.wrist_camera_orientation_q = wrist_camera_orientation_q

    # rgb_image_head = Image.open(config.rgb_image_head_path).convert("RGB")
    # depth_image_head = Image.open(config.depth_image_head_path).convert("L")
    # depth_array = np.array(depth_image_head) / 255.0

    # if api.segmentation_count == 0:
    #     xmem_image = Image.fromarray(np.zeros_like(depth_array)).convert("L")
    #     xmem_image.save(config.xmem_input_path)

    # segmentation_texts = [segmentation_text]

    # api.logger.info(PROGRESS + "Segmenting head camera image..." + ENDC)
    # # image, gdino model, ["canned food"], 0

    # # derive masks, bounding boxes and text labels from LangSAM model
    # model_predictions, boxes, segmentation_texts = models.get_langsam_output(
    #     rgb_image_head, api.langsam_model, segmentation_texts, api.segmentation_count
    # )
    ### code for get_langsam_output
    # model = api.langsam_model
    # image = rgb_image_head
    # segmentation_texts = " . ".join(segmentation_texts)
    # # add
    # segmentation_texts = [segmentation_texts]
    # image=[image]

    # # masks, boxes, phrases, logits = model.predict(image, segmentation_texts)
    # res = model.predict(image, segmentation_texts)[0] # a dictionary
    # print("res:", res)
    # masks, boxes, phrases, logits = res["masks"], res["boxes"], segmentation_texts, res["scores"]
    # masks=torch.from_numpy(masks)
    # boxes=torch.from_numpy(boxes)
    # logits=torch.from_numpy(logits)
    
    # print("="*20)
    # print("masks:", masks)
    # print("boxes:", boxes)
    # print("phrases:", phrases)
    # print("logits:", logits)
    # print("="*20)

    # gdino_results = model.gdino.predict(image, segmentation_texts, 0.25, 0.3)
    # print("gdino_results:", gdino_results)

    # import matplotlib.pyplot as plt
    # _, ax = plt.subplots(1, 1 + len(masks), figsize=(5 + (5 * len(masks)), 5))
    # [a.axis("off") for a in ax.flatten()]
    # image=image[0]
    # ax[0].imshow(image)
    # from torchvision import transforms
    # from torchvision.utils import draw_bounding_boxes, draw_segmentation_masks
    # for i, (mask, box, phrase) in enumerate(zip(masks, boxes, phrases)):
    #     to_tensor = transforms.PILToTensor()
    #     image_tensor = to_tensor(image)
    #     box = torch.tensor(box, dtype=torch.float32)
    #     mask = torch.tensor(mask, dtype=torch.bool)
    #     box = box.unsqueeze(dim=0)
    #     image_tensor = draw_bounding_boxes(image_tensor, box, colors=["red"], width=3)
    #     image_tensor = draw_segmentation_masks(image_tensor, mask, alpha=0.5, colors=["cyan"])
    #     to_pil_image = transforms.ToPILImage()
    #     image_pil = to_pil_image(image_tensor)

    #     ax[1 + i].imshow(image_pil)
    #     ax[1 + i].text(box[0][0], box[0][1] - 15, phrase, color="red", bbox={"facecolor":"white", "edgecolor":"red", "boxstyle":"square"})

    # segmentation_count=api.segmentation_count
    # plt.savefig(config.langsam_image_path.format(object=segmentation_count))
    # plt.show()
    # masks=torch.tensor(masks)
    # masks = masks.float()
    # model_predictions, boxes, segmentation_texts = masks, boxes, phrases
    ### end code for get_langsam_output
    
    ## continue detect_object
    # import matplotlib.pyplot as plt
    # import numpy as np
    # import sys
    # import torch
    # import math
    # import config
    # import models
    # import utils
    # from PIL import Image
    # from prompts.success_detection_prompt import SUCCESS_DETECTION_PROMPT
    # from config import OK, PROGRESS, FAIL, ENDC
    # from config import (
    #     CAPTURE_IMAGES,
    #     ADD_BOUNDING_CUBES,
    #     ADD_TRAJECTORY_POINTS,
    #     EXECUTE_TRAJECTORY,
    #     OPEN_GRIPPER,
    #     CLOSE_GRIPPER,
    #     TASK_COMPLETED,
    #     RESET_ENVIRONMENT,
    # )

    # api.logger.info(OK + "Finished segmenting head camera image!" + ENDC)

    # masks = utils.get_segmentation_mask(
    #     model_predictions, config.segmentation_threshold
    # )


    # bounding_cubes_world_coordinates, bounding_cubes_orientations = (
    #     utils.get_bounding_cube_from_point_cloud(
    #         rgb_image_head,
    #         masks,
    #         depth_array,
    #         api.head_camera_position,
    #         api.head_camera_orientation_q,
    #         api.segmentation_count,
    #     )
    # )

    # utils.save_xmem_image(masks)

    # api.segmentation_texts.extend(segmentation_texts)

    # api.logger.info(PROGRESS + "Adding bounding cubes to the environment..." + ENDC)
    # api.main_connection.send([ADD_BOUNDING_CUBES, bounding_cubes_world_coordinates])
    # [env_connection_message] = api.main_connection.recv()
    # api.logger.info(env_connection_message)

    # for i, bounding_cube_world_coordinates in enumerate(
    #     bounding_cubes_world_coordinates
    # ):

    #     bounding_cube_world_coordinates[4][2] -= config.bounding_cube_depth_offset

    #     object_width = np.around(
    #         np.linalg.norm(
    #             bounding_cube_world_coordinates[1] - bounding_cube_world_coordinates[0]
    #         ),
    #         3,
    #     )
    #     object_length = np.around(
    #         np.linalg.norm(
    #             bounding_cube_world_coordinates[2] - bounding_cube_world_coordinates[1]
    #         ),
    #         3,
    #     )
    #     object_height = np.around(
    #         np.linalg.norm(
    #             bounding_cube_world_coordinates[5] - bounding_cube_world_coordinates[0]
    #         ),
    #         3,
    #     )

    #     print(
    #         "Position of " + segmentation_texts[i] + ":",
    #         list(np.around(bounding_cube_world_coordinates[4], 3)),
    #     )

    #     print("Dimensions:")
    #     print("Width:", object_width)
    #     print("Length:", object_length)
    #     print("Height:", object_height)

    #     if object_width < object_length:
    #         print(
    #             "Orientation along shorter side (width):",
    #             np.around(bounding_cubes_orientations[i][0], 3),
    #         )
    #         print(
    #             "Orientation along longer side (length):",
    #             np.around(bounding_cubes_orientations[i][1], 3),
    #             "\n",
    #         )
    #     else:
    #         print(
    #             "Orientation along shorter side (length):",
    #             np.around(bounding_cubes_orientations[i][1], 3),
    #         )
    #         print(
    #             "Orientation along longer side (width):",
    #             np.around(bounding_cubes_orientations[i][0], 3),
    #             "\n",
    #         )

    # api.segmentation_count += 1
    # end detect_object

    command = "pick up the canned food"
    api.command = command

    # Main task execution loop
    messages = []

    error = False

    new_prompt = MAIN_PROMPT.replace("[INSERT EE POSITION]", str(config.ee_start_position)).replace("[INSERT TASK]", command)

    logger.info(PROGRESS + "Generating ChatGPT output..." + ENDC)
    
    # edit models.get_chatgpt_output to support gpt-oss
    messages = models.get_chatgpt_output(client, args.language_model, new_prompt, messages, "system")
    clear_gpu_memory()
    print(messages)
    logger.info(OK + "Finished generating ChatGPT output!" + ENDC)

    while True:

        while not api.completed_task:

            new_prompt = ""
            # check whether the code is working
            if len(messages[-1]["content"].split("```python")) > 1:

                code_block = messages[-1]["content"].split("```python")

                block_number = 0

                for block in code_block:
                    if not error:
                        if len(block.split("```")) > 1:
                            code = block.split("```")[0]
                            block_number += 1
                            try:
                                f = StringIO()
                                with redirect_stdout(f):
                                    exec(code)
                            except Exception:
                                error_message = traceback.format_exc()
                                new_prompt += ERROR_CORRECTION_PROMPT.replace("[INSERT BLOCK NUMBER]", str(block_number)).replace("[INSERT ERROR MESSAGE]", error_message)
                                new_prompt += "\n"
                                error = True
                            else:
                                s = f.getvalue()
                                error = False
                                if s != "" and len(s) < 2000:
                                    new_prompt += PRINT_OUTPUT_PROMPT.replace("[INSERT PRINT STATEMENT OUTPUT]", s)
                                    new_prompt += "\n"
                                    error = True

            if error:

                api.completed_task = False
                api.failed_task = False
            # code is not working, modify it
            if not api.completed_task:

                if api.failed_task:

                    logger.info(FAIL + "FAILED TASK! Generating summary of the task execution attempt..." + ENDC)
                    
                    new_prompt += TASK_SUMMARY_PROMPT
                    new_prompt += "\n"

                    logger.info(PROGRESS + "Generating ChatGPT output..." + ENDC)
                    messages = models.get_chatgpt_output(client, args.language_model, new_prompt, messages, "user")
                    clear_gpu_memory()
                    logger.info(OK + "Finished generating ChatGPT output!" + ENDC)

                    logger.info(PROGRESS + "RETRYING TASK..." + ENDC)

                    new_prompt = MAIN_PROMPT.replace("[INSERT EE POSITION]", str(config.ee_start_position)).replace("[INSERT TASK]", command)
                    new_prompt += "\n"
                    new_prompt += TASK_FAILURE_PROMPT.replace("[INSERT TASK SUMMARY]", messages[-1]["content"])

                    messages = []

                    error = False

                    logger.info(PROGRESS + "Generating ChatGPT output..." + ENDC)
                    messages = models.get_chatgpt_output(client, args.language_model, new_prompt, messages, "system")
                    clear_gpu_memory()
                    logger.info(OK + "Finished generating ChatGPT output!" + ENDC)

                    api.failed_task = False

                else:

                    logger.info(PROGRESS + "Generating ChatGPT output..." + ENDC)
                    messages = models.get_chatgpt_output(client, args.language_model, new_prompt, messages, "user")
                    clear_gpu_memory()
                    logger.info(OK + "Finished generating ChatGPT output!" + ENDC)

                    error = False

        logger.info(OK + "FINISHED TASK!" + ENDC)

        new_prompt = input("Enter a command: ")

        logger.info(PROGRESS + "Generating ChatGPT output..." + ENDC)
        messages = models.get_chatgpt_output(client, args.language_model, new_prompt, messages, "user")
        clear_gpu_memory()
        logger.info(OK + "Finished generating ChatGPT output!" + ENDC)

        api.completed_task = False

