import os
# set only one GPU as visible
os.environ["CUDA_VISIBLE_DEVICES"] = "0"

import math
import openai
import torch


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
from prompts.link_prompt import LINK_PROMPT
from transformers import pipeline
from config import OK, PROGRESS, FAIL, ENDC
from dotenv import load_dotenv

load_dotenv()

import time

# clear GPU memory
from utils import clear_gpu_memory, clear_image, format_text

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
    logger.setLevel(logging.INFO)

    # Device
    if torch.cuda.is_available():
        logger.info("Using GPU.")
        device = torch.device("cuda")
        print("Visible GPUs:", torch.cuda.device_count())
        print("GPU Name:", torch.cuda.get_device_name(0))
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
    # use_gpt_oss = args.language_model == "gpt-oss"
    # pipe=None

    # if use_gpt_oss:
    #     model_id = "openai/gpt-oss-20b"

    #     pipe = pipeline(
    #         "text-generation",
    #         model=model_id,
    #         dtype="auto",
    #         device_map="auto",
    #     )
    #     clear_gpu_memory()
    main_connection, env_connection = Pipe()
    api = API(args, main_connection, logger, client, langsam_model, xmem_model, device)

    detect_object = api.detect_object
    execute_trajectory = api.execute_trajectory
    open_gripper = api.open_gripper
    close_gripper = api.close_gripper
    task_completed = api.task_completed
    trajectory_approach = api.trajectory_approach
    # Start process
    env_process = Process(
        target=run_simulation_environment,
        name="EnvProcess",
        args=[args, env_connection, logger],
    )
    env_process.start()

    [env_connection_message] = main_connection.recv()
    logger.info(env_connection_message)

    # User input
    # command = input("Enter a command: ")
    time_start=time.time()
    print(f"start time: {time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(time_start))}")
    command = "let robot arm turn to right above the red box"
    api.command = command

    # Main task execution loop
    logger.info(PROGRESS + "STARTING TASK..." + ENDC)

    messages = []

    error = False
    current_height = 0
    # print("current height: ", current_height)
    new_prompt = MAIN_PROMPT.replace(
        "[INSERT EE POSITION]", str(config.ee_start_position)
    ).replace("[INSERT TASK]", command)

    logger.info(PROGRESS + "Generating ChatGPT output..." + ENDC)

    # edit models.get_chatgpt_output to support gpt-oss
    t_gpt_start = time.time()
    print(f"gpt start time: {time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(t_gpt_start))}")
    messages = models.get_chatgpt_output(
        client, args.language_model, new_prompt, messages, "system"
    )
    t_gpt_end = time.time()
    # print(f"gpt end time: {time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(t_gpt_end))}")
    # print(f"gpt total time: {t_gpt_end - t_gpt_start:.2f} seconds")
    # clear_gpu_memory()
    clear_image()
    # print(messages)
    # print(len(messages[-1]["content"]))
    logger.info(OK + "Finished generating ChatGPT output!" + ENDC)

    while True:

        while not api.completed_task:
            # test whether can is lifted
            # print("current height: ", current_height)
            # if current_height > 0.2:
            #     error = False
            #     api.completed_task = True
            #     api.failed_task = False
            #     task_completed()
            #     break
            messages=models.get_chatgpt_output(
                client, args.language_model, new_prompt, messages, "system"
            )
            # print(f"current prompt:\n{format_text(new_prompt)}")
            new_prompt = ""
            # if len(messages[-1]["content"].split("```python")) <= 1:
            #     print("No code generated. Please try again.")
            #     continue
            # check whether the code is working
            print(messages[-1]["content"])
            if len(messages[-1]["content"].split("```python")) > 1:

                code_block = messages[-1]["content"].split("```python")

                block_number = 0

                for i, block in enumerate(code_block):
                    print(f"block {i}: ")
                    print(format_text(block))
                    print("=" * 50)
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
                                new_prompt += ERROR_CORRECTION_PROMPT.replace(
                                    "[INSERT BLOCK NUMBER]", str(block_number)
                                ).replace("[INSERT ERROR MESSAGE]", error_message)
                                new_prompt += "\n"
                                error = True
                            else:
                                s = f.getvalue()
                                error = False
                                print("current code output:\n", format_text(s))
                                if s != "" and len(s) < 2000:
                                    new_prompt += LINK_PROMPT
                                    new_prompt += PRINT_OUTPUT_PROMPT.replace(
                                        "[INSERT PRINT STATEMENT OUTPUT]", s
                                    )
                                    new_prompt += "\n"
                                    error = True
            # test whether can is lifted
            # current_height = detect_object("canned food")[0][2]
            # if current_height > 0.2:
            #     print("current height: ", current_height)
            #     error=False
            #     api.completed_task = True
            #     api.failed_task = False
            #     task_completed()
            #     break

            # code is working, but task failed
            if error:

                api.completed_task = False
                api.failed_task = False

            # code is not working, modify it
            if not api.completed_task:

                if api.failed_task:

                    logger.info(
                        FAIL
                        + "FAILED TASK! Generating summary of the task execution attempt..."
                        + ENDC
                    )

                    new_prompt += TASK_SUMMARY_PROMPT
                    new_prompt += "\n"

                    logger.info(PROGRESS + "Generating ChatGPT output..." + ENDC)
                    messages = models.get_chatgpt_output(
                        client, args.language_model, new_prompt, messages, "user"
                    )
                    # clear_gpu_memory()
                    logger.info(OK + "Finished generating ChatGPT output!" + ENDC)

                    logger.info(PROGRESS + "RETRYING TASK..." + ENDC)

                    new_prompt = MAIN_PROMPT.replace(
                        "[INSERT EE POSITION]", str(config.ee_start_position)
                    ).replace("[INSERT TASK]", command)
                    new_prompt += "\n"
                    new_prompt += TASK_FAILURE_PROMPT.replace(
                        "[INSERT TASK SUMMARY]", messages[-1]["content"]
                    )

                    messages = []

                    error = False

                    logger.info(PROGRESS + "Generating ChatGPT output..." + ENDC)
                    messages = models.get_chatgpt_output(
                        client, args.language_model, new_prompt, messages, "system"
                    )
                    clear_gpu_memory()
                    logger.info(OK + "Finished generating ChatGPT output!" + ENDC)

                    api.failed_task = False

                else:

                    logger.info(PROGRESS + "Generating ChatGPT output..." + ENDC)
                    new_prompt = LINK_PROMPT if new_prompt == "" else new_prompt
                    messages = models.get_chatgpt_output(
                        client, args.language_model, new_prompt, messages, "user"
                    )
                    # clear_gpu_memory()
                    logger.info(OK + "Finished generating ChatGPT output!" + ENDC)

                    error = False

        logger.info(OK + "FINISHED TASK!" + ENDC)
        time_end=time.time()
        print(f"end time: {time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(time_end))}")
        print(f"total time: {time_end-time_start:.2f} seconds")

        new_prompt = input("Enter a command: ")

        logger.info(PROGRESS + "Generating ChatGPT output..." + ENDC)
        messages = models.get_chatgpt_output(
            client, args.language_model, new_prompt, messages, "user"
        )
        clear_gpu_memory()
        logger.info(OK + "Finished generating ChatGPT output!" + ENDC)

        api.completed_task = False