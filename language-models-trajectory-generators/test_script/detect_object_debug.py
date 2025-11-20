import argparse
import functools
import multiprocessing
import os
import sys
import traceback
from contextlib import redirect_stdout
from io import StringIO
from multiprocessing import Process, Pipe

import openai
import torch
from dotenv import load_dotenv
from lang_sam import LangSAM
from transformers import pipeline

import config
import models
from api import API
from config import OK, PROGRESS, FAIL, ENDC
from env import run_simulation_environment
from prompts.error_correction_prompt import ERROR_CORRECTION_PROMPT
from prompts.main_prompt import MAIN_PROMPT
from prompts.print_output_prompt import PRINT_OUTPUT_PROMPT
from prompts.task_failure_prompt import TASK_FAILURE_PROMPT
from prompts.task_summary_prompt import TASK_SUMMARY_PROMPT

load_dotenv()

# clear GPU memory
from utils import clear_gpu_memory

sys.path.append("../XMem/")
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
    use_gpt_oss = True

    model_id = "openai/gpt-oss-20b"

    # pipe = pipeline(
    #     "text-generation",
    #     model=model_id,
    #     dtype="auto",
    #     device_map="auto",
    # )
    clear_gpu_memory()
    main_connection, env_connection = Pipe()
    api = API(args, main_connection, logger, client, langsam_model, xmem_model, device)

    detect_object = api.detect_object
    execute_trajectory = api.execute_trajectory
    open_gripper = api.open_gripper
    close_gripper = api.close_gripper
    task_completed = api.task_completed

    # Start process
    env_process = Process(target=run_simulation_environment, name="EnvProcess", args=[args, env_connection, logger])
    env_process.start()

    [env_connection_message] = main_connection.recv()

    # User input
    command = "pick up the canned food"
    api.command = command

    messages = []

    error = False

    new_prompt = MAIN_PROMPT.replace("[INSERT EE POSITION]", str(config.ee_start_position)).replace("[INSERT TASK]",
                                                                                                    command)
    # edit models.get_chatgpt_output to support gpt-oss
    messages = models.get_chatgpt_output(client, args.language_model, new_prompt, messages, "system", pipe=pipe)
    clear_gpu_memory()

    # test detect_object
    new_prompt = ""
    response = messages[-1]["content"]
    response_li = response.split("```python")  # separate code blocks by ```python
    # check whether the code is working
    if len(response_li) > 1:  # check if there is any code block
        print(f"response length: {len(response_li)}")
        code_block = response_li[1:]  # get all code blocks after the first split

        block_number = 1
        print(f"code block number: {len(code_block)}")
        for block in code_block:
            if not error:
                if len(block.split("```")) > 1:  # check if the block is properly closed
                    code = block.split("```")[0]  # extract the code
                    block_number += 1
                    print("current code extracted:", code)
                    try:
                        f = StringIO()
                        with redirect_stdout(f):
                            exec(code)
                    except Exception:
                        error_message = traceback.format_exc()
                        new_prompt += ERROR_CORRECTION_PROMPT.replace("[INSERT BLOCK NUMBER]",
                                                                      str(block_number)).replace(
                            "[INSERT ERROR MESSAGE]", error_message)
                        new_prompt += "\n"
                        error = True
                    else:
                        s = f.getvalue()
                        error = False
                        if s != "" and len(s) < 2000:
                            new_prompt += PRINT_OUTPUT_PROMPT.replace("[INSERT PRINT STATEMENT OUTPUT]", s)
                            new_prompt += "\n"
                            error = True
                    print("has error:", error)
                    print("current prompt:", new_prompt)

    # Main task execution loop
    generate_code = False
    if generate_code:
        while True:

            while not api.completed_task:

                new_prompt = ""
                response = messages[-1]["content"]
                response_li = response.split("```python")  # separate code blocks by ```python
                # check whether the code is working
                if len(response_li) > 1:  # check if there is any code block

                    code_block = response_li[1:]  # get all code blocks after the first split

                    block_number = 1

                    for block in code_block:
                        if not error:
                            if len(block.split("```")) > 1:  # check if the block is properly closed
                                code = block.split("```")[0]  # extract the code
                                block_number += 1
                                print("current code extracted", code)
                                try:
                                    f = StringIO()
                                    with redirect_stdout(f):
                                        exec(code)
                                except Exception:
                                    error_message = traceback.format_exc()
                                    new_prompt += ERROR_CORRECTION_PROMPT.replace("[INSERT BLOCK NUMBER]",
                                                                                  str(block_number)).replace(
                                        "[INSERT ERROR MESSAGE]", error_message)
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
                        messages = models.get_chatgpt_output(client, args.language_model, new_prompt, messages, "user",
                                                             pipe=pipe)
                        clear_gpu_memory()
                        logger.info(OK + "Finished generating ChatGPT output!" + ENDC)

                        logger.info(PROGRESS + "RETRYING TASK..." + ENDC)

                        new_prompt = MAIN_PROMPT.replace("[INSERT EE POSITION]", str(config.ee_start_position)).replace(
                            "[INSERT TASK]", command)
                        new_prompt += "\n"
                        new_prompt += TASK_FAILURE_PROMPT.replace("[INSERT TASK SUMMARY]", messages[-1]["content"])

                        messages = []

                        error = False

                        logger.info(PROGRESS + "Generating ChatGPT output..." + ENDC)
                        messages = models.get_chatgpt_output(client, args.language_model, new_prompt, messages,
                                                             "system",
                                                             pipe=pipe)
                        clear_gpu_memory()
                        logger.info(OK + "Finished generating ChatGPT output!" + ENDC)

                        api.failed_task = False

                    else:

                        logger.info(PROGRESS + "Generating ChatGPT output..." + ENDC)
                        messages = models.get_chatgpt_output(client, args.language_model, new_prompt, messages, "user",
                                                             pipe=pipe)
                        clear_gpu_memory()
                        logger.info(OK + "Finished generating ChatGPT output!" + ENDC)

                        error = False

            logger.info(OK + "FINISHED TASK!" + ENDC)

            new_prompt = input("Enter a command: ")

            logger.info(PROGRESS + "Generating ChatGPT output..." + ENDC)
            messages = models.get_chatgpt_output(client, args.language_model, new_prompt, messages, "user", pipe=pipe)
            clear_gpu_memory()
            logger.info(OK + "Finished generating ChatGPT output!" + ENDC)

            api.completed_task = False
