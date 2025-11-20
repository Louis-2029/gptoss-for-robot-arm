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
from prompts.link_prompt import LINK_PROMPT
from transformers import pipeline
from config import OK, PROGRESS, FAIL, ENDC
from dotenv import load_dotenv
load_dotenv()
from utils import format_text, clear_image

# clear GPU memory
from utils import clear_gpu_memory
sys.path.append("../XMem/")
print = functools.partial(print, flush=True)

from XMem.model.network import XMem

# set default arguments for parser
sys.argv = ["program_name", "-lm", "gpt-oss", "-r", "sawyer", "-m", "default"]

def gpt_iter(i,new_prompt,messages,client,args,error):
    print("new prompt:", new_prompt)
    messages = models.get_chatgpt_output(client, args.language_model, new_prompt, messages, "system")
    new_prompt = ""
    if len(messages[-1]["content"].split("```python")) > 1:
        print("current message:", messages[-1]["content"])
        code_block = messages[-1]["content"].split("```python")
        print("code_block:", code_block)
        block_number = 0

        for i,block in enumerate(code_block):
            print(f"block {i}: ")
            print(format_text(block))
            print("="*20)
            
            if not error:
                if len(block.split("```")) > 1:
                    code = block.split("```")[0]
                    block_number += 1

                    f = StringIO()
                    with redirect_stdout(f):
                        exec(code)
                    s = f.getvalue()
                    print("s:", s)
                    if s != "" and len(s) < 2000:
                        new_prompt += PRINT_OUTPUT_PROMPT.replace("[INSERT PRINT STATEMENT OUTPUT]", s)
                        new_prompt += "\n"
                        error = True
    new_prompt=PRINT_OUTPUT_PROMPT.replace("[INSERT PRINT STATEMENT OUTPUT]", s)
    print(f"finish step {i}")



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

    main_connection, env_connection = Pipe()
    api = API(args, main_connection, logger, client, langsam_model, xmem_model, device)

    detect_object = api.detect_object
    execute_trajectory = api.execute_trajectory
    open_gripper = api.open_gripper
    close_gripper = api.close_gripper
    task_completed = api.task_completed
    trajectory_approach = api.trajectory_approach
    env_process = Process(
        target=run_simulation_environment,
        name="EnvProcess",
        args=[args, env_connection, logger],
    )
    env_process.start()
    [env_connection_message] = main_connection.recv()

  

    command = "pick up the canned food"
    api.command = command

    # Main task execution loop
    messages = []

    error = False
    clear_image()
    print("images cleared")
    # 1. detect object
    new_prompt = MAIN_PROMPT.replace("[INSERT EE POSITION]", str(config.ee_start_position)).replace("[INSERT TASK]", command)

    messages = models.get_chatgpt_output(client, args.language_model, new_prompt, messages, "system")
    
    new_prompt = ""

    if len(messages[-1]["content"].split("```python")) > 1:
        # print("current message:", messages[-1]["content"])
        code_block = messages[-1]["content"].split("```python")
        # print("code_block:", code_block)
        block_number = 0

        for i,block in enumerate(code_block):
            # print(f"block {i}: ")
            # print(format_text(block))
            # print("="*20)
            if len(block.split("```")) > 1:
                code = block.split("```")[0]
                block_number += 1

                try:
                    f = StringIO()
                    with redirect_stdout(f):
                        exec(code)
                        
                except Exception: # if the code raises an error
                    error_message = traceback.format_exc()
                    new_prompt += ERROR_CORRECTION_PROMPT.replace(
                        "[INSERT BLOCK NUMBER]", str(block_number)
                    ).replace("[INSERT ERROR MESSAGE]", error_message)
                    new_prompt += "\n"
                else: # if the code runs without error
                    s = f.getvalue()
                    print("s:", s)
                    if s != "" and len(s) < 2000:
                        new_prompt = LINK_PROMPT
                        new_prompt += PRINT_OUTPUT_PROMPT.replace("[INSERT PRINT STATEMENT OUTPUT]", s)
                        new_prompt += "\n"

    print("finish detecting object, step 1 is done")
    
    
    # 2. execute trajectory
    print("new prompt:", new_prompt)
    messages = models.get_chatgpt_output(client, args.language_model, new_prompt, messages, "system")
    new_prompt = ""
    print("messages:\n",messages[-1]["content"])
    if len(messages[-1]["content"].split("```python")) > 1:
        print("current message:", messages[-1]["content"])
        code_block = messages[-1]["content"].split("```python")
        # print("code_block:", code_block)
        block_number = 0

        for i,block in enumerate(code_block):
            print(f"block {i}: ")
            print("="*50)
            print(format_text(block))
            print("="*50)
            
            if len(block.split("```")) > 1: # if there is python code 
                code = block.split("```")[0]
                block_number += 1

                try:
                    f = StringIO()
                    with redirect_stdout(f):
                        exec(code)
                except Exception: # if the code raises an error
                    error_message = traceback.format_exc()
                    new_prompt += ERROR_CORRECTION_PROMPT.replace(
                        "[INSERT BLOCK NUMBER]", str(block_number)
                    ).replace("[INSERT ERROR MESSAGE]", error_message)
                    new_prompt += "\n"
                else: # if the code runs without error
                    s = f.getvalue()
                    print("s:", s)
                    if s != "" and len(s) < 2000:
                        new_prompt += LINK_PROMPT
                        new_prompt += PRINT_OUTPUT_PROMPT.replace("[INSERT PRINT STATEMENT OUTPUT]", s)
                        new_prompt += "\n"
    
    print("finish step 2, execute trajectory")
    
    # 2. execute trajectory
    print("new prompt:", new_prompt)
    messages = models.get_chatgpt_output(client, args.language_model, new_prompt, messages, "system")
    new_prompt = ""
    print("messages:\n",messages[-1]["content"])
    if len(messages[-1]["content"].split("```python")) > 1:
        print("current message:", messages[-1]["content"])
        code_block = messages[-1]["content"].split("```python")
        # print("code_block:", code_block)
        block_number = 0

        for i,block in enumerate(code_block):
            print(f"block {i}: ")
            print("="*50)
            print(format_text(block))
            print("="*50)
            
            if len(block.split("```")) > 1: # if there is python code 
                code = block.split("```")[0]
                block_number += 1

                try:
                    f = StringIO()
                    with redirect_stdout(f):
                        exec(code)
                except Exception: # if the code raises an error
                    error_message = traceback.format_exc()
                    new_prompt += ERROR_CORRECTION_PROMPT.replace(
                        "[INSERT BLOCK NUMBER]", str(block_number)
                    ).replace("[INSERT ERROR MESSAGE]", error_message)
                    new_prompt += "\n"
                else: # if the code runs without error
                    s = f.getvalue()
                    print("s:", s)
                    if s != "" and len(s) < 2000:
                        new_prompt += LINK_PROMPT
                        new_prompt += PRINT_OUTPUT_PROMPT.replace("[INSERT PRINT STATEMENT OUTPUT]", s)
                        new_prompt += "\n"
    
    print("finish step 3, execute trajectory")