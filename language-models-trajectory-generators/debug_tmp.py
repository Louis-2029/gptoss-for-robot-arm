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
    use_gpt_oss = True

    model_id = "openai/gpt-oss-20b"

    pipe = pipeline(
        "text-generation",
        model=model_id,
        dtype="auto",
        device_map="auto",
    )
    clear_gpu_memory()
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

    detect_object("canned food")