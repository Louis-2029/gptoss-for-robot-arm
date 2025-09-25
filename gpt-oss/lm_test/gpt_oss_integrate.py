# %%
# import the path of LMTG(Language Models Trajectory Generators)
root_path = (
    "/home/ylu174/research/cv_and_robotics/language-models-trajectory-generators/"
)
import os
import sys

if root_path not in sys.path:
    sys.path.insert(0, root_path)
if root_path + "XMem/" not in sys.path:
    sys.path.append(root_path + "XMem/")

# set argument for parser
sys.argv = ["program_name", "-lm", "gpt-oss", "-r", "sawyer", "-m", "default"]

# import necessary libraries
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

load_dotenv(
    "/home/ylu174/research/cv_and_robotics/language-models-trajectory-generators/.env"
)
from utils import clear_gpu_memory
from XMem.model.network import XMem

print = functools.partial(print, flush=True)

# %%
# set openai api key
openai.api_key = os.getenv("OPENAI_API_KEY")
client = openai.OpenAI()

# set parser arguments for language model, robot and mode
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
    "-r", "--robot", choices=["sawyer", "franka"], default="sawyer", help="select robot"
)
parser.add_argument(
    "-m",
    "--mode",
    choices=["default", "debug"],
    default="default",
    help="select mode to run",
)
args = parser.parse_args()
print(args.language_model, args.robot, args.mode)
# logging settings
logger = multiprocessing.log_to_stderr()
logger.setLevel(logging.INFO)

# Device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
logger.info(f"Using device: {device}")
torch.set_grad_enabled(False)

# %%
# LangSAM model
langsam_model = LangSAM()

xmem_model = (
    XMem(config.xmem_config, root_path + "XMem/saves/XMem.pth", device)
    .eval()
    .to(device)
)
clear_gpu_memory()

# %%
# load the model
use_gpt_oss = args.language_model == "gpt-oss"
pipe = None

if use_gpt_oss:
    model_id = "openai/gpt-oss-20b"

    pipe = pipeline(
        "text-generation",
        model=model_id,
        dtype="auto",
        device_map="auto",
    )
    clear_gpu_memory()

# configure the environment and API
main_connection, env_connection = Pipe()
api = API(args, main_connection, logger, client, langsam_model, xmem_model, device)

detect_object = api.detect_object
execute_trajectory = api.execute_trajectory
open_gripper = api.open_gripper
close_gripper = api.close_gripper
task_completed = api.task_completed


# %% start the environment process
env_process = Process(target=run_simulation_environment, name="EnvProcess", args=[args, env_connection, logger])
env_process.start()

[env_connection_message] = main_connection.recv()
logger.info(env_connection_message)

# User input
command = input("Enter a command: ")
api.command = command

# %%
