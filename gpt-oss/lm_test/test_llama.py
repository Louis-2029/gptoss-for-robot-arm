# Llama 3.1 8B: https://huggingface.co/meta-llama/Llama-3.1-8B

# import main prompt
import os, sys
if os.path.abspath(os.path.join(os.getcwd(), "../../language-models-trajectory-generators")) not in sys.path:
    sys.path.insert(0,os.path.abspath(os.path.join(os.getcwd(), "../../language-models-trajectory-generators")))

from prompts.main_prompt import MAIN_PROMPT
import config


from transformers import pipeline
import torch
user_input="introduce meta llama to me"

model_id = "meta-llama/Meta-Llama-3.1-8B"
pipe = pipeline(
    "text-generation",
    model=model_id,
    dtype="auto", 
    device_map="auto",
)
command = "pick up a can"
messages = MAIN_PROMPT.replace("[INSERT EE POSITION]", str(config.ee_start_position)).replace("[INSERT TASK]", command)

outputs = pipe(
    messages,
    max_new_tokens=2000,
)

print(outputs[0]["generated_text"])

