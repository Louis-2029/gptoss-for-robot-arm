# gpt-oss-20b: https://huggingface.co/openai/gpt-oss-20b

# clear memory
import sys, os
import torch
# import main prompt
from util_func import format_txt

if os.path.abspath(os.path.join(os.getcwd(), "../../language-models-trajectory-generators")) not in sys.path:
    sys.path.insert(0,os.path.abspath(os.path.join(os.getcwd(), "../../language-models-trajectory-generators")))

from prompts.main_prompt import MAIN_PROMPT
import config


# os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
# torch.cuda.empty_cache()
# torch.cuda.ipc_collect()
from transformers import pipeline
model_id = "openai/gpt-oss-20b"
# print("Loading model on GPU...")
pipe = pipeline(
    "text-generation",
    model=model_id,
    # torch_dtype="auto", 
    dtype="auto", 
    
    device_map="auto",
)
command="pick up the can"
new_prompt = MAIN_PROMPT.replace("[INSERT EE POSITION]", str(config.ee_start_position)).replace("[INSERT TASK]", command)


messages = [
    # {"role": "user", "content": "Introduce Kawhi Leonard to me. I love and admire him so much."},
    # {"role": "system", "content": new_prompt},
    {"role": "system", "content": "generate sample python code to compute hanoi tower, with analysis and encapsulate code by ```python ```"},
]

outputs = pipe(
    messages,
    # max_new_tokens=2000,
    max_new_tokens=2000,
)
# print(outputs[0]["generated_text"][-1])
user_input=outputs[0]["generated_text"][0]
model_output=outputs[0]["generated_text"][1]
answer=model_output["content"]
# with open("setup_ans.txt", "w") as f:
#     f.write(format_txt(answer))

print(format_txt(answer))
if len(answer.split("```python"))>1:
    code_block=answer.split("```python")
    print(code_block)
    block_num=0
