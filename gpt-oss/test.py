# clear memory
import os
import torch
from utils import format_txt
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

messages = [
    {"role": "user", "content": "Introduce Kawhi Leonard to me. I love and admire him so much."},
]

outputs = pipe(
    messages,
    max_new_tokens=2000,
)
# print(outputs[0]["generated_text"][-1])
user_input=outputs[0]["generated_text"][0]
model_output=outputs[0]["generated_text"][1]
answer=model_output["content"]
# with open("setup_ans.txt", "w") as f:
#     f.write(format_txt(answer))

print(format_txt(answer))    