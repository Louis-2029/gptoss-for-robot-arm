# gemma 7B:

# import main prompt
import os, sys
if os.path.abspath(os.path.join(os.getcwd(), "../../language-models-trajectory-generators")) not in sys.path:
    sys.path.insert(0,os.path.abspath(os.path.join(os.getcwd(), "../../language-models-trajectory-generators")))

from prompts.main_prompt import MAIN_PROMPT
import config


# pip install accelerate
from transformers import AutoTokenizer, AutoModelForCausalLM

tokenizer = AutoTokenizer.from_pretrained("google/gemma-7b")
model = AutoModelForCausalLM.from_pretrained("google/gemma-7b", device_map="auto")

command = "pick up a can"

# input_text = "Write me a poem about Machine Learning."
input_text = MAIN_PROMPT.replace("[INSERT EE POSITION]", str(config.ee_start_position)).replace("[INSERT TASK]", command)
input_ids = tokenizer(input_text, return_tensors="pt").to("cuda")

outputs = model.generate(**input_ids)
print(tokenizer.decode(outputs[0]))
