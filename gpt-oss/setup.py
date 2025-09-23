from utils import format_txt
from transformers import pipeline
import gc
import torch
from utils import clear_gpu_memory

import os, sys
if os.path.abspath(os.path.join(os.getcwd(), "../language-models-trajectory-generators")) not in sys.path:
    sys.path.insert(0,os.path.abspath(os.path.join(os.getcwd(), "../language-models-trajectory-generators"))) 
from prompts.main_prompt import MAIN_PROMPT

def output_answer_gpt_oss(user_input):
    model_id = "openai/gpt-oss-20b"
    pipe = pipeline(
        "text-generation",
        model=model_id,
        dtype="auto", 
        device_map="auto",
)

    messages = [
        {"role": "user", "content": user_input},
    ]
    
    outputs = pipe(
        messages,
        max_new_tokens=2000,
    )
    return outputs[0]["generated_text"][1]["content"]

def output_answer_llama(user_input):
    model_id = "meta-llama/Meta-Llama-3.1-8B"
    pipe = pipeline(
        "text-generation",
        model=model_id,
        dtype="auto", 
        device_map="auto",
)

    messages = user_input
    
    outputs = pipe(
        messages,
        max_new_tokens=2000,
    )
    return outputs[0]["generated_text"]




if __name__ == "__main__":
    # while True:
    while True:
        user_input = input("Enter your extra instruction (or 'exit' to quit): ")
        # user_input = MAIN_PROMPT
        # model_id="openai/gpt-oss-20b"
        # model_id="meta-llama/Meta-Llama-3.1-8B"
        if user_input.lower() == 'exit':
            break
        current_prompt = "main instruction:\n" + MAIN_PROMPT # + "\n" + "user extra instruction:\n" + user_input
        # Llama
        
        answer = output_answer_llama(current_prompt)
        # answer = output_answer_llama("tell me what is llama")
        # answer = output_answer_llama("Write a comprehensive essay exploring the impact of artificial intelligence on modern society. Discuss the historical development of AI, its current applications in various industries (such as healthcare, education, transportation, and entertainment), and the ethical considerations that arise from its widespread adoption. Analyze both the positive and negative consequences of AI integration, including its effects on employment, privacy, and human relationships. Conclude with your thoughts on the future of AI and how society can best prepare for the challenges and opportunities it presents. Aim for a thorough, nuanced discussion with examples, arguments, and counterarguments, and ensure your essay is at least 1000 words long.")
        print("Answer:")
        print("="*50)
        print(format_txt(answer))
        # clear GPU memory
        clear_gpu_memory()