from utils import format_txt
from transformers import pipeline
import gc
import torch

def output_answer(user_input):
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
        max_new_tokens=200,
    )
    
    return outputs[0]["generated_text"][1]["content"]

if __name__ == "__main__":
    while True:
        user_input = input("Enter your question (or 'exit' to quit): ")
        if user_input.lower() == 'exit':
            break
        answer = output_answer(user_input)
        print(format_txt(answer))
        # clear GPU memory
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()