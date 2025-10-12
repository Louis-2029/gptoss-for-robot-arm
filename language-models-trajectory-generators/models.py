import numpy as np
import matplotlib.pyplot as plt
import sys
import torch
import config
from PIL import Image
from torchvision import transforms
from torchvision.utils import draw_bounding_boxes, draw_segmentation_masks

from openai import OpenAI

from transformers import pipeline
import gc

sys.path.append("./XMem/")
# sys.path.append("/home/ylu174/research/cv_and_robotics/language-models-trajectory-generators/XMem/")

from XMem.inference.inference_core import InferenceCore
from XMem.inference.interact.interactive_utils import (
    image_to_torch,
    index_numpy_to_one_hot_torch,
    torch_prob_to_numpy_mask,
    overlay_davis,
)

# GPT-OSS model


def get_langsam_output(image, model, segmentation_texts, segmentation_count):
    """
    image: a PIL image
    segmentation_texts: a list of text label
    segmentation_count: an integer
    """
    segmentation_texts = " . ".join(segmentation_texts)
    ## change
    image = [image]
    segmentation_texts = [segmentation_texts]
    # masks, boxes, phrases, logits = model.predict(image, segmentation_texts)
    ## model.predict returns a list with length 1, and the element is a dictionary
    ## the dictionary keys: "scores","boxes","text_labels", "labels", "masks","mask_scores"
    res = model.predict(image, segmentation_texts)[0]
    masks, boxes, phrases, logits = (
        torch.from_numpy(res["masks"]), # a tensor with shape (k, 256, 256)
        torch.from_numpy(res["boxes"]), # a tensor with shape (k, 4)
        segmentation_texts, # a list with text label
        torch.from_numpy(res["scores"]), # a tensor with shape (k, )
    )
    ##

    _, ax = plt.subplots(1, 1 + len(masks), figsize=(5 + (5 * len(masks)), 5))
    [a.axis("off") for a in ax.flatten()]
    ## change
    image=image[0]
    ##
    ax[0].imshow(image)

    for i, (mask, box, phrase) in enumerate(zip(masks, boxes, phrases)):
        ## change: preprocess and change mask to bool
        mask=mask.bool()
        ## 
        to_tensor = transforms.PILToTensor()
        image_tensor = to_tensor(image)
        box = box.unsqueeze(dim=0)
        image_tensor = draw_bounding_boxes(image_tensor, box, colors=["red"], width=3)
        image_tensor = draw_segmentation_masks(
            image_tensor, mask, alpha=0.5, colors=["cyan"]
        )
        to_pil_image = transforms.ToPILImage()
        image_pil = to_pil_image(image_tensor)

        ax[1 + i].imshow(image_pil)
        ax[1 + i].text(
            box[0][0],
            box[0][1] - 15,
            phrase,
            color="red",
            bbox={"facecolor": "white", "edgecolor": "red", "boxstyle": "square"},
        )

    plt.savefig(config.langsam_image_path.format(object=segmentation_count))
    plt.show()

    masks = masks.float()

    return masks, boxes, phrases


def clear_gpu_memory():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()


def ollama_response(new_prompt):

    client = OpenAI(base_url="http://localhost:11434/v1", api_key="ollama")
    response = client.chat.completions.create(
        model="gpt-oss:20b",
        messages=[{"role": "user", "content": new_prompt}],
    )
    return response.choices[0].message.content


def get_chatgpt_output(
    client, model, new_prompt, messages, role, file=sys.stdout
):

    # print(role + ":", file=file)
    # print(new_prompt, file=file)
    messages.append({"role": role, "content": new_prompt})

    # openai model, e.g. gpt-4o, gpt-4-turbo
    if model != "gpt-oss":
        completion = client.chat.completions.create(
            model=model, temperature=0, messages=messages, stream=True
        )

        print("assistant:", file=file)

        new_output = ""

        for chunk in completion:
            chunk_content = chunk.choices[0].delta.content
            finish_reason = chunk.choices[0].finish_reason
            if chunk_content is not None:
                print(chunk_content, end="", file=file)
                new_output += chunk_content
            else:
                print("finish_reason:", finish_reason, file=file)

        messages.append({"role": "assistant", "content": new_output})
    # gpt-oss model
    else:
        # print(messages)
        # pipe=pipeline(
        #     "text-generation",
        #     model="openai/gpt-oss-20b",
        #     dtype="auto",
        #     device_map="auto",
        # )
        # output=pipe(
        #     messages,
        #     max_new_tokens=1000,
        # )
        # output_answer=output[0]["generated_text"][-1]["content"]
        output_answer = ollama_response(messages[-1]["content"])
        messages.append({"role": "assistant", "content": output_answer})
        clear_gpu_memory()
    return messages


def get_xmem_output(model, device, trajectory_length):

    mask = np.array(Image.open(config.xmem_input_path).convert("L"))
    mask = np.unique(mask, return_inverse=True)[1].reshape(mask.shape)
    num_objects = len(np.unique(mask)) - 1

    torch.cuda.empty_cache()

    processor = InferenceCore(model, config.xmem_config)
    processor.set_all_labels(range(1, num_objects + 1))

    masks = []

    with torch.cuda.amp.autocast(enabled=True):

        for i in range(0, trajectory_length + 1, config.xmem_output_every):

            frame = np.array(
                Image.open(config.rgb_image_trajectory_path.format(step=i)).convert(
                    "RGB"
                )
            )

            frame_torch, _ = image_to_torch(frame, device)
            if i == 0:
                mask_torch = index_numpy_to_one_hot_torch(mask, num_objects + 1).to(
                    device
                )
                prediction = processor.step(frame_torch, mask_torch[1:])
            else:
                prediction = processor.step(frame_torch)

            prediction = torch_prob_to_numpy_mask(prediction)
            masks.append(prediction)

            if i % config.xmem_visualise_every == 0:
                visualisation = overlay_davis(frame, prediction)
                output = Image.fromarray(visualisation)
                output.save(config.xmem_output_path.format(step=i))

    return masks
