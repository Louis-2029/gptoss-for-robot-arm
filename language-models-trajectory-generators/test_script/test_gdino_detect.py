"""
demo for gdino detect image
"""


import torch
from PIL import Image
from PIL import ImageDraw
from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor
import matplotlib.pyplot as plt

from lang_sam.models.utils import DEVICE
from lang_sam.models.gdino import GDINO


if __name__ == '__main__':

    gdino = GDINO()
    gdino.build_model()
    image_name="rgb_image_head.png"
    images = [
        Image.open("../images/"+image_name).convert("RGB"),
    ]

    out = gdino.predict(
        images,
        ["canned food"],
        0.3,
        0.25,
    )
    print(out)

    image = images[0]
    # Show original image
    # plt.figure(figsize=(8, 4))
    # plt.subplot(1, 2, 1)
    # plt.imshow(image)
    # plt.title("Original Image")
    # plt.axis("off")
    #
    # # Draw bounding boxes on a copy
    # image_with_boxes = image.copy()
    # draw = ImageDraw.Draw(image_with_boxes)
    # for box in out[0]['boxes']:  # assuming out['boxes'] is a list of [x1, y1, x2, y2]
    #     box = box.tolist()  # convert tensor to list
    #     draw.rectangle(box, outline="red", width=3)
    # #
    # # # Show image with bounding boxes
    # plt.subplot(1, 2, 2)
    # plt.imshow(image_with_boxes)
    # plt.title("Detected Objects")
    # plt.axis("off")
    # plt.tight_layout()
    # plt.show()