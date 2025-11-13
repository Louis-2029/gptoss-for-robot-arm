import numpy as np
from PIL import Image
from PIL import ImageDraw

import matplotlib.pyplot as plt
from lang_sam.models.gdino import GDINO
from lang_sam.models.sam import SAM
from lang_sam.models.utils import DEVICE
from lang_sam import LangSAM

if __name__ == '__main__':

    model = LangSAM()
    image = Image.open("../images/rgb_image_head.png").convert("RGB")
    images = [image]
    out = model.predict(
        images,
        ["can_food"],
    )
    print(out)

    # Show original image
    plt.figure(figsize=(12, 4))
    plt.subplot(1, 3, 1)
    plt.imshow(image)
    plt.title("Original Image")
    plt.axis("off")

    # Image with bounding boxes
    image_with_boxes = image.copy()
    draw = ImageDraw.Draw(image_with_boxes)
    for box in out[0]['boxes']:
        box = box.tolist()  # convert tensor to list
        draw.rectangle(box, outline="red", width=3)
    plt.subplot(1, 3, 2)
    plt.imshow(image_with_boxes)
    plt.title("Bounding Boxes")
    plt.axis("off")

    # Image with segmentation mask
    mask = out[0]['masks'][0]  # assuming mask is a numpy array, shape (H, W)
    mask_img = np.array(image).copy()
    mask_bool = mask.astype(bool)
    mask_img[mask_bool] = [0, 255, 0]  # overlay green where mask is True
    plt.subplot(1, 3, 3)
    plt.imshow(mask_img)
    plt.title("Segmentation Mask")
    plt.axis("off")

    plt.tight_layout()
    plt.show()