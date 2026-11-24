import torch
import io
import numpy as np

from PIL import Image, ImageOps
from mnist.data import transform


def preprocess(contents):
    img = Image.open(io.BytesIO(contents))
    img = img.convert("L")
    if np.array(img).mean() > 127.5:
        img = ImageOps.invert(img)

    bbox_dim = img.getbbox()
    if bbox_dim is None:
        raise ValueError("Empty drawing. Draw a single digit.")

    bbox = img.crop(bbox_dim)
    width = bbox_dim[2] - bbox_dim[0]
    height = bbox_dim[3] - bbox_dim[1]
    resize_ratio = 20 / max(height,width)
    new_width = int(max(round(width * resize_ratio,0),1))
    new_height = int(max(round(height * resize_ratio,0),1))

    bbox = bbox.resize(size = (new_width, new_height), 
                       resample = Image.Resampling.LANCZOS)

    position = ((28 - new_width) // 2, (28 - new_height) // 2)
    new_img = Image.new(size = [28,28], color = 0, mode = "L")
    new_img.paste(bbox, position)

    new_img = transform(new_img)
    new_img = torch.unsqueeze(new_img, 0)

    return new_img