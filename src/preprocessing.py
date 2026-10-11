"""
preprocessing.py
----------------
Image preprocessing shared by training and inference.

Training and inference MUST use the same pipeline, otherwise the model scores
images that look nothing like what it learned from. The pipeline is:

    1. Normalise the PIL image to 8-bit RGB (EXIF rotation, first animation
       frame, transparency flattened onto white, 16-bit and CMYK handled).
    2. Centre-crop to a square.
    3. Downsample to the dataset's native resolution (`source_size`; CIFAKE
       images are 32x32). For dataset images this is a no-op. For a 12 MP
       photo uploaded to the web app it means the model judges the same kind
       of low-resolution thumbnail it was trained on.
    4. Upsample to the network input size (`input_size`) and apply ImageNet
       normalisation.
"""

import numpy as np
import torchvision.transforms as transforms
from PIL import Image, ImageOps
from torchvision.transforms import InterpolationMode

from src.config import IMAGENET_MEAN, IMAGENET_STD


def to_rgb(image):
    """Returns an 8-bit RGB copy of any PIL image."""
    if getattr(image, "is_animated", False):
        image.seek(0)
    image = ImageOps.exif_transpose(image)

    if image.mode in ("I;16", "I;16B", "I;16L", "I", "F"):
        # High bit-depth greyscale: rescale to 0-255 instead of clipping.
        arr = np.asarray(image, dtype=np.float64)
        lo, hi = float(arr.min()), float(arr.max())
        arr = (arr - lo) * (255.0 / (hi - lo)) if hi > lo else np.zeros_like(arr)
        image = Image.fromarray(arr.astype(np.uint8), mode="L")

    if image.mode == "P":
        image = image.convert("RGBA")
    if image.mode in ("RGBA", "LA"):
        background = Image.new("RGB", image.size, (255, 255, 255))
        background.paste(image.convert("RGBA"), mask=image.convert("RGBA").getchannel("A"))
        return background
    if image.mode != "RGB":
        image = image.convert("RGB")
    return image


def center_square(image):
    """Centre-crops a PIL image to a square."""
    w, h = image.size
    if w == h:
        return image
    side = min(w, h)
    left = (w - side) // 2
    top  = (h - side) // 2
    return image.crop((left, top, left + side, top + side))


def model_view(image, source_size):
    """
    The low-resolution square the classifier actually judges (steps 1-3).
    Exposed so the UI can show users exactly what the model saw.
    """
    image = center_square(to_rgb(image))
    return image.resize((source_size, source_size), Image.Resampling.BILINEAR, reducing_gap=None)


class ModelView:
    """Picklable transform wrapper around model_view (DataLoader workers on Windows need this)."""

    def __init__(self, source_size):
        self.source_size = source_size

    def __call__(self, image):
        return model_view(image, self.source_size)


def build_transform(input_size, source_size, mean=IMAGENET_MEAN, std=IMAGENET_STD):
    """PIL image -> normalised float tensor of shape (3, input_size, input_size)."""
    return transforms.Compose([
        ModelView(source_size),
        transforms.Resize((input_size, input_size), interpolation=InterpolationMode.BILINEAR),
        transforms.ToTensor(),
        transforms.Normalize(list(mean), list(std)),
    ])
