import io

import numpy as np
import pytest
import torch
from PIL import Image

from src.preprocessing import build_transform, center_square, model_view, to_rgb
from tests.conftest import make_image


@pytest.mark.parametrize("mode", ["RGB", "RGBA", "L", "P", "CMYK", "I;16"])
def test_to_rgb_handles_common_modes(mode):
    out = to_rgb(make_image((20, 10), mode))
    assert out.mode == "RGB"
    assert out.size == (20, 10)


def test_to_rgb_flattens_transparency_onto_white():
    img = Image.new("RGBA", (4, 4), (255, 0, 0, 0))   # fully transparent red
    assert to_rgb(img).getpixel((0, 0)) == (255, 255, 255)


def test_to_rgb_rescales_16bit_instead_of_clipping():
    arr = np.linspace(0, 65535, 64, dtype=np.uint16).reshape(8, 8)
    out = np.asarray(to_rgb(Image.fromarray(arr)))
    assert out.min() == 0 and out.max() == 255
    assert len(np.unique(out[:, :, 0])) > 32   # gradient survives, not saturated to white


def test_to_rgb_applies_exif_orientation():
    img = make_image((30, 10))
    exif = Image.Exif()
    exif[0x0112] = 6                            # rotate 90° on display
    buf = io.BytesIO()
    img.save(buf, format="JPEG", exif=exif)
    with Image.open(io.BytesIO(buf.getvalue())) as loaded:
        assert to_rgb(loaded).size == (10, 30)


def test_center_square_crops_middle():
    img = Image.new("RGB", (30, 10))
    img.paste((255, 0, 0), (10, 0, 20, 10))      # red square in the middle
    sq = center_square(img)
    assert sq.size == (10, 10)
    assert sq.getpixel((5, 5)) == (255, 0, 0)


def test_model_view_matches_source_resolution():
    assert model_view(make_image((640, 480)), 32).size == (32, 32)


def test_transform_output_shape_and_normalisation():
    tensor = build_transform(64, 32)(make_image((100, 80)))
    assert tensor.shape == (3, 64, 64)
    assert tensor.dtype == torch.float32
    assert -3 < tensor.min() and tensor.max() < 3


def test_transform_is_deterministic():
    t = build_transform(64, 32)
    img = make_image((50, 50))
    assert torch.equal(t(img), t(img))


def test_large_image_is_judged_at_dataset_resolution():
    """A high-res image and its 32px thumbnail must produce identical model inputs."""
    t = build_transform(64, 32)
    big = make_image((256, 256), seed=3)
    thumb = big.resize((32, 32), Image.Resampling.BILINEAR)
    assert torch.allclose(t(big), t(thumb), atol=1e-6)
