from PIL import Image, ImageDraw
import torch
import pytest

from mnist.preprocess import preprocess


def test_output_shape():
    img = Image.new("L", (280,280), 0)
    ImageDraw.Draw(img).rectangle((100, 100, 180, 180), fill=255)
    result = preprocess(img)
    assert result.shape == torch.Size([1,1,28,28])


def test_empty_drawing():
    img = Image.new("L", (280,280), 0)
    with pytest.raises(ValueError, match="Empty"):
        result = preprocess(img)

   
def test_color_invert():
    img_black = Image.new("L", (280,280), 0)
    img_white = Image.new("L", (280,280), 255)
    ImageDraw.Draw(img_black).rectangle((100, 100, 180, 180), fill=255)
    ImageDraw.Draw(img_white).rectangle((100, 100, 180, 180), fill=0)
    res_black = preprocess(img_black)
    res_white = preprocess(img_white)
    assert torch.allclose(res_black, res_white)


def test_position():
    img_center = Image.new("L", (280,280), 0)
    img_corner = Image.new("L", (280,280), 0)
    ImageDraw.Draw(img_corner).rectangle((10, 10, 90, 90), fill=255)
    ImageDraw.Draw(img_center).rectangle((100, 100, 180, 180), fill=255)
    res_center = preprocess(img_center)
    res_corner = preprocess(img_corner)
    assert torch.allclose(res_center, res_corner)


def test_size():
    img_small = Image.new("L", (280,280), 0)
    img_big = Image.new("L", (280,280), 0)
    ImageDraw.Draw(img_small).rectangle((120, 120, 140, 140), fill=255)
    ImageDraw.Draw(img_big).rectangle((100, 100, 180, 180), fill=255)
    res_small = preprocess(img_small)
    res_big = preprocess(img_big)
    assert torch.allclose(res_small, res_big)
