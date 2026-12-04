"""Black-image detection used to catch the GTX 16xx / fp16 diffusion bug."""

from pathlib import Path

from PIL import Image, ImageDraw

from app.utils import image_is_black, image_stats


def test_pure_black_is_detected(tmp_path: Path):
    path = tmp_path / "black.png"
    Image.new("RGB", (512, 288), (0, 0, 0)).save(path)
    assert image_is_black(path)
    mean, std = image_stats(path)
    assert mean < 1 and std < 1


def test_near_black_is_detected(tmp_path: Path):
    path = tmp_path / "near.png"
    Image.new("RGB", (64, 64), (1, 1, 2)).save(path)
    assert image_is_black(path)


def test_dark_but_valid_image_is_not_black(tmp_path: Path):
    path = tmp_path / "night.png"
    img = Image.new("RGB", (256, 256), (12, 16, 40))
    draw = ImageDraw.Draw(img)
    draw.ellipse([60, 60, 190, 190], fill=(220, 210, 180))  # a moon
    img.save(path)
    assert not image_is_black(path)


def test_colourful_image_is_not_black(tmp_path: Path):
    path = tmp_path / "colour.png"
    img = Image.new("RGB", (128, 72), (30, 120, 200))
    ImageDraw.Draw(img).rectangle([10, 10, 60, 40], fill=(240, 200, 40))
    img.save(path)
    assert not image_is_black(path)


def test_gradient_placeholder_is_not_black(tmp_path: Path):
    path = tmp_path / "gradient.png"
    img = Image.new("RGB", (128, 128))
    pixels = img.load()
    for y in range(128):
        for x in range(128):
            pixels[x, y] = (x * 2, y, 120)
    img.save(path)
    assert not image_is_black(path)


def test_missing_or_corrupt_file_counts_as_black(tmp_path: Path):
    assert image_is_black(tmp_path / "missing.png")
    broken = tmp_path / "broken.png"
    broken.write_bytes(b"not an image")
    assert image_is_black(broken)


def test_grayscale_input_supported(tmp_path: Path):
    path = tmp_path / "gray.png"
    Image.new("L", (32, 32), 128).save(path)
    assert not image_is_black(path)
