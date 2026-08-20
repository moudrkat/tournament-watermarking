"""Derive paper textures from photographs of a real newspaper.

Two things are taken from the photograph, and deliberately only two:

  * a **tone map** -- the stains, damp blooms, creases and shadows, taken at a
    resolution so low that no glyph survives it. This is what makes the page
    look like paper rather than a gradient.
No legible text is extracted, and none is reproduced: the tone map is built from
an image reduced to ~68px across, where body copy is well under a pixel tall and
has already averaged away to flat grey. The script asserts this before writing.

The sheet's torn *outline* is deliberately not taken from the photograph. In this
source the ground is dry grass, and measures the same colour as the paper
(green-dominance -14.3 against -14.1) while the ink measures as dark as the
ground -- so neither brightness nor hue separates them, and a flood fill leaks
through the inked areas. The page keeps its generated deckle edge instead.
"""

from __future__ import annotations

import pathlib
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

SRC = pathlib.Path.home() / "Downloads"
OUT = pathlib.Path(__file__).resolve().parents[1] / "static"


def load(name: str) -> Image.Image:
    matches = sorted(SRC.glob(name))
    if not matches:
        sys.exit(f"no photo matching {name} in {SRC}")
    return Image.open(matches[0]).convert("RGB")


def paper_mask(img: Image.Image, work: int = 760) -> np.ndarray:
    """Separate the sheet from the ground it is lying on.

    The paper is bright and warm; grass and soil are darker and greener. A
    warmth-weighted brightness separates them cleanly enough that a blur and a
    threshold finish the job.
    """
    small = img.resize((work, int(work * img.height / img.width)), Image.LANCZOS)
    a = np.asarray(small).astype(np.float32)
    r, g, b = a[..., 0], a[..., 1], a[..., 2]
    warmth = (r + b) / 2 - g              # > 0 for tan paper, < 0 for grass
    score = 0.6 * (r + g + b) / 3 + 40 * np.tanh(warmth / 12)
    thresh = np.percentile(score, 42)     # the sheet fills most of the frame

    # Dark ink is not background. Flood the *ground* inwards from the frame
    # edges instead, so every hole inside the sheet -- photographs, headlines,
    # solid rules -- stays part of the sheet.
    ground = Image.fromarray(((score <= thresh) * 255).astype(np.uint8))
    ground = ground.filter(ImageFilter.MedianFilter(5))
    flooded = ground.copy()
    draw = ImageDraw.floodfill
    w, h = flooded.size
    seeds = [(1, 1), (w - 2, 1), (1, h - 2), (w - 2, h - 2),
             (w // 2, 1), (w // 2, h - 2), (1, h // 2), (w - 2, h // 2)]
    for xy in seeds:
        if flooded.getpixel(xy) == 255:
            draw(flooded, xy, 128, thresh=60)

    outside = np.asarray(flooded) == 128
    m = Image.fromarray(((~outside) * 255).astype(np.uint8))
    m = m.filter(ImageFilter.MedianFilter(7))
    m = m.filter(ImageFilter.GaussianBlur(2.0))
    m = Image.fromarray((np.asarray(m) > 128).astype(np.uint8) * 255)
    return np.asarray(m.filter(ImageFilter.GaussianBlur(1.0))).astype(np.float32) / 255.0


def tone_map(img: Image.Image, mask: np.ndarray, width: int = 68) -> Image.Image:
    """Low-frequency luminance of the paper: stains, creases, shadows only."""
    h = int(width * img.height / img.width)
    small = np.asarray(img.resize((width, h), Image.LANCZOS)).astype(np.float32)
    lum = small @ np.array([0.299, 0.587, 0.114], dtype=np.float32)

    m = np.asarray(Image.fromarray((mask * 255).astype(np.uint8))
                   .resize((width, h), Image.LANCZOS)).astype(np.float32) / 255.0
    # off-sheet pixels must not drag the map dark: replace them with the median
    inside = lum[m > 0.6]
    lum = np.where(m > 0.6, lum, np.median(inside) if inside.size else lum.mean())

    lum /= np.median(lum)                    # 1.0 == clean paper
    lum = np.clip(lum, 0.55, 1.30)
    lum = (lum - lum.min()) / (lum.max() - lum.min())
    lum = 0.78 + 0.22 * lum          # compress into a light range for multiply
    out = Image.fromarray((lum * 255).astype(np.uint8), "L")
    return out.filter(ImageFilter.GaussianBlur(1.1))


def assert_no_text(tone: Image.Image) -> None:
    """Body copy in the source is ~10px tall in a 1538px image; at 110px across
    it is 0.7px and gone. Confirm by checking the map carries no high-frequency
    energy at glyph scale."""
    a = np.asarray(tone).astype(np.float32)
    detail = a - np.asarray(tone.filter(ImageFilter.GaussianBlur(1.5))).astype(np.float32)
    rms = float(np.sqrt((detail ** 2).mean()))
    print(f"  high-frequency energy in tone map: {rms:.2f}/255 (text would be >12)")
    assert rms < 12, "tone map retains glyph-scale detail; reduce the width"


def main() -> None:
    OUT.mkdir(exist_ok=True)
    photo = load("bec5e5ec-*.jpeg")           # the crumpled page lying on grass
    print(f"source: {photo.size[0]}x{photo.size[1]}")

    mask = paper_mask(photo)
    print(f"  sheet covers {mask.mean():.0%} of the frame")

    tone = tone_map(photo, mask)
    assert_no_text(tone)
    tone_path = OUT / "paper-tone.jpg"
    tone.resize((tone.width * 6, tone.height * 6), Image.BICUBIC).save(
        tone_path, quality=72, optimize=True)
    print(f"  wrote {tone_path.name}  {tone_path.stat().st_size // 1024} KB")

    print("  silhouette: not extracted -- see the module docstring")


if __name__ == "__main__":
    main()
