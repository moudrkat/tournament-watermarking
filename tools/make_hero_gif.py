"""Build the hero gif: the press finishing, then the light going over it.

Two acts, because the pitch is now the second one. First the last words land --
the tournament resolving, the word printed, the evidence climbing beside it.
Then the torch is picked up and walked across both columns, and the marks come
up out of the paper where they sit.

Frames are captured from the live page, not re-drawn, so every frame is the real
replay and the real detector output. Motion is the pitch: a still of a newspaper
is just a newspaper.
"""

from __future__ import annotations

import pathlib
import shutil
import subprocess
import sys
import tempfile

from playwright.sync_api import sync_playwright

URL = "http://127.0.0.1:8943/index.html"
OUT = pathlib.Path(__file__).resolve().parents[1] / "media" / "hero-press.gif"
PRESS_FRAMES = 14    # act one: the last words landing
SWEEP_FRAMES = 12    # act two: picking the light up
WALK_FRAMES = 42     # act two: carrying it across both columns
FPS = 12
WIDTH = 860          # output width; the crop is scaled to this
COLORS = 80          # the glow needs a few more steps than bare newsprint


def capture(tmp: pathlib.Path) -> None:
    with sync_playwright() as p:
        b = p.chromium.launch(args=["--no-sandbox", "--force-device-scale-factor=1"])
        # tall enough that the plate, the chart and both columns fit at once: a
        # clip past the viewport edge is silently truncated, which once yielded
        # a 92px sliver
        pg = b.new_page(viewport={"width": 1460, "height": 1800})
        pg.goto(URL, wait_until="domcontentloaded", timeout=90000)
        pg.locator(".wm-press").scroll_into_view_if_needed()
        pg.wait_for_selector("#plate svg .pp-node", timeout=60000)
        pg.click("#pressFaster")
        pg.click("#pressFaster")           # 4x, so the run reaches its end on film
        # Start filming near the end, so act one is words landing rather than a
        # minute of waiting for them.
        pg.wait_for_function(
            "document.querySelectorAll('#printed .wm-tok').length >= 74", timeout=180000)

        # The columns only. Framing the bracket and the chart as well put three
        # things on screen at once and made all three too small to read; this is
        # the shot the post asks for -- words landing, then the light over them.
        texts = pg.locator("#pressTexts").bounding_box()
        clip = {
            "x": texts["x"] - 14,
            "y": texts["y"] - 12,
            "width": texts["width"] + 28,
            "height": texts["height"] + 26,
        }
        vh = pg.viewport_size["height"]
        assert clip["y"] + clip["height"] <= vh, (
            f"clip runs to {clip['y'] + clip['height']:.0f} past a {vh}px viewport")
        print(f"  frame: {clip['width']:.0f} x {clip['height']:.0f}")

        n = 0
        def shoot():
            nonlocal n
            pg.screenshot(path=str(tmp / f"f{n:04d}.png"), clip=clip)
            n += 1

        for _ in range(PRESS_FRAMES):
            shoot()

        # Let it finish, then pick the light up and walk it across.
        pg.wait_for_function(
            "document.querySelector('#pressTitle').textContent.includes('edition is set')",
            timeout=180000)
        pg.click("#lampBtn")
        for _ in range(SWEEP_FRAMES):
            shoot()

        # Carried by hand, left to right and back, so both columns are read.
        x0, x1 = texts["x"] + texts["width"] * 0.16, texts["x"] + texts["width"] * 0.84
        y = texts["y"] + texts["height"] * 0.5
        for i in range(WALK_FRAMES):
            k = i / (WALK_FRAMES - 1)
            t = 2 * k if k < 0.5 else 2 * (1 - k)      # out and back
            pg.mouse.move(x0 + (x1 - x0) * t, y)
            shoot()
        b.close()


def assemble(tmp: pathlib.Path) -> None:
    palette = tmp / "palette.png"
    common = ["-y", "-loglevel", "error", "-framerate", str(FPS), "-i", str(tmp / "f%04d.png")]
    subprocess.run(
        ["ffmpeg", *common, "-vf", f"scale={WIDTH}:-1:flags=lanczos,palettegen=max_colors={COLORS}",
         str(palette)], check=True)
    subprocess.run(
        ["ffmpeg", *common, "-i", str(palette),
         "-lavfi", f"scale={WIDTH}:-1:flags=lanczos[x];[x][1:v]paletteuse=dither=bayer:bayer_scale=3",
         "-loop", "0", str(OUT)], check=True)


def main() -> None:
    if not shutil.which("ffmpeg"):
        sys.exit("ffmpeg is required")
    OUT.parent.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory() as d:
        tmp = pathlib.Path(d)
        capture(tmp)
        assemble(tmp)
    frames = PRESS_FRAMES + SWEEP_FRAMES + WALK_FRAMES
    kb = OUT.stat().st_size // 1024
    print(f"wrote {OUT.relative_to(OUT.parents[1])}  {kb} KB  "
          f"{frames / FPS:.1f}s at {FPS}fps")


if __name__ == "__main__":
    main()
