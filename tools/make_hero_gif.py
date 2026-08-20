"""Build the hero gif: the press running.

Frames are captured from the live page, not re-drawn, so every frame is the
real replay -- the tournament resolving, the word landing in the column with
its g-value tint, and the evidence line climbing beside it. Motion is the
pitch: a still of a newspaper is just a newspaper.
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
FRAMES = 66
FPS = 11
WIDTH = 760          # output width; the crop is scaled to this
COLORS = 72          # newsprint is nearly monochrome; it does not need more


def capture(tmp: pathlib.Path) -> None:
    with sync_playwright() as p:
        b = p.chromium.launch(args=["--no-sandbox", "--force-device-scale-factor=1"])
        # tall enough that the whole press fits: a clip past the viewport
        # edge is silently truncated, which once yielded a 92px sliver
        pg = b.new_page(viewport={"width": 1460, "height": 1700})
        pg.goto(URL, wait_until="domcontentloaded", timeout=90000)
        pg.wait_for_selector("#plate svg .pp-node", timeout=60000)
        pg.click("#pressFaster")
        pg.click("#pressFaster")           # 4x, so a six-second loop shows real progress
        pg.wait_for_timeout(2600)

        # The tournament is the only thing worth watching, so frame it: the
        # running head, the bracket resolving, and the evidence beside it.
        bar = pg.locator(".wm-press-bar").bounding_box()
        grid = pg.locator(".wm-press-grid").bounding_box()
        clip = {
            "x": grid["x"] - 12,
            "y": bar["y"] - 10,
            "width": grid["width"] + 24,
            "height": (grid["y"] + grid["height"]) - bar["y"] + 22,
        }
        vh = pg.viewport_size["height"]
        assert clip["y"] + clip["height"] <= vh, (
            f"clip runs to {clip['y'] + clip['height']:.0f} past a {vh}px viewport")
        print(f"  frame: {clip['width']:.0f} x {clip['height']:.0f}")
        for i in range(FRAMES):
            pg.screenshot(path=str(tmp / f"f{i:04d}.png"), clip=clip)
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
    kb = OUT.stat().st_size // 1024
    print(f"wrote {OUT.relative_to(OUT.parents[1])}  {kb} KB  "
          f"{FRAMES / FPS:.1f}s at {FPS}fps")


if __name__ == "__main__":
    main()
