"""Flatten the ageing layers into one image.

The stains, foxing, creases and dog-ears are defined as ~166 CSS gradients,
which is a fine way to author them and a terrible way to scroll them: the
browser recomposites every layer over a very tall sheet, and frame times go to
450ms. Rendering them once to a single image keeps the authored source and
costs one layer at runtime.

Run after touching the ageing in theme.py, then tools/build_css.py.
"""

from __future__ import annotations

import pathlib
import sys

from playwright.sync_api import sync_playwright

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import theme  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[1]
OUT = ROOT / "static" / "paper-aged.webp"
W, H = 1100, 1560          # stretched to the sheet; creases stay plausible


def main() -> None:
    page_css = f"""
      /* transparent, or omit_background cannot see through the deckle mask
         and the torn edge bakes in solid */
      html,body {{ margin:0; padding:0; background:transparent; }}
      #s {{
        width:{W}px; height:{H}px;
        -webkit-mask-image: MASKURL; mask-image: MASKURL;
        -webkit-mask-size: 100% 100%; mask-size: 100% 100%;
        -webkit-mask-repeat: no-repeat; mask-repeat: no-repeat;
        background-color:{theme.LIGHT['surface']};
        background-image: url("paper-tone.jpg"), {theme.  _AGING_LIGHT};
        background-size: {theme._AGING_SIZES};
        background-repeat: no-repeat;
        background-blend-mode: {theme._AGING_BLEND};
      }}
    """.replace("theme.  _AGING_LIGHT", "AGING")
    page_css = page_css.replace("AGING", theme._AGING_LIGHT)
    page_css = page_css.replace("MASKURL", theme._DECKLE)
    # The crumple and the press grain are baked in with everything else. They
    # were full-height overlays with blend modes, which is what scrolling was
    # actually paying for; flattened, the sheet needs no compositing at all.
    page_css += f"""
      #s {{ position: relative; }}
      #crumple, #grain {{ position:absolute; inset:0; }}
      #crumple {{
        mix-blend-mode: overlay; opacity: .78;
        background-image: {theme._CRUMPLE_BROAD}, {theme._CRUMPLE_FINE};
        background-size: 1000px 1000px, 520px 520px;
        background-blend-mode: soft-light;
        -webkit-mask-image: {theme._CRUMPLE_MASK};
        mask-image: {theme._CRUMPLE_MASK};
      }}
      #grain {{
        mix-blend-mode: multiply; opacity: .26;
        background-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='200' height='200'%3E%3Cfilter id='g'%3E%3CfeTurbulence type='fractalNoise' baseFrequency='0.9' numOctaves='4'/%3E%3CfeColorMatrix type='saturate' values='0'/%3E%3C/filter%3E%3Crect width='200' height='200' filter='url(%23g)' opacity='0.5'/%3E%3C/svg%3E");
      }}
    """
    html = ("<!doctype html><style>" + page_css + "</style>"
            "<div id='s'><div id='crumple'></div><div id='grain'></div></div>")

    (ROOT / "static" / "_bake.html").write_text(html)
    try:
        with sync_playwright() as p:
            b = p.chromium.launch(args=["--no-sandbox"])
            pg = b.new_page(viewport={"width": W, "height": H})
            pg.goto("http://127.0.0.1:8943/static/_bake.html",
                    wait_until="load", timeout=60000)
            pg.wait_for_timeout(900)
            pg.locator("#s").screenshot(path=str(OUT.with_suffix(".png")),
                                        omit_background=True)
            b.close()

        # The torn edge is baked as alpha, and its cast shadow with it. Both were
        # costing a mask and a drop-shadow filter on a full-document-height
        # element, which is what made scrolling stutter: removing the filter
        # alone took the 95th-percentile frame from 146ms to 34ms.
        from PIL import Image, ImageFilter
        paper = Image.open(OUT.with_suffix(".png")).convert("RGBA")
        halo = paper.split()[3].filter(ImageFilter.GaussianBlur(14)).point(
            lambda a: int(a * 0.62))
        shadow = Image.new("RGBA", paper.size, (18, 13, 5, 0))
        shadow.putalpha(halo)
        Image.alpha_composite(shadow, paper).save(OUT, "WEBP", quality=84, method=6)
        OUT.with_suffix(".png").unlink(missing_ok=True)
    finally:
        (ROOT / "static" / "_bake.html").unlink(missing_ok=True)

    print(f"baked {theme._N_AGING} layers -> {OUT.name}  "
          f"{OUT.stat().st_size // 1024} KB  ({W}x{H})")


if __name__ == "__main__":
    main()
