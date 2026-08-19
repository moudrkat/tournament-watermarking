"""Palette, type and CSS -- a newsprint design system.

The data-viz method is design-system-agnostic; this file is the set of
parameters it consumes. Here those parameters are a newspaper: cream stock,
warm black ink, a serif display face, hairline and double rules, square
corners. The categorical inks were re-validated against the paper surface
rather than inherited -- on cream the original screen palette failed contrast,
these print inks clear every gate in both modes.

  light (paper #f5efe2): worst adjacent CVD dE 8.0, normal-vision 23.3, all >= 3:1
  dark  (night #1c1a17): worst adjacent CVD dE 8.5, normal-vision 23.5, all >= 3:1
"""

from __future__ import annotations

LIGHT = {
    "surface": "#f5efe2",   # newsprint stock
    "plane": "#ebe3d2",     # the desk it lies on
    "ink": "#1a1613",       # warm black
    "ink2": "#4a4038",
    "muted": "#857a6c",
    "grid": "#ddd2bb",
    "axis": "#b8ab94",
    "border": "rgba(26,22,19,0.20)",
    "s1": "#1f5f9e",        # press blue
    "s2": "#b8482a",        # vermilion
    "s3": "#1a7f5a",        # ink green
    "div_lo": "#1f5f9e",
    "div_mid": "#f5efe2",
    "div_hi": "#a02c22",
}

DARK = {
    "surface": "#1c1a17",   # the late edition
    "plane": "#121110",
    "ink": "#f2ece0",
    "ink2": "#cdc3b2",
    "muted": "#8f8677",
    "grid": "#302c26",
    "axis": "#4a4238",
    "border": "rgba(242,236,224,0.18)",
    "s1": "#4f92d2",
    "s2": "#d9714a",
    "s3": "#1f9b86",
    "div_lo": "#4f92d2",
    "div_mid": "#1c1a17",
    "div_hi": "#d9614f",
}

# Status roles: distinct from the categorical inks, and never carried by colour
# alone -- every badge ships a glyph and a word.
STATUS_LIGHT = {
    "good": "#2f6b3a",
    "warning": "#8a6a10",
    "serious": "#a85a24",
    "critical": "#a02c22",
}
STATUS_DARK = {
    "good": "#4f9d5e",
    "warning": "#d3a72c",
    "serious": "#d8874a",
    "critical": "#e0685c",
}

VERDICT_STYLE = {
    "watermarked":        ("critical", "◉", "Watermark detected"),
    "likely watermarked": ("serious",  "◑", "Watermark likely"),
    "no evidence":        ("good",     "○", "No watermark evidence"),
    "inconclusive":       ("warning",  "△", "Too little text to judge"),
}

SERIF = ('"Iowan Old Style","Palatino Linotype",Palatino,"Book Antiqua",'
         'Georgia,"Times New Roman",serif')
SANS = 'system-ui,-apple-system,"Segoe UI",sans-serif'


def _hex_to_rgb(h: str) -> tuple[int, int, int]:
    h = h.lstrip("#")
    return tuple(int(h[i : i + 2], 16) for i in (0, 2, 4))


def mix(a: str, b: str, t: float) -> str:
    """Blend hex `a` toward hex `b` by fraction t."""
    ra, ga, ba = _hex_to_rgb(a)
    rb, gb, bb = _hex_to_rgb(b)
    f = lambda x, y: round(x + (y - x) * t)
    return f"#{f(ra,rb):02x}{f(ga,gb):02x}{f(ba,bb):02x}"


def diverging(value: float, mode: str = "light", strength: float = 0.46) -> str:
    """Map a g-score in [0,1] to a tint. 0.5 -> bare paper, 0 -> blue, 1 -> red.

    Tints blend toward the stock so the text on top stays fully legible --
    the ink washes the paper, it does not replace it.
    """
    pal = LIGHT if mode == "light" else DARK
    t = max(0.0, min(1.0, value))
    pole = pal["div_hi"] if t >= 0.5 else pal["div_lo"]
    return mix(pal["surface"], pole, abs(t - 0.5) * 2 * strength)


N_BUCKETS = 9


def bucket(value: float) -> int:
    t = max(0.0, min(1.0, float(value)))
    return min(N_BUCKETS - 1, int(round(t * (N_BUCKETS - 1))))


def _vars(pal: dict, status: dict) -> str:
    return (
        "".join(f"--wm-{k}:{v};" for k, v in pal.items())
        + "".join(f"--wm-{k}:{v};" for k, v in status.items())
    )


def _bucket_rules(mode: str, prefix: str) -> str:
    return "".join(
        f"{prefix}.wm-g{i}{{background:{diverging(i / (N_BUCKETS - 1), mode)};}}"
        for i in range(N_BUCKETS)
    )


_LIGHT_VARS = _vars(LIGHT, STATUS_LIGHT)
_DARK_VARS = _vars(DARK, STATUS_DARK)

CSS = f"""
:root, .wmv {{ color-scheme: light; {_LIGHT_VARS}
  --wm-serif: {SERIF}; --wm-sans: {SANS};
}}
@media (prefers-color-scheme: dark) {{
  :root:where(:not([data-theme="light"])), 
  :root:where(:not([data-theme="light"])) .wmv {{ color-scheme: dark; {_DARK_VARS} }}
}}
:root[data-theme="dark"], :root[data-theme="dark"] .wmv,
.dark, .dark .wmv, .dark.wmv {{ color-scheme: dark; {_DARK_VARS} }}

/* --- the page is a sheet of stock ------------------------------------- */
body, gradio-app, .gradio-container {{
  background: var(--wm-plane) !important;
  color: var(--wm-ink);
}}
.gradio-container {{ font-family: var(--wm-sans); }}
.wmv {{ font-family: var(--wm-sans); color: var(--wm-ink); }}

/* Gradio's own prose, set in the paper's voice */
.gradio-container h1, .gradio-container h2, .gradio-container h3 {{
  font-family: var(--wm-serif) !important; color: var(--wm-ink) !important;
  letter-spacing: -0.005em;
}}
.gradio-container p, .gradio-container li {{
  font-family: var(--wm-serif) !important; color: var(--wm-ink2) !important;
  font-size: 15.5px; line-height: 1.6;
}}
.gradio-container table th, .gradio-container table td {{
  font-family: var(--wm-sans) !important; color: var(--wm-ink2) !important;
}}

/* --- masthead ---------------------------------------------------------- */
.wmv .wm-masthead {{
  border-top: 5px solid var(--wm-ink); border-bottom: 1px solid var(--wm-ink);
  padding: 12px 0 6px; margin-bottom: 0;
}}
.wmv .wm-masthead h1 {{
  font-family: var(--wm-serif); font-size: clamp(30px, 6vw, 52px); font-weight: 700;
  text-align: center; margin: 0 0 6px; letter-spacing: -0.015em; line-height: 1.02;
  color: var(--wm-ink);
}}
.wmv .wm-dateline {{
  display: flex; justify-content: space-between; gap: 12px; flex-wrap: wrap;
  border-top: 1px solid var(--wm-axis); padding-top: 6px;
  font-size: 10px; letter-spacing: .14em; text-transform: uppercase;
  color: var(--wm-muted); font-family: var(--wm-sans);
}}
.wmv .wm-rule-double {{ border-bottom: 3px double var(--wm-ink); height: 0; margin: 0 0 16px; }}
.wmv .wm-standfirst {{
  font-family: var(--wm-serif); font-size: 16.5px; line-height: 1.62;
  color: var(--wm-ink2); margin: 14px 0 4px;
}}
.wmv .wm-standfirst strong {{ color: var(--wm-ink); }}
.wmv .wm-standfirst::first-letter {{
  float: left; font-size: 52px; line-height: .84; padding: 4px 8px 0 0;
  font-weight: 700; color: var(--wm-ink);
}}

/* --- cards are clippings ---------------------------------------------- */
.wmv .wm-card {{
  background: var(--wm-surface); border: 1px solid var(--wm-border);
  border-top: 3px solid var(--wm-ink); border-radius: 2px; padding: 14px 16px 16px;
}}
.wmv .wm-eyebrow {{
  font-size: 10px; letter-spacing: .16em; text-transform: uppercase;
  color: var(--wm-muted); margin-bottom: 8px;
  border-bottom: 1px solid var(--wm-grid); padding-bottom: 6px;
}}
.wmv .wm-hero {{
  font-family: var(--wm-serif); font-size: 46px; line-height: 1; font-weight: 700;
  color: var(--wm-ink); letter-spacing: -0.02em;
}}
.wmv .wm-sub {{ font-size: 12.5px; color: var(--wm-ink2); margin-top: 6px; }}
.wmv .wm-badge {{
  display: inline-flex; align-items: center; gap: 7px; margin-top: 12px;
  padding: 4px 10px; border-radius: 2px; font-size: 12.5px; font-weight: 600;
  letter-spacing: .02em; border: 1px solid currentColor;
}}
.wmv .wm-stats {{
  display: flex; gap: 20px; margin-top: 14px; flex-wrap: wrap;
  border-top: 1px solid var(--wm-grid); padding-top: 10px;
}}
.wmv .wm-stat-l {{
  font-size: 9.5px; color: var(--wm-muted); text-transform: uppercase;
  letter-spacing: .1em;
}}
.wmv .wm-stat-v {{
  font-size: 16px; font-weight: 650; font-variant-numeric: tabular-nums;
  font-family: var(--wm-serif);
}}

/* --- the token stream is body copy ------------------------------------ */
.wmv .wm-stream {{
  font-family: var(--wm-serif); line-height: 2.05; font-size: 15.5px;
  word-break: break-word; white-space: pre-wrap; color: var(--wm-ink);
}}
.wmv .wm-tok {{
  border-radius: 2px; padding: 2px 1px; outline: 2px solid transparent;
  transition: outline-color .12s;
}}
.wmv .wm-tok:hover {{ outline-color: var(--wm-axis); }}
.wmv .wm-tok.wm-skip {{ opacity: .4; }}

.wmv .wm-legend {{
  display: flex; gap: 14px; align-items: center; flex-wrap: wrap;
  font-size: 11px; color: var(--wm-ink2); margin: 8px 0 2px;
  text-transform: uppercase; letter-spacing: .07em;
}}
.wmv .wm-key {{ display: inline-flex; align-items: center; gap: 6px; }}
.wmv .wm-swatch {{ width: 11px; height: 11px; display: inline-block; border-radius: 1px; }}
.wmv .wm-scroll {{ overflow-x: auto; }}
.wmv table.wm-table {{ border-collapse: collapse; font-size: 13px; width: 100%; }}
.wmv table.wm-table th {{
  text-align: left; font-weight: 600; color: var(--wm-muted); font-size: 10px;
  text-transform: uppercase; letter-spacing: .1em; padding: 7px 10px;
  border-bottom: 2px solid var(--wm-ink);
}}
.wmv table.wm-table td {{
  padding: 6px 10px; border-bottom: 1px solid var(--wm-grid);
  font-variant-numeric: tabular-nums; color: var(--wm-ink2);
}}
.wmv table.wm-table tr.wm-winner td {{ font-weight: 700; color: var(--wm-ink); }}
.wmv .wm-note {{
  font-family: var(--wm-serif); font-size: 13px; color: var(--wm-ink2);
  margin-top: 10px; line-height: 1.55;
}}
.wmv .wm-mono {{ font-family: ui-monospace, SFMono-Regular, Menlo, monospace; }}
.wmv svg {{ display: block; max-width: 100%; height: auto; }}
.wmv svg text {{ font-family: var(--wm-sans); }}
"""

CSS += """
/* --- Gradio's own controls, set in the paper's palette ------------------ */
gradio-app, .gradio-container {
  --body-background-fill: var(--wm-plane);
  --background-fill-primary: var(--wm-surface);
  --background-fill-secondary: var(--wm-plane);
  --block-background-fill: var(--wm-surface);
  --block-border-color: var(--wm-border);
  --block-label-background-fill: var(--wm-surface);
  --block-label-text-color: var(--wm-muted);
  --block-title-text-color: var(--wm-ink2);
  --border-color-primary: var(--wm-border);
  --border-color-accent: var(--wm-ink);
  --input-background-fill: var(--wm-surface);
  --input-border-color: var(--wm-border);
  --input-placeholder-color: var(--wm-muted);
  --body-text-color: var(--wm-ink);
  --body-text-color-subdued: var(--wm-muted);
  --button-primary-background-fill: var(--wm-ink);
  --button-primary-background-fill-hover: var(--wm-ink2);
  --button-primary-text-color: var(--wm-surface);
  --button-primary-border-color: var(--wm-ink);
  --button-secondary-background-fill: var(--wm-surface);
  --button-secondary-text-color: var(--wm-ink);
  --button-secondary-border-color: var(--wm-border);
  --slider-color: var(--wm-s1);
  --color-accent: var(--wm-ink);
  --color-accent-soft: var(--wm-grid);
  --link-text-color: var(--wm-s1);
  --link-text-color-hover: var(--wm-ink);
  --radius-xxs: 1px; --radius-xs: 2px; --radius-sm: 2px;
  --radius-md: 2px; --radius-lg: 2px; --radius-xl: 2px;
}
.gradio-container textarea, .gradio-container input[type="text"],
.gradio-container input[type="number"] {
  font-family: var(--wm-serif); font-size: 15px; color: var(--wm-ink);
}
.gradio-container button.primary, .gradio-container button.lg.primary {
  text-transform: uppercase; letter-spacing: .13em; font-weight: 650;
  font-size: 12px; font-family: var(--wm-sans);
}
.gradio-container button[role="tab"] {
  text-transform: uppercase; letter-spacing: .11em; font-size: 11px;
  font-family: var(--wm-sans); font-weight: 600; color: var(--wm-muted);
}
.gradio-container button[role="tab"][aria-selected="true"] {
  color: var(--wm-ink); border-bottom: 2px solid var(--wm-ink);
}
.gradio-container .tab-nav, .gradio-container [role="tablist"] {
  border-bottom: 1px solid var(--wm-axis);
}
.gradio-container label span, .gradio-container .block-title {
  font-size: 10.5px; text-transform: uppercase; letter-spacing: .11em;
  color: var(--wm-muted);
}
"""

CSS += """
/* --- the article ------------------------------------------------------- */
.wm-article { margin-top: 20px; }
.wm-kicker {
  font-size: 10px; text-transform: uppercase; letter-spacing: .16em;
  color: var(--wm-s2); font-weight: 700; margin-bottom: 8px;
}
.wm-headline {
  font-family: var(--wm-serif); font-weight: 700; color: var(--wm-ink);
  font-size: clamp(28px, 4.4vw, 44px); line-height: 1.08; letter-spacing: -0.018em;
  margin: 0 0 10px; max-width: 22ch;
}
.wm-deck {
  font-family: var(--wm-serif); font-size: clamp(16px, 2vw, 19px); line-height: 1.5;
  color: var(--wm-ink2); margin: 0 0 14px; max-width: 62ch; font-style: italic;
}
.wm-byline {
  display: flex; gap: 16px; justify-content: space-between; flex-wrap: wrap;
  border-top: 1px solid var(--wm-ink); border-bottom: 1px solid var(--wm-axis);
  padding: 6px 0; margin-bottom: 18px;
  font-size: 10px; text-transform: uppercase; letter-spacing: .13em; color: var(--wm-muted);
}
.wm-columns { columns: 3 300px; column-gap: 32px; column-rule: 1px solid var(--wm-grid); }
.wm-columns p {
  font-family: var(--wm-serif); font-size: 15px; line-height: 1.6;
  color: var(--wm-ink2); margin: 0 0 12px; text-align: justify; hyphens: auto;
}
.wm-columns p.wm-lede::first-letter {
  float: left; font-size: 54px; line-height: .82; padding: 5px 8px 0 0;
  font-weight: 700; color: var(--wm-ink);
}
.wm-columns p.wm-standout {
  border-left: 3px solid var(--wm-ink); padding-left: 12px; color: var(--wm-ink);
  font-style: italic; break-inside: avoid;
}
.wm-figure {
  margin: 22px 0; padding: 14px 16px 12px; background: var(--wm-surface);
  border-top: 3px solid var(--wm-ink); border-bottom: 1px solid var(--wm-border);
}
.wm-figure-body { overflow-x: auto; }
.wm-figure figcaption {
  font-family: var(--wm-serif); font-size: 12.5px; line-height: 1.5;
  color: var(--wm-ink2); margin-top: 8px; padding-top: 8px;
  border-top: 1px solid var(--wm-grid); max-width: 90ch;
}
.wm-figure figcaption b { color: var(--wm-ink); font-variant: small-caps; letter-spacing: .04em; }
.wm-section-rule {
  margin: 30px 0 0; border-top: 3px double var(--wm-ink); padding-top: 8px;
  font-size: 10px; text-transform: uppercase; letter-spacing: .16em; color: var(--wm-muted);
}
"""

CSS += _bucket_rules("light", ".wmv ")
CSS += (
    "@media (prefers-color-scheme: dark){"
    + _bucket_rules("dark", ':root:where(:not([data-theme="light"])) .wmv ')
    + "}"
)
CSS += _bucket_rules("dark", ".dark .wmv ")
CSS += _bucket_rules("dark", ':root[data-theme="dark"] .wmv ')
