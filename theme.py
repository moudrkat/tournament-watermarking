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
    "surface": "#ece0c0",   # aged newsprint, yellowed and foxed
    "plane": "#33322c",     # the ground the sheet is lying on
    "ink": "#14120c",       # press black
    "ink2": "#2a2721",
    "muted": "#6a6252",
    "grid": "#cbbc98",
    "axis": "#a2957a",
    "border": "rgba(20,18,12,0.34)",
    "spot": "#a8231b",      # the one spot colour a cheap press could afford
    "spot2": "#1f4f86",     # the second, for table rules
    "s1": "#1f5f9e",        # press blue
    "s2": "#b8482a",        # vermilion
    "s3": "#1a7f5a",        # ink green
    "div_lo": "#1f5f9e",
    "div_mid": "#ece0c0",
    "div_hi": "#a02c22",
}

DARK = {
    "surface": "#1b1813",   # the late edition
    "plane": "#0a0908",
    "ink": "#f4ead2",
    "ink2": "#cfc2a4",
    "muted": "#8d8168",
    "grid": "#302a20",
    "axis": "#4b4133",
    "border": "rgba(244,234,210,0.20)",
    "spot": "#e06a5e",
    "spot2": "#6fa4dd",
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

/* --- the sheet itself -------------------------------------------------- */
/* Stains, foxing and fold-creases are painted with gradients; the grain is a
   single inline SVG turbulence. No external assets, so it survives any CSP. */
.wmv .wm-sheet, .wm-sheet {{
  position: relative;
  background-color: var(--wm-surface);
  background-image:
    radial-gradient(ellipse 42% 30% at 8% 4%,   rgba(122,86,32,.16), transparent 70%),
    radial-gradient(ellipse 34% 26% at 94% 18%, rgba(110,76,28,.14), transparent 70%),
    radial-gradient(ellipse 46% 22% at 30% 97%, rgba(128,92,36,.15), transparent 70%),
    radial-gradient(ellipse 20% 14% at 68% 52%, rgba(104,72,26,.10), transparent 70%),
    linear-gradient(93deg, transparent 21%, rgba(88,62,22,.07) 22%, transparent 23%),
    linear-gradient(88deg, transparent 57%, rgba(88,62,22,.06) 58%, transparent 59%),
    linear-gradient(180deg, rgba(80,56,20,.10), transparent 12%, transparent 88%, rgba(80,56,20,.12));
  box-shadow: 0 1px 2px rgba(0,0,0,.35), 0 18px 46px rgba(0,0,0,.45);
}}
.wmv .wm-sheet::before, .wm-sheet::before {{
  content: ""; position: absolute; inset: 0; pointer-events: none; z-index: 0;
  opacity: .5; mix-blend-mode: multiply;
  background-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='180' height='180'%3E%3Cfilter id='g'%3E%3CfeTurbulence type='fractalNoise' baseFrequency='0.85' numOctaves='4'/%3E%3CfeColorMatrix type='saturate' values='0'/%3E%3C/filter%3E%3Crect width='180' height='180' filter='url(%23g)' opacity='0.42'/%3E%3C/svg%3E");
}}
.wm-sheet > * {{ position: relative; z-index: 1; }}

/* --- the strip that runs above every page ------------------------------ */
.wmv .wm-slug {{
  display: flex; justify-content: space-between; align-items: baseline; gap: 12px;
  border-bottom: 1px solid var(--wm-ink); padding-bottom: 3px; margin-bottom: 10px;
  font-size: 10px; letter-spacing: .18em; text-transform: uppercase;
  color: var(--wm-ink2); font-family: var(--wm-sans);
}}
.wmv .wm-slug b {{ font-weight: 700; letter-spacing: .26em; }}

/* --- nameplate, in the one colour the press could afford --------------- */
.wmv .wm-masthead {{ margin: 0 0 4px; }}
.wmv .wm-masthead h1 {{
  font-family: var(--wm-serif); font-weight: 700; color: var(--wm-spot);
  font-size: clamp(34px, 8.2vw, 92px); line-height: .88; margin: 0;
  letter-spacing: -0.035em; text-transform: uppercase; transform: scaleY(1.14);
  transform-origin: bottom left; text-shadow: 0 1px 0 rgba(20,18,12,.18);
}}
.wmv .wm-dateline {{
  display: flex; justify-content: space-between; gap: 12px; flex-wrap: wrap;
  border-top: 1px solid var(--wm-ink); border-bottom: 3px double var(--wm-ink);
  padding: 5px 0; margin: 14px 0 20px;
  font-size: 10px; letter-spacing: .16em; text-transform: uppercase;
  color: var(--wm-ink2); font-family: var(--wm-sans);
}}
.wmv .wm-rule-double {{ display: none; }}

/* --- cards are clippings ---------------------------------------------- */
.wmv .wm-card {{
  background: transparent; border: 1px solid var(--wm-ink);
  border-top: 3px solid var(--wm-ink); border-radius: 0; padding: 12px 14px 14px;
}}
.wmv .wm-eyebrow {{
  font-size: 10px; letter-spacing: .17em; text-transform: uppercase;
  color: var(--wm-spot); font-weight: 700; margin-bottom: 8px;
  border-bottom: 1px solid var(--wm-ink); padding-bottom: 5px;
}}
.wmv .wm-hero {{
  font-family: var(--wm-serif); font-size: 52px; line-height: .95; font-weight: 700;
  color: var(--wm-ink); letter-spacing: -0.03em;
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
  font-size: clamp(30px, 6.4vw, 68px); line-height: .96; letter-spacing: -0.032em;
  margin: 0 0 12px; transform: scaleY(1.06); transform-origin: bottom left;
}
.wm-deck {
  font-family: var(--wm-serif); font-size: clamp(15.5px, 1.9vw, 19px); line-height: 1.42;
  color: var(--wm-ink); margin: 0 0 14px; max-width: 68ch; font-style: italic;
  transform: skewX(-1.5deg); transform-origin: left;
}
.wm-byline {
  display: inline-block; border-top: 2px solid var(--wm-ink);
  border-bottom: 1px solid var(--wm-ink); padding: 4px 22px 4px 0; margin-bottom: 16px;
  font-size: 10.5px; text-transform: uppercase; letter-spacing: .15em; color: var(--wm-ink2);
  font-family: var(--wm-sans);
}
.wm-byline b { font-weight: 700; color: var(--wm-ink); }
.wm-columns { columns: 3 250px; column-gap: 26px; column-rule: 1px solid var(--wm-axis); }
.wm-columns p {
  font-family: var(--wm-serif); font-size: 14px; line-height: 1.42;
  color: var(--wm-ink); margin: 0 0 9px; text-align: justify; hyphens: auto;
}
.wm-columns h3 {
  font-family: var(--wm-serif); font-size: 15px; font-weight: 700; color: var(--wm-spot);
  margin: 14px 0 5px; line-height: 1.1; break-after: avoid;
}
.wm-columns p.wm-lede::first-letter {
  float: left; font-size: 46px; line-height: .78; padding: 4px 7px 0 0;
  font-weight: 700; color: var(--wm-ink);
}
.wm-columns p.wm-standout {
  border-left: 3px solid var(--wm-ink); padding-left: 12px; color: var(--wm-ink);
  font-style: italic; break-inside: avoid;
}
.wm-figure {
  margin: 20px 0; padding: 12px 14px 10px; background: transparent;
  border-top: 3px solid var(--wm-ink); border-bottom: 1px solid var(--wm-ink);
}
.wm-figure-body { overflow-x: auto; }
.wm-figure figcaption {
  font-family: var(--wm-serif); font-size: 12px; line-height: 1.4; font-style: italic;
  color: var(--wm-ink2); margin-top: 8px; padding-top: 7px;
  border-top: 1px solid var(--wm-axis); max-width: 95ch;
}
.wm-figure figcaption::after { content: " ▲"; color: var(--wm-ink); font-style: normal; }
.wm-figure figcaption b { color: var(--wm-ink); font-variant: small-caps; letter-spacing: .04em; }
.wm-section-rule {
  margin: 28px 0 0; border-top: 3px double var(--wm-ink); padding-top: 7px;
  font-size: 10px; text-transform: uppercase; letter-spacing: .2em;
  color: var(--wm-ink); font-weight: 700; text-align: center; font-family: var(--wm-sans);
}
/* A story set from the model's own output. */
.wm-story { border-top: 2px solid var(--wm-ink); padding-top: 10px; }
.wm-story h3 {
  font-family: var(--wm-serif); font-size: clamp(19px, 2.4vw, 26px); font-weight: 700;
  color: var(--wm-ink); line-height: 1.02; letter-spacing: -0.022em; margin: 0 0 6px;
}
.wm-story .wm-storyline {
  font-size: 9.5px; text-transform: uppercase; letter-spacing: .14em;
  color: var(--wm-ink2); font-family: var(--wm-sans);
  border-bottom: 1px solid var(--wm-ink); padding-bottom: 5px; margin-bottom: 9px;
}
.wm-story .wm-stream {
  columns: 2 210px; column-gap: 22px; column-rule: 1px solid var(--wm-axis);
  font-size: 13.5px; line-height: 1.5; text-align: justify; hyphens: auto;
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
