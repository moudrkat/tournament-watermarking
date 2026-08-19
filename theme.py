"""Palette + CSS for the visualisations.

Values come from the validated reference palette: categorical slots in fixed
order, one-hue sequential ramp, blue<->red diverging pair with a neutral gray
midpoint, reserved status colours. Both modes are chosen steps, not an automatic
flip of the light ones.
"""

from __future__ import annotations

LIGHT = {
    "surface": "#fcfcfb",
    "plane": "#f9f9f7",
    "ink": "#0b0b0b",
    "ink2": "#52514e",
    "muted": "#898781",
    "grid": "#e1e0d9",
    "axis": "#c3c2b7",
    "border": "rgba(11,11,11,0.10)",
    "s1": "#2a78d6",   # blue    -- watermarked
    "s2": "#eb6834",   # orange  -- unwatermarked
    "s3": "#1baf7a",   # aqua
    "div_lo": "#2a78d6",
    "div_mid": "#f0efec",
    "div_hi": "#e34948",
}

DARK = {
    "surface": "#1a1a19",
    "plane": "#0d0d0d",
    "ink": "#ffffff",
    "ink2": "#c3c2b7",
    "muted": "#898781",
    "grid": "#2c2c2a",
    "axis": "#383835",
    "border": "rgba(255,255,255,0.10)",
    "s1": "#3987e5",
    "s2": "#d95926",
    "s3": "#199e70",
    "div_lo": "#3987e5",
    "div_mid": "#383835",
    "div_hi": "#e66767",
}

STATUS = {           # fixed, never themed
    "good": "#0ca30c",
    "warning": "#fab219",
    "serious": "#ec835a",
    "critical": "#d03b3b",
}

VERDICT_STYLE = {
    "watermarked":        ("critical", "◉", "Watermark detected"),
    "likely watermarked": ("serious",  "◑", "Watermark likely"),
    "no evidence":        ("good",     "○", "No watermark evidence"),
    "inconclusive":       ("warning",  "△", "Too little text to judge"),
}


def _hex_to_rgb(h: str) -> tuple[int, int, int]:
    h = h.lstrip("#")
    return tuple(int(h[i : i + 2], 16) for i in (0, 2, 4))


def mix(a: str, b: str, t: float) -> str:
    """Blend hex `a` toward hex `b` by fraction t."""
    ra, ga, ba = _hex_to_rgb(a)
    rb, gb, bb = _hex_to_rgb(b)
    f = lambda x, y: round(x + (y - x) * t)
    return f"#{f(ra,rb):02x}{f(ga,gb):02x}{f(ba,bb):02x}"


def diverging(value: float, mode: str = "light", strength: float = 0.42) -> str:
    """Map a g-score in [0,1] to a tint. 0.5 -> neutral, 0 -> blue, 1 -> red.

    The tint is blended toward the chart surface so token text stays legible;
    `strength` caps how saturated the extremes get.
    """
    pal = LIGHT if mode == "light" else DARK
    t = max(0.0, min(1.0, value))
    pole = pal["div_hi"] if t >= 0.5 else pal["div_lo"]
    intensity = abs(t - 0.5) * 2 * strength
    return mix(pal["surface"], pole, intensity)


def _vars(pal: dict) -> str:
    return "".join(f"--wm-{k}:{v};" for k, v in pal.items())


CSS = f"""
.wmv {{ color-scheme: light; {_vars(LIGHT)}
  --wm-good:{STATUS['good']}; --wm-warning:{STATUS['warning']};
  --wm-serious:{STATUS['serious']}; --wm-critical:{STATUS['critical']};
  font-family: system-ui, -apple-system, "Segoe UI", sans-serif;
  color: var(--wm-ink);
}}
@media (prefers-color-scheme: dark) {{
  :root:where(:not([data-theme="light"])) .wmv {{ color-scheme: dark; {_vars(DARK)} }}
}}
:root[data-theme="dark"] .wmv, .dark .wmv, .dark.wmv {{ color-scheme: dark; {_vars(DARK)} }}

.wmv .wm-card {{
  background: var(--wm-surface); border: 1px solid var(--wm-border);
  border-radius: 12px; padding: 16px 18px;
}}
.wmv .wm-eyebrow {{
  font-size: 11px; letter-spacing: .08em; text-transform: uppercase;
  color: var(--wm-muted); margin-bottom: 6px;
}}
.wmv .wm-hero {{ font-size: 40px; line-height: 1.05; font-weight: 650; color: var(--wm-ink); }}
.wmv .wm-sub {{ font-size: 13px; color: var(--wm-ink2); margin-top: 4px; }}
.wmv .wm-badge {{
  display: inline-flex; align-items: center; gap: 7px; margin-top: 12px;
  padding: 5px 11px; border-radius: 999px; font-size: 13px; font-weight: 550;
  border: 1px solid currentColor;
}}
.wmv .wm-stats {{ display: flex; gap: 22px; margin-top: 14px; flex-wrap: wrap; }}
.wmv .wm-stat-l {{ font-size: 11px; color: var(--wm-muted); }}
.wmv .wm-stat-v {{ font-size: 15px; font-weight: 550; font-variant-numeric: tabular-nums; }}

.wmv .wm-stream {{
  line-height: 2.15; font-size: 15px; word-break: break-word; white-space: pre-wrap;
}}
.wmv .wm-tok {{
  border-radius: 4px; padding: 2px 1px; transition: outline-color .12s;
  outline: 2px solid transparent;
}}
.wmv .wm-tok:hover {{ outline-color: var(--wm-axis); }}
.wmv .wm-tok.wm-skip {{ opacity: .45; }}

.wmv .wm-legend {{
  display: flex; gap: 16px; align-items: center; flex-wrap: wrap;
  font-size: 12px; color: var(--wm-ink2); margin: 6px 0 2px;
}}
.wmv .wm-key {{ display: inline-flex; align-items: center; gap: 6px; }}
.wmv .wm-swatch {{ width: 11px; height: 11px; border-radius: 3px; display: inline-block; }}
.wmv .wm-scroll {{ overflow-x: auto; }}
.wmv table.wm-table {{ border-collapse: collapse; font-size: 13px; width: 100%; }}
.wmv table.wm-table th {{
  text-align: left; font-weight: 550; color: var(--wm-muted); font-size: 11px;
  text-transform: uppercase; letter-spacing: .06em; padding: 6px 10px;
  border-bottom: 1px solid var(--wm-grid);
}}
.wmv table.wm-table td {{
  padding: 6px 10px; border-bottom: 1px solid var(--wm-grid);
  font-variant-numeric: tabular-nums;
}}
.wmv table.wm-table tr.wm-winner td {{ font-weight: 600; }}
.wmv .wm-note {{ font-size: 12.5px; color: var(--wm-ink2); margin-top: 10px; }}
.wmv .wm-mono {{ font-family: ui-monospace, SFMono-Regular, Menlo, monospace; }}
.wmv svg {{ display: block; max-width: 100%; height: auto; }}
.wmv svg .wm-hit {{ fill: transparent; }}
.wmv svg .wm-hit:hover ~ .wm-mark, .wmv svg .wm-mark:hover {{ opacity: 1; }}
"""


N_BUCKETS = 9


def bucket(value: float) -> int:
    """Quantise a g-score in [0,1] to a tint bucket index."""
    t = max(0.0, min(1.0, float(value)))
    return min(N_BUCKETS - 1, int(round(t * (N_BUCKETS - 1))))


def _bucket_rules(mode: str, prefix: str) -> str:
    return "".join(
        f"{prefix}.wm-g{i}{{background:{diverging(i / (N_BUCKETS - 1), mode)};}}"
        for i in range(N_BUCKETS)
    )


# Token tints are baked hex, so each mode gets its own rule set: the media query
# covers the OS setting, the toggle scopes must win over it in both directions.
CSS += _bucket_rules("light", ".wmv ")
CSS += (
    "@media (prefers-color-scheme: dark){"
    + _bucket_rules("dark", ':root:where(:not([data-theme="light"])) .wmv ')
    + "}"
)
CSS += _bucket_rules("dark", ".dark .wmv ")
CSS += _bucket_rules("dark", ':root[data-theme="dark"] .wmv ')
