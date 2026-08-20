"""Hand-built SVG/HTML visualisations.

Everything is inline SVG driven by CSS custom properties, so a single markup
string renders correctly in light and dark without a re-render. Charts follow the
reference method: one y-axis, thin marks, recessive grid, a legend whenever two
series share a plot, and selective direct labels rather than a number per point.
"""

from __future__ import annotations

import html
import math

import numpy as np

import theme
from synthid.detector import DetectionResult
from synthid.sampler import StepTrace


# ---------------------------------------------------------------- helpers

def esc(s: str) -> str:
    return html.escape(s, quote=True)


def token_label(piece: str, limit: int = 12) -> str:
    """Printable stand-in for a token, with whitespace made visible."""
    s = piece.replace("\n", "⏎").replace("\t", "→").replace(" ", "·")
    if len(s) > limit:
        s = s[: limit - 1] + "…"
    return s or "∅"


class Frame:
    """Minimal linear-scale chart frame."""

    def __init__(self, w, h, left=52, right=76, top=18, bottom=34):
        self.w, self.h = w, h
        self.l, self.r, self.t, self.b = left, right, top, bottom
        self.x0, self.x1 = 0.0, 1.0
        self.y0, self.y1 = 0.0, 1.0

    def domain(self, x0, x1, y0, y1):
        self.x0, self.x1 = float(x0), float(x1) if x1 != x0 else float(x0) + 1
        self.y0, self.y1 = float(y0), float(y1) if y1 != y0 else float(y0) + 1
        return self

    def px(self, v):
        f = (v - self.x0) / (self.x1 - self.x0)
        return self.l + f * (self.w - self.l - self.r)

    def py(self, v):
        f = (v - self.y0) / (self.y1 - self.y0)
        return self.h - self.b - f * (self.h - self.t - self.b)


def _ticks(lo: float, hi: float, target: int = 5) -> list[float]:
    span = hi - lo
    if span <= 0:
        return [lo]
    raw = span / target
    mag = 10 ** math.floor(math.log10(raw))
    step = min((m * mag for m in (1, 2, 2.5, 5, 10)), key=lambda s: abs(s - raw))
    start = math.ceil(lo / step) * step
    out, v = [], start
    while v <= hi + step * 1e-9:
        out.append(round(v, 10))
        v += step
    return out


def _fmt(v: float) -> str:
    if v == int(v):
        return str(int(v))
    return f"{v:g}"


def _path(xs, ys) -> str:
    """Polyline path that breaks at NaN instead of drawing through gaps."""
    parts, pen_down = [], False
    for x, y in zip(xs, ys):
        if y is None or (isinstance(y, float) and math.isnan(y)):
            pen_down = False
            continue
        parts.append(f"{'L' if pen_down else 'M'}{x:.2f} {y:.2f}")
        pen_down = True
    return " ".join(parts)


def _grid(f: Frame, yticks, xticks, xlabel, ylabel) -> str:
    out = []
    for t in yticks:
        y = f.py(t)
        out.append(
            f'<line x1="{f.l}" y1="{y:.1f}" x2="{f.w - f.r}" y2="{y:.1f}" '
            f'stroke="var(--wm-grid)" stroke-width="1"/>'
            f'<text x="{f.l - 8}" y="{y + 4:.1f}" text-anchor="end" font-size="11" '
            f'fill="var(--wm-muted)">{_fmt(t)}</text>'
        )
    for t in xticks:
        x = f.px(t)
        out.append(
            f'<text x="{x:.1f}" y="{f.h - f.b + 17}" text-anchor="middle" font-size="11" '
            f'fill="var(--wm-muted)">{_fmt(t)}</text>'
        )
    out.append(
        f'<line x1="{f.l}" y1="{f.h - f.b}" x2="{f.w - f.r}" y2="{f.h - f.b}" '
        f'stroke="var(--wm-axis)" stroke-width="1"/>'
    )
    out.append(
        f'<text x="{f.w - f.r}" y="{f.h - 4}" text-anchor="end" font-size="11" '
        f'fill="var(--wm-muted)">{esc(xlabel)}</text>'
    )
    out.append(
        f'<text x="{f.l - 8}" y="{f.t - 5}" text-anchor="end" font-size="11" '
        f'fill="var(--wm-muted)">{esc(ylabel)}</text>'
    )
    return "".join(out)


def legend(items: list[tuple[str, str]]) -> str:
    keys = "".join(
        f'<span class="wm-key"><span class="wm-swatch" style="background:{c}"></span>{esc(l)}</span>'
        for l, c in items
    )
    return f'<div class="wm-legend">{keys}</div>'


def wrap(inner: str) -> str:
    """Scope markup to the palette. The stylesheet itself is injected once by app.py."""
    return f'<div class="wmv">{inner}</div>'


# ---------------------------------------------------------------- cards

def verdict_card(title: str, subtitle: str, r: DetectionResult) -> str:
    role, glyph, label = theme.VERDICT_STYLE[r.verdict]
    color = f"var(--wm-{role})"
    p = "&lt; 1e-16" if r.p_value < 1e-16 else f"{r.p_value:.2g}"
    return f"""
<div class="wm-card">
  <div class="wm-eyebrow">{esc(title)}</div>
  <div class="wm-hero">{r.score:.3f}</div>
  <div class="wm-sub">mean g-value &middot; a keyless text averages 0.500</div>
  <div class="wm-badge" style="color:{color}"><span aria-hidden="true">{glyph}</span>{esc(label)}</div>
  <div class="wm-stats">
    <div><div class="wm-stat-l">p-value</div><div class="wm-stat-v">{p}</div></div>
    <div><div class="wm-stat-l">z-score</div><div class="wm-stat-v">{r.z:+.2f}</div></div>
    <div><div class="wm-stat-l">tokens scored</div><div class="wm-stat-v">{r.n_tokens}</div></div>
    <div><div class="wm-stat-l">evidence bits</div><div class="wm-stat-v">{r.n_scored}</div></div>
  </div>
  <div class="wm-note">{esc(subtitle)}</div>
</div>"""


# ---------------------------------------------------------------- token stream

def token_stream(pieces: list[str], per_token: np.ndarray, depth: int) -> str:
    spans = []
    for piece, score in zip(pieces, per_token):
        if math.isnan(score):
            spans.append(
                f'<span class="wm-tok wm-skip" title="not scored: repeated context or '
                f'too close to the start">{esc(piece)}</span>'
            )
            continue
        b = theme.bucket(score)
        ones = int(round(score * depth))
        spans.append(
            f'<span class="wm-tok wm-g{b}" title="g = {ones}/{depth} = {score:.2f}">'
            f"{esc(piece)}</span>"
        )
    return f'<div class="wm-stream">{"".join(spans)}</div>'


def stream_legend(depth: int) -> str:
    steps = []
    for i in range(theme.N_BUCKETS):
        v = i / (theme.N_BUCKETS - 1)
        steps.append(f'<span class="wm-swatch wm-g{i}" style="width:18px"></span>')
    return (
        '<div class="wm-legend"><span>g = 0 (evidence against)</span>'
        + "".join(steps)
        + "<span>g = 1 (evidence for)</span>"
        + '<span class="wm-key" style="margin-left:8px;opacity:.55">faded = not scored</span></div>'
    )


# ---------------------------------------------------------------- charts

def evidence_chart(series: list[dict], width: int = 820, height: int = 300) -> str:
    """Running z-score against token index, with the keyless null band behind it.

    Each series is {label, values, color}. `values` may contain NaN for
    positions that carried no evidence.
    """
    length = max((len(s["values"]) for s in series), default=1)
    finite = [v for s in series for v in s["values"] if not math.isnan(v)]
    hi = max(4.0, max(finite, default=0.0) * 1.12)
    lo = min(-3.0, min(finite, default=0.0) * 1.12)

    f = Frame(width, height, right=112).domain(0, max(length - 1, 1), lo, hi)
    parts = [
        f'<svg viewBox="0 0 {width} {height}" role="img" '
        f'aria-label="Running detection z-score by token position">'
    ]

    # null band: where a keyless text spends 95% of its time
    y_hi, y_lo = f.py(1.96), f.py(-1.96)
    parts.append(
        f'<rect x="{f.l}" y="{y_hi:.1f}" width="{f.w - f.r - f.l:.1f}" '
        f'height="{y_lo - y_hi:.1f}" fill="var(--wm-grid)" opacity="0.6"/>'
    )
    parts.append(_grid(f, _ticks(lo, hi), _ticks(0, length - 1), "token position", "z"))
    parts.append(
        f'<text x="{f.w - f.r - 6}" y="{y_hi - 5:.1f}" text-anchor="end" font-size="10.5" '
        f'fill="var(--wm-muted)">95% band for un-watermarked text</text>'
    )

    # p = 0.001 reference
    y3 = f.py(3.09)
    if lo < 3.09 < hi:
        parts.append(
            f'<line x1="{f.l}" y1="{y3:.1f}" x2="{f.w - f.r}" y2="{y3:.1f}" '
            f'stroke="var(--wm-axis)" stroke-width="1" stroke-dasharray="3 4"/>'
            f'<text x="{f.l + 6}" y="{y3 - 5:.1f}" font-size="10.5" '
            f'fill="var(--wm-muted)">p = 0.001</text>'
        )

    for s in series:
        vals = s["values"]
        xs = [f.px(i) for i in range(len(vals))]
        ys = [f.py(v) if not math.isnan(v) else float("nan") for v in vals]
        parts.append(
            f'<path d="{_path(xs, ys)}" fill="none" stroke="{s["color"]}" '
            f'stroke-width="2" stroke-linejoin="round" stroke-linecap="round"/>'
        )
        idx = [i for i, v in enumerate(vals) if not math.isnan(v)]
        if idx:
            last = idx[-1]
            parts.append(
                f'<circle cx="{xs[last]:.1f}" cy="{ys[last]:.1f}" r="4" fill="{s["color"]}" '
                f'stroke="var(--wm-surface)" stroke-width="2"/>'
                f'<text x="{xs[last] + 9:.1f}" y="{ys[last] + 4:.1f}" font-size="11.5" '
                f'fill="var(--wm-ink2)">{esc(s["label"])}</text>'
            )
    parts.append("</svg>")
    return "".join(parts)


def null_distribution(r: DetectionResult, width: int = 820, height: int = 250) -> str:
    """Where the observed count of 1s falls against the keyless null."""
    n = max(r.n_scored, 1)
    mu, sigma = n * 0.5, math.sqrt(n * 0.25)
    lo = max(0, mu - 4.5 * sigma)
    hi = min(n, max(mu + 4.5 * sigma, r.successes + 0.6 * sigma))
    f = Frame(width, height, right=30).domain(lo, hi, 0, 1.08)

    xs = np.linspace(lo, hi, 240)
    dens = np.exp(-0.5 * ((xs - mu) / sigma) ** 2)
    pts = " ".join(f"{f.px(x):.1f},{f.py(d):.1f}" for x, d in zip(xs, dens))
    parts = [
        f'<svg viewBox="0 0 {width} {height}" role="img" '
        f'aria-label="Observed g-value count against the keyless null distribution">',
        _grid(f, [], _ticks(lo, hi, 6), "number of g = 1 bits", ""),
        f'<polygon points="{f.px(lo):.1f},{f.py(0):.1f} {pts} {f.px(hi):.1f},{f.py(0):.1f}" '
        f'fill="var(--wm-grid)" stroke="var(--wm-axis)" stroke-width="1.5"/>',
        f'<text x="{f.px(mu):.1f}" y="{f.py(1.0) - 8:.1f}" text-anchor="middle" '
        f'font-size="11" fill="var(--wm-muted)">what a keyless text does</text>',
    ]

    x_obs = f.px(min(max(r.successes, lo), hi))
    # When the observed count sits near the mean the two captions would collide,
    # so drop the marker's label to the baseline instead of stacking them.
    crowded = abs(x_obs - f.px(mu)) < 140
    label_y = f.py(0) - 10 if crowded else f.t + 6
    dot_y = f.py(0) if crowded else f.t + 2
    parts.append(
        f'<line x1="{x_obs:.1f}" y1="{f.t}" x2="{x_obs:.1f}" y2="{f.py(0):.1f}" '
        f'stroke="var(--wm-critical)" stroke-width="2"/>'
        f'<circle cx="{x_obs:.1f}" cy="{dot_y:.1f}" r="4.5" fill="var(--wm-critical)" '
        f'stroke="var(--wm-surface)" stroke-width="2"/>'
    )
    anchor = "end" if x_obs > f.w * 0.62 else "start"
    dx = -10 if anchor == "end" else 10
    parts.append(
        f'<text x="{x_obs + dx:.1f}" y="{label_y:.1f}" text-anchor="{anchor}" font-size="11.5" '
        f'font-weight="600" fill="var(--wm-critical)">observed: {r.successes} of {n}</text>'
    )
    parts.append("</svg>")
    return "".join(parts)


def entropy_chart(entropy: np.ndarray, width: int = 820, height: int = 170) -> str:
    """Per-step entropy -- the budget the watermark has to work with."""
    if len(entropy) == 0:
        return ""
    hi = max(1.0, float(np.max(entropy)) * 1.15)
    f = Frame(width, height, top=16, bottom=30, right=30).domain(0, max(len(entropy) - 1, 1), 0, hi)
    xs = [f.px(i) for i in range(len(entropy))]
    ys = [f.py(float(v)) for v in entropy]
    area = (
        f"M{xs[0]:.1f} {f.py(0):.1f} "
        + " ".join(f"L{x:.1f} {y:.1f}" for x, y in zip(xs, ys))
        + f" L{xs[-1]:.1f} {f.py(0):.1f} Z"
    )
    return (
        f'<svg viewBox="0 0 {width} {height}" role="img" '
        f'aria-label="Model entropy per generated token">'
        + _grid(f, _ticks(0, hi, 3), _ticks(0, len(entropy) - 1), "token position", "bits")
        + f'<path d="{area}" fill="var(--wm-entropy)" opacity="0.16"/>'
        + f'<path d="{_path(xs, ys)}" fill="none" stroke="var(--wm-entropy)" stroke-width="2"/>'
        + "</svg>"
    )


def line_band_chart(
    x: list[float],
    y: list[float],
    lo: list[float],
    hi: list[float],
    xlabel: str,
    ylabel: str,
    threshold: float | None = 3.09,
    threshold_label: str = "p = 0.001",
    width: int = 820,
    height: int = 300,
) -> str:
    """One series with an uncertainty band -- used for the robustness sweeps."""
    ymax = max(max(hi), threshold or 0) * 1.12
    ymin = min(0.0, min(lo) * 1.12)
    f = Frame(width, height, right=34).domain(min(x), max(x), ymin, ymax)
    band = (
        " ".join(f"{'M' if i == 0 else 'L'}{f.px(xv):.1f} {f.py(h):.1f}" for i, (xv, h) in enumerate(zip(x, hi)))
        + " "
        + " ".join(f"L{f.px(xv):.1f} {f.py(l):.1f}" for xv, l in zip(reversed(x), reversed(lo)))
        + " Z"
    )
    parts = [
        f'<svg viewBox="0 0 {width} {height}" role="img" aria-label="{esc(ylabel)} against {esc(xlabel)}">',
        _grid(f, _ticks(ymin, ymax), _ticks(min(x), max(x), 6), xlabel, ylabel),
        f'<path d="{band}" fill="var(--wm-mark)" opacity="0.15"/>',
    ]
    if threshold is not None and ymin < threshold < ymax:
        yt = f.py(threshold)
        parts.append(
            f'<line x1="{f.l}" y1="{yt:.1f}" x2="{f.w - f.r}" y2="{yt:.1f}" '
            f'stroke="var(--wm-critical)" stroke-width="1" stroke-dasharray="3 4"/>'
            f'<text x="{f.l + 6}" y="{yt - 5:.1f}" font-size="10.5" '
            f'fill="var(--wm-critical)">{esc(threshold_label)}</text>'
        )
    xs = [f.px(v) for v in x]
    ys = [f.py(v) for v in y]
    parts.append(
        f'<path d="{_path(xs, ys)}" fill="none" stroke="var(--wm-mark)" stroke-width="2" '
        f'stroke-linejoin="round"/>'
    )
    for xv, yv in zip(xs, ys):
        parts.append(
            f'<circle cx="{xv:.1f}" cy="{yv:.1f}" r="4" fill="var(--wm-mark)" '
            f'stroke="var(--wm-surface)" stroke-width="2"/>'
        )
    parts.append("</svg>")
    return "".join(parts)


# ---------------------------------------------------------------- bracket

def bracket(trace: StepTrace, candidate_text: list[str], width: int = 880) -> str:
    """Draw the elimination bracket that produced one token.

    Column 0 holds the i.i.d. candidate draws; each later column holds that
    layer's winners. A node is tinted by the g-bit refereeing its current match:
    red for 1, blue for 0. Matches where both sides carry the same bit are
    settled by a coin and are drawn neutral -- they contribute no watermark
    signal, which is exactly why low-entropy text is hard to watermark.
    """
    depth = trace.depth
    n = len(trace.candidates)
    node_h, gap = 30, 10
    height = max(n * (node_h + gap) + 56, 180)
    col_w = (width - 24) / (depth + 1)
    node_w = min(col_w - 26, 158)

    won = int(trace.winner_g.sum())   # g-bits the emitted token carries

    def pos(col: int, i: int) -> tuple[float, float]:
        count = n >> col
        span = height - 46
        y = 40 + (i + 0.5) * span / count
        return 12 + col * col_w, y

    # winners per column: column 0 is every candidate
    cols: list[list[int]] = [list(range(n))]
    for layer in range(depth):
        cols.append([m.winner for m in trace.matches if m.layer == layer])

    parts = [
        f'<svg viewBox="0 0 {width} {height}" role="img" '
        f'aria-label="Tournament bracket for one generated token">'
    ]

    # Column headers. The bit printed on a node is the referee of the match that
    # node is about to play, so the subtitle names g(c+1), not g(c).
    for c in range(depth + 1):
        x, _ = pos(c, 0)
        if c == 0:
            title, sub = f"{n} candidate draws", f"next match refereed by g|{c + 1}"
        elif c < depth:
            title, sub = f"layer {c} winners", f"next match refereed by g|{c + 1}"
        else:
            title, sub = "emitted token", f"carries g = {won}/{depth}"
        parts.append(
            f'<text x="{x:.1f}" y="20" font-size="11" font-weight="600" '
            f'fill="var(--wm-ink2)">{esc(title)}</text>'
        )
        head, _, idx = sub.partition("|")
        parts.append(
            f'<text x="{x:.1f}" y="33" font-size="10" fill="var(--wm-muted)">{esc(head)}'
            + (f'<tspan baseline-shift="sub" font-size="8">{esc(idx)}</tspan>' if idx else "")
            + "</text>"
        )

    # edges
    for m in trace.matches:
        child_col = m.layer + 1
        child_idx = cols[child_col].index(m.winner) if m.winner in cols[child_col] else 0
        # locate the index of each parent within its column
        for slot in (m.left, m.right):
            pi = cols[m.layer].index(slot)
            x0, y0 = pos(m.layer, pi)
            x1, y1 = pos(child_col, child_idx)
            mid = x0 + node_w + (x1 - x0 - node_w) / 2
            advanced = slot == m.winner
            parts.append(
                f'<path d="M{x0 + node_w:.1f} {y0:.1f} H{mid:.1f} V{y1:.1f} H{x1:.1f}" '
                f'fill="none" stroke="var(--wm-axis)" stroke-width="{2 if advanced else 1}" '
                f'opacity="{0.9 if advanced else 0.28}"/>'
            )
        if m.tie:
            x1, y1 = pos(child_col, child_idx)
            parts.append(
                f'<text x="{x1 - 13:.1f}" y="{y1 + 4:.1f}" font-size="12" text-anchor="middle" '
                f'fill="var(--wm-warning)" aria-label="tie broken by coin flip">⟳</text>'
            )

    # nodes
    for c in range(depth + 1):
        for i, slot in enumerate(cols[c]):
            x, y = pos(c, i)
            g_bit = int(trace.g[slot, c]) if c < depth else None
            is_final = c == depth
            alive = slot in cols[min(c + 1, depth)] or is_final
            if is_final:
                fill, stroke = "var(--wm-surface)", "var(--wm-critical)"
            elif g_bit == 1:
                fill, stroke = theme_var("div_hi", 0.14), "var(--wm-div_hi)"
            else:
                fill, stroke = theme_var("div_lo", 0.14), "var(--wm-div_lo)"
            opacity = 1.0 if alive else 0.42
            piece = candidate_text[slot]
            prob = float(trace.probs[slot])
            tip = (
                f"{piece!r}  p={prob:.3f}  "
                + "  ".join(f"g{j+1}={int(trace.g[slot, j])}" for j in range(depth))
            )
            parts.append(
                f'<g opacity="{opacity}"><title>{esc(tip)}</title>'
                f'<rect x="{x:.1f}" y="{y - node_h/2:.1f}" width="{node_w:.1f}" height="{node_h}" '
                f'rx="2" fill="{fill}" stroke="{stroke}" stroke-width="{2 if is_final or alive else 1}"/>'
                f'<text x="{x + 9:.1f}" y="{y + 4:.1f}" font-size="12" '
                f'font-family="ui-monospace,SFMono-Regular,Menlo,monospace" '
                f'fill="var(--wm-ink)">{esc(token_label(piece, 11))}</text>'
                f'<text x="{x + node_w - 8:.1f}" y="{y + 4:.1f}" text-anchor="end" font-size="10.5" '
                f'fill="var(--wm-muted)">'
                f'{"g=" + str(g_bit) if g_bit is not None else f"{won}/{depth}"}</text>'
                f"</g>"
            )
    parts.append("</svg>")
    return "".join(parts)


def theme_var(role: str, alpha: float) -> str:
    """A translucent fill derived from a palette role, valid in both modes."""
    return f"color-mix(in srgb, var(--wm-{role}) {int(alpha*100)}%, var(--wm-surface))"


def bracket_table(trace: StepTrace, candidate_text: list[str]) -> str:
    depth = trace.depth
    head = "".join(f"<th>g<sub>{j+1}</sub></th>" for j in range(depth))
    rows = []
    order = np.argsort(-trace.probs)
    for slot in order:
        slot = int(slot)
        cells = "".join(
            f'<td style="color:var(--wm-div_{"hi" if trace.g[slot,j] else "lo"})">'
            f"{int(trace.g[slot, j])}</td>"
            for j in range(depth)
        )
        win = " class=\"wm-winner\"" if slot == trace.winner_slot else ""
        mark = " ←" if slot == trace.winner_slot else ""
        rows.append(
            f"<tr{win}><td class=\"wm-mono\">{esc(token_label(candidate_text[slot], 16))}{mark}</td>"
            f"<td>{trace.probs[slot]:.4f}</td>{cells}</tr>"
        )
    return (
        '<div class="wm-scroll"><table class="wm-table">'
        f"<thead><tr><th>candidate</th><th>model p</th>{head}</tr></thead>"
        f"<tbody>{''.join(rows)}</tbody></table></div>"
    )


# ---------------------------------------------------------------- explainer

def mechanism_diagram(width: int = 880) -> str:
    """Schematic of the whole scheme: how a token is chosen, and how it is read back."""
    height, top, ph = 372, 34, 200
    pad, gap = 8, 18
    pw = (width - 2 * pad - 2 * gap) / 3

    def panel(i: int, n: str, title: str) -> tuple[float, str]:
        x = pad + i * (pw + gap)
        return x, (
            f'<rect x="{x:.1f}" y="{top}" width="{pw:.1f}" height="{ph}" rx="0" '
            f'fill="none" stroke="var(--wm-ink)" stroke-width="1"/>'
            f'<rect x="{x:.1f}" y="{top}" width="{pw:.1f}" height="3" fill="var(--wm-ink)"/>'
            f'<text x="{x + 14:.1f}" y="{top + 26}" font-size="10.5" font-weight="700" '
            f'fill="var(--wm-muted)">{n}</text>'
            f'<text x="{x + 30:.1f}" y="{top + 26}" font-size="11.5" font-weight="600" '
            f'fill="var(--wm-ink)">{esc(title)}</text>'
        )

    def line(x, y, txt, size=10.5, fill="var(--wm-ink2)"):
        return (f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" fill="{fill}">'
                f'{esc(txt)}</text>')

    p = [f'<svg viewBox="0 0 {width} {height}" role="img" aria-label="How tournament '
         f'sampling embeds the watermark and how a detector reads it back">']

    # ---- 1. the model proposes -------------------------------------------
    x1, m = panel(0, "1", "The model proposes")
    p.append(m)
    p.append(line(x1 + 14, top + 50, "Its next-token distribution."))
    bars = [0.95, 0.72, 0.58, 0.44, 0.37, 0.29, 0.22, 0.14]
    bw, base = 15, top + 132
    for i, h in enumerate(bars):
        bx = x1 + 22 + i * (bw + 7)
        p.append(
            f'<rect x="{bx:.1f}" y="{base - h * 58:.1f}" width="{bw}" height="{h * 58:.1f}" '
            f'rx="1" fill="var(--wm-ink2)" opacity="{0.32 + 0.5 * h:.2f}"/>'
        )
    p.append(line(x1 + 14, top + 158, "Draw 2\u1d39 candidates from it \u2014"))
    p.append(line(x1 + 14, top + 172, "every one already plausible."))

    # ---- 2. the key referees ---------------------------------------------
    x2, m = panel(1, "2", "The key referees")
    p.append(m)
    p.append(line(x2 + 14, top + 50, "key + the last H tokens \u2192 one fair"))
    p.append(line(x2 + 14, top + 64, "coin per candidate: its g-value."))
    p.append(line(x2 + 14, top + 78, "A 1 beats a 0. Ties go to a coin."))

    bx0, by0, nh, ngap = x2 + 22, top + 92, 9, 3
    cols = [8, 4, 2, 1]
    span = cols[0] * (nh + ngap)
    colw = (pw - 62) / 3
    for c, cnt in enumerate(cols):
        for i in range(cnt):
            cy = by0 + (i + 0.5) * span / cnt - nh / 2
            cx = bx0 + c * colw
            one = (i + c) % 2 == 0
            col = "var(--wm-div_hi)" if one else "var(--wm-div_lo)"
            p.append(
                f'<rect x="{cx:.1f}" y="{cy:.1f}" width="26" height="{nh}" rx="1" '
                f'fill="{col}" opacity="{0.95 if c == 3 else 0.36 + 0.14 * c:.2f}"/>'
            )
            if c < 3:
                nx = bx0 + (c + 1) * colw
                ny = by0 + ((i // 2) + 0.5) * span / cols[c + 1]
                p.append(
                    f'<path d="M{cx + 26:.1f} {cy + nh/2:.1f} H{cx + 26 + (colw-26)/2:.1f} '
                    f'V{ny:.1f} H{nx:.1f}" fill="none" stroke="var(--wm-axis)" '
                    f'stroke-width="1" opacity="0.6"/>'
                )

    # ---- 3. the winner carries it ----------------------------------------
    x3, m = panel(2, "3", "The winner carries it")
    p.append(m)
    p.append(
        f'<rect x="{x3 + 22:.1f}" y="{top + 54}" width="118" height="36" rx="2" '
        f'fill="color-mix(in srgb, var(--wm-div_hi) 16%, var(--wm-surface))" '
        f'stroke="var(--wm-div_hi)" stroke-width="2"/>'
        f'<text x="{x3 + 81:.1f}" y="{top + 77}" text-anchor="middle" font-size="13.5" '
        f'font-family="ui-monospace,SFMono-Regular,Menlo,monospace" '
        f'fill="var(--wm-ink)">\u00b7the</text>'
        f'<text x="{x3 + 152:.1f}" y="{top + 77}" font-size="11" '
        f'fill="var(--wm-muted)">g = 1</text>'
    )
    for i, t in enumerate([
        "Emitted. The model\u2019s beliefs were",
        "never altered, so the prose stays",
        "fluent \u2014 but its g-values now lean",
        "toward 1 wherever there was a choice.",
    ]):
        p.append(line(x3 + 14, top + 120 + i * 14, t))

    # ---- arrows between panels -------------------------------------------
    for i in range(2):
        ax = pad + (i + 1) * pw + i * gap + gap / 2
        p.append(
            f'<path d="M{ax - 5:.1f} {top + ph/2:.1f} l7 0 m-7 -4 l5 4 l-5 4" '
            f'fill="none" stroke="var(--wm-muted)" stroke-width="1.5" '
            f'stroke-linecap="round" stroke-linejoin="round"/>'
        )

    # ---- detection strip --------------------------------------------------
    sy = top + ph + 34
    p.append(
        f'<line x1="{pad}" y1="{sy - 22:.1f}" x2="{width - pad}" y2="{sy - 22:.1f}" '
        f'stroke="var(--wm-ink)" stroke-width="1"/>'
    )
    p.append(line(pad + 2, sy, "Detection needs only the text and the key", 12, "var(--wm-ink)"))
    p.append(line(pad + 2, sy + 17,
                  "Recompute every g-value from the tokens themselves, and average them.", 10.5))
    ly, lx0, lx1 = sy + 50, pad + 8, width - pad - 8
    p.append(
        f'<line x1="{lx0}" y1="{ly}" x2="{lx1}" y2="{ly}" stroke="var(--wm-axis)" '
        f'stroke-width="2" stroke-linecap="round"/>'
    )
    for frac, label, color, sub in (
        (0.26, "0.500", "var(--wm-plain)", "any text written without the key"),
        (0.76, "above 0.5", "var(--wm-mark)", "text this key generated"),
    ):
        mx = lx0 + frac * (lx1 - lx0)
        p.append(
            f'<circle cx="{mx:.1f}" cy="{ly}" r="5.5" fill="{color}" '
            f'stroke="var(--wm-surface)" stroke-width="2"/>'
            f'<text x="{mx:.1f}" y="{ly - 13}" text-anchor="middle" font-size="12" '
            f'font-weight="700" fill="{color}">{esc(label)}</text>'
            f'<text x="{mx:.1f}" y="{ly + 21}" text-anchor="middle" font-size="10.5" '
            f'fill="var(--wm-muted)">{esc(sub)}</text>'
        )
    p.append("</svg>")
    return "".join(p)
