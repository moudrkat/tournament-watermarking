/* Inline-SVG visualisations -- a port of viz.py.
 * Everything is driven by the CSS custom properties in theme.css, so one markup
 * string renders correctly on paper and in the night edition alike.
 */

const N_BUCKETS = 9;

export const esc = (s) => String(s).replace(/[&<>"']/g,
  (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));

export function tokenLabel(piece, limit = 12) {
  let s = String(piece).replace(/\n/g, "⏎").replace(/\t/g, "→").replace(/ /g, "·");
  if (s.length > limit) s = s.slice(0, limit - 1) + "…";
  return s || "∅";
}

export const bucket = (v) =>
  Math.min(N_BUCKETS - 1, Math.round(Math.max(0, Math.min(1, v)) * (N_BUCKETS - 1)));

/* ------------------------------------------------------------- frame */

class Frame {
  constructor(w, h, { left = 52, right = 76, top = 18, bottom = 34 } = {}) {
    Object.assign(this, { w, h, l: left, r: right, t: top, b: bottom });
    this.x0 = 0; this.x1 = 1; this.y0 = 0; this.y1 = 1;
  }
  domain(x0, x1, y0, y1) {
    this.x0 = x0; this.x1 = x1 !== x0 ? x1 : x0 + 1;
    this.y0 = y0; this.y1 = y1 !== y0 ? y1 : y0 + 1;
    return this;
  }
  px(v) { return this.l + (v - this.x0) / (this.x1 - this.x0) * (this.w - this.l - this.r); }
  py(v) { return this.h - this.b - (v - this.y0) / (this.y1 - this.y0) * (this.h - this.t - this.b); }
}

function ticks(lo, hi, target = 5) {
  const span = hi - lo;
  if (span <= 0) return [lo];
  const raw = span / target;
  const mag = Math.pow(10, Math.floor(Math.log10(raw)));
  const step = [1, 2, 2.5, 5, 10].map((m) => m * mag)
    .reduce((a, b) => (Math.abs(b - raw) < Math.abs(a - raw) ? b : a));
  const out = [];
  for (let v = Math.ceil(lo / step) * step; v <= hi + step * 1e-9; v += step) {
    out.push(Math.round(v * 1e10) / 1e10);
  }
  return out;
}

const fmt = (v) => (v === Math.round(v) ? String(Math.round(v)) : String(+v.toFixed(4)));

function path(xs, ys) {
  const parts = [];
  let pen = false;
  for (let i = 0; i < xs.length; i++) {
    if (!Number.isFinite(ys[i])) { pen = false; continue; }
    parts.push(`${pen ? "L" : "M"}${xs[i].toFixed(2)} ${ys[i].toFixed(2)}`);
    pen = true;
  }
  return parts.join(" ");
}

function grid(f, yt, xt, xlabel, ylabel) {
  let s = "";
  for (const t of yt) {
    const y = f.py(t);
    s += `<line x1="${f.l}" y1="${y.toFixed(1)}" x2="${f.w - f.r}" y2="${y.toFixed(1)}" stroke="var(--wm-grid)" stroke-width="1"/>`
      + `<text x="${f.l - 8}" y="${(y + 4).toFixed(1)}" text-anchor="end" font-size="11" fill="var(--wm-muted)">${fmt(t)}</text>`;
  }
  for (const t of xt) {
    s += `<text x="${f.px(t).toFixed(1)}" y="${f.h - f.b + 17}" text-anchor="middle" font-size="11" fill="var(--wm-muted)">${fmt(t)}</text>`;
  }
  s += `<line x1="${f.l}" y1="${f.h - f.b}" x2="${f.w - f.r}" y2="${f.h - f.b}" stroke="var(--wm-axis)" stroke-width="1"/>`
    + `<text x="${f.w - f.r}" y="${f.h - 4}" text-anchor="end" font-size="11" fill="var(--wm-muted)">${esc(xlabel)}</text>`
    + `<text x="${f.l - 8}" y="${f.t - 5}" text-anchor="end" font-size="11" fill="var(--wm-muted)">${esc(ylabel)}</text>`;
  return s;
}

export function legend(items) {
  return `<div class="wm-legend">` + items.map(([l, c]) =>
    `<span class="wm-key"><span class="wm-swatch" style="background:${c}"></span>${esc(l)}</span>`).join("") + `</div>`;
}

/* -------------------------------------------------------------- cards */

const VERDICT = {
  "watermarked":        ["critical", "◉", "Watermark detected"],
  "likely watermarked": ["serious",  "◑", "Watermark likely"],
  "no evidence":        ["good",     "○", "No watermark evidence"],
  "inconclusive":       ["warning",  "△", "Too little text to judge"],
};

/** Two significant figures, switching to exponent form the way "%.2g" does. */
function g2(x) {
  if (x === 0) return "0";
  const e = Math.floor(Math.log10(Math.abs(x)));
  return e < -4 || e >= 2 ? x.toExponential(1) : String(+x.toPrecision(2));
}

export function verdictCard(title, subtitle, r) {
  const [role, glyph, label] = VERDICT[r.verdict];
  const p = r.pValue < 1e-16 ? "&lt; 1e-16" : g2(r.pValue);
  return `
<div class="wm-card">
  <div class="wm-eyebrow">${esc(title)}</div>
  <div class="wm-hero">${r.score.toFixed(3)}</div>
  <div class="wm-sub">mean g-value &middot; a keyless text averages 0.500</div>
  <div class="wm-badge" style="color:var(--wm-${role})"><span aria-hidden="true">${glyph}</span>${esc(label)}</div>
  <div class="wm-stats">
    <div><div class="wm-stat-l">p-value</div><div class="wm-stat-v">${p}</div></div>
    <div><div class="wm-stat-l">z-score</div><div class="wm-stat-v">${r.z >= 0 ? "+" : ""}${r.z.toFixed(2)}</div></div>
    <div><div class="wm-stat-l">tokens scored</div><div class="wm-stat-v">${r.nTokens}</div></div>
    <div><div class="wm-stat-l">evidence bits</div><div class="wm-stat-v">${r.nScored}</div></div>
  </div>
  <div class="wm-note">${esc(subtitle)}</div>
</div>`;
}

export function tokenStream(pieces, perToken, depth) {
  const spans = pieces.map((piece, i) => {
    const v = perToken[i];
    if (!Number.isFinite(v)) {
      return `<span class="wm-tok wm-skip" title="not scored: repeated context or too close to the start">${esc(piece)}</span>`;
    }
    return `<span class="wm-tok wm-g${bucket(v)}" title="g = ${Math.round(v * depth)}/${depth} = ${v.toFixed(2)}">${esc(piece)}</span>`;
  });
  return `<div class="wm-stream">${spans.join("")}</div>`;
}

export function streamLegend() {
  const steps = Array.from({ length: N_BUCKETS },
    (_, i) => `<span class="wm-swatch wm-g${i}" style="width:18px"></span>`).join("");
  return `<div class="wm-legend"><span>g = 0 (evidence against)</span>${steps}`
    + `<span>g = 1 (evidence for)</span>`
    + `<span class="wm-key" style="margin-left:8px;opacity:.55">faded = not scored</span></div>`;
}

/* ------------------------------------------------------------- charts */

export function evidenceChart(series, width = 820, height = 300) {
  const length = Math.max(...series.map((s) => s.values.length), 1);
  const finite = series.flatMap((s) => s.values.filter(Number.isFinite));
  const hi = Math.max(4, (finite.length ? Math.max(...finite) : 0) * 1.12);
  const lo = Math.min(-3, (finite.length ? Math.min(...finite) : 0) * 1.12);
  const f = new Frame(width, height, { right: 112 }).domain(0, Math.max(length - 1, 1), lo, hi);

  const yHi = f.py(1.96), yLo = f.py(-1.96);
  let s = `<svg viewBox="0 0 ${width} ${height}" role="img" aria-label="Running detection z-score by token position">`
    + `<rect x="${f.l}" y="${yHi.toFixed(1)}" width="${(f.w - f.r - f.l).toFixed(1)}" height="${(yLo - yHi).toFixed(1)}" fill="var(--wm-grid)" opacity="0.6"/>`
    + grid(f, ticks(lo, hi), ticks(0, length - 1), "token position", "z")
    + `<text x="${f.w - f.r - 6}" y="${(yHi - 5).toFixed(1)}" text-anchor="end" font-size="10.5" fill="var(--wm-muted)">95% band for un-watermarked text</text>`;

  if (lo < 3.09 && 3.09 < hi) {
    const y3 = f.py(3.09);
    s += `<line x1="${f.l}" y1="${y3.toFixed(1)}" x2="${f.w - f.r}" y2="${y3.toFixed(1)}" stroke="var(--wm-axis)" stroke-width="1" stroke-dasharray="3 4"/>`
      + `<text x="${f.l + 6}" y="${(y3 - 5).toFixed(1)}" font-size="10.5" fill="var(--wm-muted)">p = 0.001</text>`;
  }
  for (const ser of series) {
    const xs = ser.values.map((_, i) => f.px(i));
    const ys = ser.values.map((v) => (Number.isFinite(v) ? f.py(v) : NaN));
    s += `<path d="${path(xs, ys)}" fill="none" stroke="${ser.color}" stroke-width="2" stroke-linejoin="round" stroke-linecap="round"/>`;
    let last = -1;
    for (let i = 0; i < ys.length; i++) if (Number.isFinite(ys[i])) last = i;
    if (last >= 0) {
      s += `<circle cx="${xs[last].toFixed(1)}" cy="${ys[last].toFixed(1)}" r="4" fill="${ser.color}" stroke="var(--wm-surface)" stroke-width="2"/>`
        + `<text x="${(xs[last] + 9).toFixed(1)}" y="${(ys[last] + 4).toFixed(1)}" font-size="11.5" fill="var(--wm-ink2)">${esc(ser.label)}</text>`;
    }
  }
  return s + "</svg>";
}

export function nullDistribution(r, width = 820, height = 250) {
  const n = Math.max(r.nScored, 1);
  const mu = n * 0.5, sigma = Math.sqrt(n * 0.25);
  const lo = Math.max(0, mu - 4.5 * sigma);
  const hi = Math.min(n, Math.max(mu + 4.5 * sigma, r.successes + 0.6 * sigma));
  const f = new Frame(width, height, { right: 30 }).domain(lo, hi, 0, 1.08);

  const pts = [];
  for (let i = 0; i < 240; i++) {
    const x = lo + (hi - lo) * i / 239;
    pts.push(`${f.px(x).toFixed(1)},${f.py(Math.exp(-0.5 * ((x - mu) / sigma) ** 2)).toFixed(1)}`);
  }
  let s = `<svg viewBox="0 0 ${width} ${height}" role="img" aria-label="Observed g-value count against the keyless null distribution">`
    + grid(f, [], ticks(lo, hi, 6), "number of g = 1 bits", "")
    + `<polygon points="${f.px(lo).toFixed(1)},${f.py(0).toFixed(1)} ${pts.join(" ")} ${f.px(hi).toFixed(1)},${f.py(0).toFixed(1)}" fill="var(--wm-grid)" stroke="var(--wm-axis)" stroke-width="1.5"/>`
    + `<text x="${f.px(mu).toFixed(1)}" y="${(f.py(1) - 8).toFixed(1)}" text-anchor="middle" font-size="11" fill="var(--wm-muted)">what a keyless text does</text>`;

  const xObs = f.px(Math.min(Math.max(r.successes, lo), hi));
  const crowded = Math.abs(xObs - f.px(mu)) < 140;
  const labelY = crowded ? f.py(0) - 10 : f.t + 6;
  const dotY = crowded ? f.py(0) : f.t + 2;
  const anchor = xObs > f.w * 0.62 ? "end" : "start";
  s += `<line x1="${xObs.toFixed(1)}" y1="${f.t}" x2="${xObs.toFixed(1)}" y2="${f.py(0).toFixed(1)}" stroke="var(--wm-critical)" stroke-width="2"/>`
    + `<circle cx="${xObs.toFixed(1)}" cy="${dotY.toFixed(1)}" r="4.5" fill="var(--wm-critical)" stroke="var(--wm-surface)" stroke-width="2"/>`
    + `<text x="${(xObs + (anchor === "end" ? -10 : 10)).toFixed(1)}" y="${labelY.toFixed(1)}" text-anchor="${anchor}" font-size="11.5" font-weight="600" fill="var(--wm-critical)">observed: ${r.successes} of ${n}</text>`;
  return s + "</svg>";
}

export function entropyChart(entropy, width = 820, height = 170) {
  if (!entropy.length) return "";
  const hi = Math.max(1, Math.max(...entropy) * 1.15);
  const f = new Frame(width, height, { top: 16, bottom: 30, right: 30 })
    .domain(0, Math.max(entropy.length - 1, 1), 0, hi);
  const xs = entropy.map((_, i) => f.px(i));
  const ys = entropy.map((v) => f.py(v));
  const area = `M${xs[0].toFixed(1)} ${f.py(0).toFixed(1)} `
    + xs.map((x, i) => `L${x.toFixed(1)} ${ys[i].toFixed(1)}`).join(" ")
    + ` L${xs[xs.length - 1].toFixed(1)} ${f.py(0).toFixed(1)} Z`;
  return `<svg viewBox="0 0 ${width} ${height}" role="img" aria-label="Model entropy per generated token">`
    + grid(f, ticks(0, hi, 3), ticks(0, entropy.length - 1), "token position", "bits")
    + `<path d="${area}" fill="var(--wm-entropy)" opacity="0.16"/>`
    + `<path d="${path(xs, ys)}" fill="none" stroke="var(--wm-entropy)" stroke-width="2"/></svg>`;
}

export function lineBandChart(x, y, lo, hi, xlabel, ylabel, threshold = 3.09,
                              thresholdLabel = "p = 0.001", width = 820, height = 300) {
  const ymax = Math.max(Math.max(...hi), threshold || 0) * 1.12;
  const ymin = Math.min(0, Math.min(...lo) * 1.12);
  const f = new Frame(width, height, { right: 34 }).domain(Math.min(...x), Math.max(...x), ymin, ymax);
  const band = x.map((xv, i) => `${i === 0 ? "M" : "L"}${f.px(xv).toFixed(1)} ${f.py(hi[i]).toFixed(1)}`).join(" ")
    + " " + x.map((xv, i) => [xv, lo[i]]).reverse()
        .map(([xv, l]) => `L${f.px(xv).toFixed(1)} ${f.py(l).toFixed(1)}`).join(" ") + " Z";
  let s = `<svg viewBox="0 0 ${width} ${height}" role="img" aria-label="${esc(ylabel)} against ${esc(xlabel)}">`
    + grid(f, ticks(ymin, ymax), ticks(Math.min(...x), Math.max(...x), 6), xlabel, ylabel)
    + `<path d="${band}" fill="var(--wm-mark)" opacity="0.15"/>`;
  if (threshold !== null && ymin < threshold && threshold < ymax) {
    const yt = f.py(threshold);
    s += `<line x1="${f.l}" y1="${yt.toFixed(1)}" x2="${f.w - f.r}" y2="${yt.toFixed(1)}" stroke="var(--wm-critical)" stroke-width="1" stroke-dasharray="3 4"/>`
      + `<text x="${f.l + 6}" y="${(yt - 5).toFixed(1)}" font-size="10.5" fill="var(--wm-critical)">${esc(thresholdLabel)}</text>`;
  }
  const xs = x.map((v) => f.px(v)), ys = y.map((v) => f.py(v));
  s += `<path d="${path(xs, ys)}" fill="none" stroke="var(--wm-mark)" stroke-width="2" stroke-linejoin="round"/>`;
  xs.forEach((xv, i) => {
    s += `<circle cx="${xv.toFixed(1)}" cy="${ys[i].toFixed(1)}" r="4" fill="var(--wm-mark)" stroke="var(--wm-surface)" stroke-width="2"/>`;
  });
  return s + "</svg>";
}

/* ------------------------------------------------------------ bracket */

export function bracket(trace, candidateText, width = 880) {
  const depth = trace.depth;
  const n = trace.candidates.length;
  const nodeH = 30, gap = 10;
  const height = Math.max(n * (nodeH + gap) + 56, 180);
  const colW = (width - 24) / (depth + 1);
  const nodeW = Math.min(colW - 26, 158);

  const cols = [Array.from({ length: n }, (_, i) => i)];
  for (let layer = 0; layer < depth; layer++) {
    cols.push(trace.matches.filter((m) => m.layer === layer).map((m) => m.winner));
  }
  const pos = (col, i) => {
    const count = cols[col].length;
    return [12 + col * colW, 40 + (i + 0.5) * (height - 46) / count];
  };

  let won = 0;
  for (const b of trace.g[trace.winnerSlot]) won += b;

  let s = `<svg viewBox="0 0 ${width} ${height}" role="img" aria-label="Tournament bracket for one generated token">`;

  for (let c = 0; c <= depth; c++) {
    const [x] = pos(c, 0);
    let title, head, idx;
    if (c === 0) { title = `${n} candidate draws`; head = "next match refereed by g"; idx = 1; }
    else if (c < depth) { title = `layer ${c} winners`; head = "next match refereed by g"; idx = c + 1; }
    else { title = "emitted token"; head = `carries g = ${won}/${depth}`; idx = null; }
    s += `<text x="${x.toFixed(1)}" y="20" font-size="11" font-weight="600" fill="var(--wm-ink2)">${esc(title)}</text>`
      + `<text x="${x.toFixed(1)}" y="33" font-size="10" fill="var(--wm-muted)">${esc(head)}`
      + (idx ? `<tspan baseline-shift="sub" font-size="8">${idx}</tspan>` : "") + `</text>`;
  }

  for (const m of trace.matches) {
    const childCol = m.layer + 1;
    const childIdx = Math.max(0, cols[childCol].indexOf(m.winner));
    for (const slot of [m.left, m.right]) {
      const pi = cols[m.layer].indexOf(slot);
      const [x0, y0] = pos(m.layer, pi);
      const [x1, y1] = pos(childCol, childIdx);
      const mid = x0 + nodeW + (x1 - x0 - nodeW) / 2;
      const advanced = slot === m.winner;
      s += `<path d="M${(x0 + nodeW).toFixed(1)} ${y0.toFixed(1)} H${mid.toFixed(1)} V${y1.toFixed(1)} H${x1.toFixed(1)}" fill="none" stroke="var(--wm-axis)" stroke-width="${advanced ? 2 : 1}" opacity="${advanced ? 0.9 : 0.28}"/>`;
    }
    if (m.tie) {
      const [x1, y1] = pos(childCol, childIdx);
      s += `<text x="${(x1 - 13).toFixed(1)}" y="${(y1 + 4).toFixed(1)}" font-size="12" text-anchor="middle" fill="var(--wm-warning)" aria-label="tie settled at random">⟳</text>`;
    }
  }

  for (let c = 0; c <= depth; c++) {
    cols[c].forEach((slot, i) => {
      const [x, y] = pos(c, i);
      const isFinal = c === depth;
      const gBit = isFinal ? null : trace.g[slot][c];
      const alive = isFinal || cols[Math.min(c + 1, depth)].includes(slot);
      let fill, stroke;
      if (isFinal) { fill = "var(--wm-surface)"; stroke = "var(--wm-critical)"; }
      else if (gBit === 1) { fill = "color-mix(in srgb, var(--wm-div_hi) 14%, var(--wm-surface))"; stroke = "var(--wm-div_hi)"; }
      else { fill = "color-mix(in srgb, var(--wm-div_lo) 14%, var(--wm-surface))"; stroke = "var(--wm-div_lo)"; }
      const piece = candidateText[slot];
      const tip = `${JSON.stringify(piece)}  p=${trace.probs[slot].toFixed(3)}  `
        + trace.g[slot].map((b, j) => `g${j + 1}=${b}`).join("  ");
      s += `<g opacity="${alive ? 1 : 0.42}"><title>${esc(tip)}</title>`
        + `<rect x="${x.toFixed(1)}" y="${(y - nodeH / 2).toFixed(1)}" width="${nodeW.toFixed(1)}" height="${nodeH}" rx="2" fill="${fill}" stroke="${stroke}" stroke-width="${isFinal || alive ? 2 : 1}"/>`
        + `<text x="${(x + 9).toFixed(1)}" y="${(y + 4).toFixed(1)}" font-size="12" font-family="ui-monospace,SFMono-Regular,Menlo,monospace" fill="var(--wm-ink)">${esc(tokenLabel(piece, 11))}</text>`
        + `<text x="${(x + nodeW - 8).toFixed(1)}" y="${(y + 4).toFixed(1)}" text-anchor="end" font-size="10.5" fill="var(--wm-muted)">${gBit !== null ? "g=" + gBit : won + "/" + depth}</text></g>`;
    });
  }
  return s + "</svg>";
}

export function bracketTable(trace, candidateText) {
  const depth = trace.depth;
  const head = Array.from({ length: depth }, (_, j) => `<th>g<sub>${j + 1}</sub></th>`).join("");
  const order = Array.from(trace.candidates.keys()).sort((a, b) => trace.probs[b] - trace.probs[a]);
  const rows = order.map((slot) => {
    const cells = trace.g[slot].map((b) =>
      `<td style="color:var(--wm-div_${b ? "hi" : "lo"})">${b}</td>`).join("");
    const win = slot === trace.winnerSlot;
    return `<tr${win ? ' class="wm-winner"' : ""}><td class="wm-mono">${esc(tokenLabel(candidateText[slot], 16))}${win ? " ←" : ""}</td>`
      + `<td>${trace.probs[slot].toFixed(4)}</td>${cells}</tr>`;
  }).join("");
  return `<div class="wm-scroll"><table class="wm-table"><thead><tr><th>candidate</th><th>model p</th>${head}</tr></thead><tbody>${rows}</tbody></table></div>`;
}

/* ---------------------------------------------------------- explainer */

export function mechanismDiagram(width = 880) {
  const height = 372, top = 34, ph = 200, pad = 8, gap = 18;
  const pw = (width - 2 * pad - 2 * gap) / 3;
  const line = (x, y, txt, size = 10.5, fill = "var(--wm-ink2)") =>
    `<text x="${x.toFixed(1)}" y="${y.toFixed(1)}" font-size="${size}" fill="${fill}">${esc(txt)}</text>`;
  const panel = (i, n, title) => {
    const x = pad + i * (pw + gap);
    return [x, `<rect x="${x.toFixed(1)}" y="${top}" width="${pw.toFixed(1)}" height="${ph}" rx="0" fill="none" stroke="var(--wm-ink)" stroke-width="1"/>`
      + `<rect x="${x.toFixed(1)}" y="${top}" width="${pw.toFixed(1)}" height="3" fill="var(--wm-ink)"/>`
      + `<text x="${(x + 14).toFixed(1)}" y="${top + 26}" font-size="10.5" font-weight="700" fill="var(--wm-muted)">${n}</text>`
      + `<text x="${(x + 30).toFixed(1)}" y="${top + 26}" font-size="11.5" font-weight="600" fill="var(--wm-ink)">${esc(title)}</text>`];
  };

  let s = `<svg viewBox="0 0 ${width} ${height}" role="img" aria-label="How tournament sampling embeds the watermark and how a detector reads it back">`;

  const [x1, p1] = panel(0, "1", "The model proposes");
  s += p1 + line(x1 + 14, top + 50, "Its next-token distribution.");
  const bars = [0.95, 0.72, 0.58, 0.44, 0.37, 0.29, 0.22, 0.14];
  const base = top + 132;
  bars.forEach((h, i) => {
    const bx = x1 + 22 + i * 22;
    s += `<rect x="${bx.toFixed(1)}" y="${(base - h * 58).toFixed(1)}" width="15" height="${(h * 58).toFixed(1)}" rx="1" fill="var(--wm-ink2)" opacity="${(0.32 + 0.5 * h).toFixed(2)}"/>`;
  });
  s += line(x1 + 14, top + 158, "Draw 2ᴹ candidates from it —")
    + line(x1 + 14, top + 172, "every one already plausible.");

  const [x2, p2] = panel(1, "2", "The key referees");
  s += p2 + line(x2 + 14, top + 50, "key + the last H tokens → one fair")
    + line(x2 + 14, top + 64, "g-value per candidate: one bit.")
    + line(x2 + 14, top + 78, "A 1 beats a 0. Ties settled at random.");
  const bx0 = x2 + 22, by0 = top + 92, nh = 9, ngap = 3;
  const cols = [8, 4, 2, 1], span = cols[0] * (nh + ngap), colw = (pw - 62) / 3;
  cols.forEach((cnt, c) => {
    for (let i = 0; i < cnt; i++) {
      const cy = by0 + (i + 0.5) * span / cnt - nh / 2;
      const cx = bx0 + c * colw;
      const col = (i + c) % 2 === 0 ? "var(--wm-div_hi)" : "var(--wm-div_lo)";
      s += `<rect x="${cx.toFixed(1)}" y="${cy.toFixed(1)}" width="26" height="${nh}" rx="1" fill="${col}" opacity="${c === 3 ? 0.95 : (0.36 + 0.14 * c).toFixed(2)}"/>`;
      if (c < 3) {
        const nx = bx0 + (c + 1) * colw;
        const ny = by0 + (Math.floor(i / 2) + 0.5) * span / cols[c + 1];
        s += `<path d="M${(cx + 26).toFixed(1)} ${(cy + nh / 2).toFixed(1)} H${(cx + 26 + (colw - 26) / 2).toFixed(1)} V${ny.toFixed(1)} H${nx.toFixed(1)}" fill="none" stroke="var(--wm-axis)" stroke-width="1" opacity="0.6"/>`;
      }
    }
  });

  const [x3, p3] = panel(2, "3", "The winner carries it");
  s += p3 + `<rect x="${(x3 + 22).toFixed(1)}" y="${top + 54}" width="118" height="36" rx="2" fill="color-mix(in srgb, var(--wm-div_hi) 16%, var(--wm-surface))" stroke="var(--wm-div_hi)" stroke-width="2"/>`
    + `<text x="${(x3 + 81).toFixed(1)}" y="${top + 77}" text-anchor="middle" font-size="13.5" font-family="ui-monospace,SFMono-Regular,Menlo,monospace" fill="var(--wm-ink)">·the</text>`
    + `<text x="${(x3 + 152).toFixed(1)}" y="${top + 77}" font-size="11" fill="var(--wm-muted)">g = 1</text>`;
  ["Emitted. The model’s beliefs were", "never altered, so the prose stays",
   "fluent — but its g-values now lean", "toward 1 wherever there was a choice."]
    .forEach((t, i) => { s += line(x3 + 14, top + 120 + i * 14, t); });

  for (let i = 0; i < 2; i++) {
    const ax = pad + (i + 1) * pw + i * gap + gap / 2;
    s += `<path d="M${(ax - 5).toFixed(1)} ${top + ph / 2} l7 0 m-7 -4 l5 4 l-5 4" fill="none" stroke="var(--wm-muted)" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"/>`;
  }

  const sy = top + ph + 34;
  s += `<line x1="${pad}" y1="${sy - 22}" x2="${width - pad}" y2="${sy - 22}" stroke="var(--wm-ink)" stroke-width="1"/>`
    + line(pad + 2, sy, "Detection needs only the text and the key", 12, "var(--wm-ink)")
    + line(pad + 2, sy + 17, "Recompute every g-value from the tokens themselves, and average them.", 10.5);
  const ly = sy + 50, lx0 = pad + 8, lx1 = width - pad - 8;
  s += `<line x1="${lx0}" y1="${ly}" x2="${lx1}" y2="${ly}" stroke="var(--wm-axis)" stroke-width="2" stroke-linecap="round"/>`;
  for (const [frac, label, color, sub] of [
    [0.26, "0.500", "var(--wm-plain)", "any text written without the key"],
    [0.76, "above 0.5", "var(--wm-mark)", "text this key generated"]]) {
    const mx = lx0 + frac * (lx1 - lx0);
    s += `<circle cx="${mx.toFixed(1)}" cy="${ly}" r="5.5" fill="${color}" stroke="var(--wm-surface)" stroke-width="2"/>`
      + `<text x="${mx.toFixed(1)}" y="${ly - 13}" text-anchor="middle" font-size="12" font-weight="700" fill="${color}">${esc(label)}</text>`
      + `<text x="${mx.toFixed(1)}" y="${ly + 21}" text-anchor="middle" font-size="10.5" fill="var(--wm-muted)">${esc(sub)}</text>`;
  }
  return s + "</svg>";
}

/* ------------------------------------------------------- paper emblem */

/**
 * The mark in the paper itself: a seal with the tournament bracket etched into it,
 * laid into the stock at almost nothing. Hold the page to the light and it
 * comes up -- which is the whole conceit of a watermark.
 */
export function watermarkEmblem(size = 520) {
  const c = size / 2, r = size * 0.42;
  let s = `<svg viewBox="0 0 ${size} ${size}" role="presentation" aria-hidden="true">`;
  s += `<circle cx="${c}" cy="${c}" r="${r}" fill="none" stroke="currentColor" stroke-width="2.5"/>`;
  s += `<circle cx="${c}" cy="${c}" r="${r * 0.93}" fill="none" stroke="currentColor" stroke-width="1"/>`;
  // milled rim, as on a struck seal
  for (let i = 0; i < 72; i++) {
    const a = (i / 72) * Math.PI * 2;
    const r1 = r * 0.955, r2 = r * (i % 6 === 0 ? 0.90 : 0.925);
    s += `<line x1="${(c + Math.cos(a) * r1).toFixed(1)}" y1="${(c + Math.sin(a) * r1).toFixed(1)}"`
      + ` x2="${(c + Math.cos(a) * r2).toFixed(1)}" y2="${(c + Math.sin(a) * r2).toFixed(1)}"`
      + ` stroke="currentColor" stroke-width="1"/>`;
  }
  // the bracket, etched across the face
  const cols = [8, 4, 2, 1], colW = r * 0.36, x0 = c - r * 0.56, nodeW = r * 0.17;
  const span = r * 1.06;
  cols.forEach((cnt, ci) => {
    for (let i = 0; i < cnt; i++) {
      const y = c - span / 2 + (i + 0.5) * span / cnt;
      const x = x0 + ci * colW;
      s += `<rect x="${x.toFixed(1)}" y="${(y - 3.2).toFixed(1)}" width="${nodeW.toFixed(1)}" height="6.4"`
        + ` fill="none" stroke="currentColor" stroke-width="1.4"/>`;
      if (ci < 3) {
        const ny = c - span / 2 + (Math.floor(i / 2) + 0.5) * span / cols[ci + 1];
        s += `<path d="M${(x + nodeW).toFixed(1)} ${y.toFixed(1)} H${(x + colW * 0.68).toFixed(1)}`
          + ` V${ny.toFixed(1)} H${(x0 + (ci + 1) * colW).toFixed(1)}" fill="none"`
          + ` stroke="currentColor" stroke-width="1"/>`;
      }
    }
  });
  s += `<text x="${c}" y="${c + r * 0.72}" text-anchor="middle" font-size="${(r * 0.13).toFixed(0)}"`
    + ` letter-spacing="6" fill="currentColor" font-family="var(--wm-sans)">G = 1 BEATS G = 0</text>`;
  return s + "</svg>";
}

/* --------------------------------------------------------- press plate */

/**
 * The bracket for one token, built once and then driven by class changes so
 * CSS can transition between phases instead of re-rendering.
 *
 * Nodes carry data-col/data-slot; the controller adds is-live / is-out /
 * is-winner as each layer is refereed.
 */
export function pressPlate(step, depth, width = 940) {
  const n = step.cands.length;
  const rowH = 42, top = 58;
  const height = top + n * rowH + 18;
  const colW = (width - 40) / (depth + 1);
  const nodeW = Math.min(colW - 30, 168);

  const cols = [Array.from({ length: n }, (_, i) => i)];
  for (let layer = 0; layer < depth; layer++) {
    cols.push(step.m.filter((m) => m[0] === layer).map((m) => m[3]));
  }
  const pos = (col, i) => [20 + col * colW, top + (i + 0.5) * (n * rowH) / cols[col].length];

  const heads = ["the draws", ...Array.from({ length: depth }, (_, i) => `g-value ${i + 1}`)];
  let s = `<svg viewBox="0 0 ${width} ${height}" class="pp" role="img" `
    + `aria-label="The knockout bracket that chose this word">`;

  heads.forEach((h, c) => {
    const [x] = pos(c, 0);
    s += `<text x="${x.toFixed(1)}" y="26" class="pp-head">${esc(h)}</text>`;
  });
  s += `<text x="${(20 + depth * colW).toFixed(1)}" y="42" class="pp-sub">winner is printed</text>`;

  // connectors
  for (const [layer, left, right, winner] of step.m) {
    const child = cols[layer + 1].indexOf(winner);
    for (const slot of [left, right]) {
      const [x0, y0] = pos(layer, cols[layer].indexOf(slot));
      const [x1, y1] = pos(layer + 1, child < 0 ? 0 : child);
      const mid = x0 + nodeW + (x1 - x0 - nodeW) / 2;
      s += `<path class="pp-edge" data-col="${layer}" data-slot="${slot}"`
        + ` d="M${(x0 + nodeW).toFixed(1)} ${y0.toFixed(1)} H${mid.toFixed(1)}`
        + ` V${y1.toFixed(1)} H${x1.toFixed(1)}"/>`;
    }
  }

  // nodes
  for (let c = 0; c <= depth; c++) {
    cols[c].forEach((slot, i) => {
      const [x, y] = pos(c, i);
      const bit = c < depth ? step.g[slot][c] : null;
      const word = tokenLabel(step.cands[slot], 12);
      s += `<g class="pp-node" data-col="${c}" data-slot="${slot}">`
        + `<rect x="${x.toFixed(1)}" y="${(y - 15.5).toFixed(1)}" width="${nodeW.toFixed(1)}" height="31" rx="1"/>`
        + `<text class="pp-word" x="${(x + 8).toFixed(1)}" y="${(y + 4).toFixed(1)}">${esc(word)}</text>`;
      if (bit !== null) {
        s += `<g class="pp-coin" data-bit="${bit}">`
          + `<circle cx="${(x + nodeW - 13).toFixed(1)}" cy="${y.toFixed(1)}" r="10"/>`
          + `<text x="${(x + nodeW - 13).toFixed(1)}" y="${(y + 3.5).toFixed(1)}">${bit}</text></g>`;
      }
      s += `</g>`;
    });
  }
  return s + "</svg>";
}

/**
 * The running-evidence trace. Mounted once and updated in place: each new value
 * is drawn in over a few frames rather than appearing, so the line is seen to
 * grow. Red is the watermarked run, blue the one written without the secret
 * number -- the same meaning those colours carry everywhere else on the page.
 */
export class SparkChart {
  constructor(el, series, { width = 430, height = 152, grow = 420 } = {}) {
    this.el = el;
    this.series = series.map((s) => ({ ...s, values: [] }));
    this.w = width; this.h = height; this.grow = grow;
    this.t = 1; this.raf = null;
    this.el.innerHTML = this.frame();
    this.svg = this.el.firstElementChild;
  }

  /* A z-score means nothing to someone meeting this page for the first time.
     The same number stated as odds needs no explanation at all, so the scale is
     labelled by what the reading is worth: chance, one in a thousand, one in a
     million. These are the z values at which those odds occur. */
  static ODDS = [
    [0,     "1 in 2"],
    [2.326, "1 in 100"],
    [3.090, "1 in 1,000"],
    [4.753, "1 in a million"],
    [5.998, "1 in a billion"],
  ];

  frame() {
    const lines = this.series.map((s, i) =>
      `<path class="pp-spark-line${s.dash ? " is-dashed" : ""}" data-s="${i}" style="stroke:${s.color}"/>`
      + `<circle data-s="${i}" r="3.2" style="fill:${s.color}" opacity="0"/>`
    ).join("");
    return `<svg viewBox="0 0 ${this.w} ${this.h}" class="pp-spark" role="img"`
      + ` aria-label="evidence in standard deviations against the number of words set">`
      + `<rect class="pp-spark-frame"/>`
      + `<g class="pp-spark-rules"></g>`
      + `<text class="pp-spark-tick" data-t="x0">0</text>`
      + `<text class="pp-spark-tick" data-t="xmax"></text>`
      + `<text class="pp-spark-title" data-a="x">words printed</text>`
      + `${lines}</svg>`;
  }

  /** Append one value per series and animate the line out to it. */
  push(values) {
    values.forEach((v, i) => this.series[i].values.push(v));
    this.t = 0;
    if (this.raf) cancelAnimationFrame(this.raf);
    const t0 = performance.now();
    const tick = (now) => {
      this.t = Math.min(1, (now - t0) / this.grow);
      this.draw();
      if (this.t < 1) this.raf = requestAnimationFrame(tick);
      else this.raf = null;
    };
    this.raf = requestAnimationFrame(tick);
  }

  draw() {
    const all = this.series.flatMap((s) => s.values.filter(Number.isFinite));
    if (all.length < 2) return;
    const len = Math.max(...this.series.map((s) => s.values.length), 2);
    const hi = Math.max(3.4, ...all), lo = Math.min(-2.4, ...all);
    const padL = 98, padR = 44, padT = 12, padB = 30;
    const px = (i) => padL + (i / Math.max(len - 1, 1)) * (this.w - padL - padR);
    const py = (v) => this.h - padB - ((v - lo) / (hi - lo)) * (this.h - padT - padB);
    const zeroY = py(0);
    const set = (sel, attrs, text) => {
      const e = this.svg.querySelector(sel);
      if (!e) return;
      for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, v);
      if (text !== undefined) e.textContent = text;
    };

    // a ruled frame, the way a printed chart is boxed
    set(".pp-spark-frame", { x: padL, y: padT, width: this.w - padL - padR,
                             height: this.h - padT - padB });

    // one rule per odds level that falls inside the current range
    const rules = this.svg.querySelector(".pp-spark-rules");
    // Each rule is labelled twice: in odds on the left, which anyone can read,
    // and as the z-score on the right, which is the number the statistics use.
    // Skip any rule that would land on top of the one before it, so the scale
    // stays readable however far the evidence has climbed.
    let lastY = Infinity;
    rules.innerHTML = SparkChart.ODDS
      .filter(([z]) => z >= lo && z <= hi)
      .filter(([z]) => {
        const y = py(z);
        if (Math.abs(y - lastY) < 13) return false;
        lastY = y;
        return true;
      })
      .map(([z, label]) => {
        const y = py(z);
        const zero = z === 0;
        return `<line class="pp-spark-rule${zero ? " is-zero" : ""}" x1="${padL}" y1="${y.toFixed(1)}"`
          + ` x2="${(this.w - padR).toFixed(1)}" y2="${y.toFixed(1)}"/>`
          + `<text class="pp-spark-tick" x="${padL - 7}" y="${(y + 3.2).toFixed(1)}">${esc(label)}</text>`
          + `<text class="pp-spark-tick is-right" x="${(this.w - padR + 7).toFixed(1)}"`
          + ` y="${(y + 3.2).toFixed(1)}">${z.toFixed(2)}</text>`;
      }).join("");

    set('[data-t="x0"]', { x: padL, y: this.h - padB + 12 }, "0");
    set('[data-t="xmax"]', { x: this.w - padR, y: this.h - padB + 12 }, String(len));
    set('.pp-spark-title[data-a="x"]', { x: (padL + this.w - padR) / 2, y: this.h - 5 });

    const tips = [];
    this.series.forEach((s, i) => {
      // the newest point eases out from the one before it
      const vals = s.values.slice();
      const n = vals.length;
      let tipX = null, tipY = null;
      const xs = [], ys = [];
      for (let k = 0; k < n; k++) {
        let x = px(k), v = vals[k];
        if (k === n - 1 && n > 1 && this.t < 1) {
          const prev = lastFinite(vals, n - 2);
          if (Number.isFinite(v) && prev != null) {
            x = px(n - 2) + (px(n - 1) - px(n - 2)) * this.t;
            v = prev + (v - prev) * this.t;
          }
        }
        xs.push(x);
        ys.push(Number.isFinite(v) ? py(v) : NaN);
        if (Number.isFinite(v)) { tipX = x; tipY = py(v); }
      }
      this.svg.querySelector(`path[data-s="${i}"]`).setAttribute("d", path(xs, ys));
      const dot = this.svg.querySelector(`circle[data-s="${i}"]`);
      if (tipX != null) {
        dot.setAttribute("cx", tipX.toFixed(1)); dot.setAttribute("cy", tipY.toFixed(1));
        dot.setAttribute("opacity", 1);
      }
    });
  }
}

function lastFinite(vals, from) {
  for (let k = from; k >= 0; k--) if (Number.isFinite(vals[k])) return vals[k];
  return null;
}

/* ------------------------------------------------------------- primer */

const PRIMER_WORDS = ["months", "years", "weeks", "days"];
const PRIMER_BITS  = [1, 0, 0, 1];

/**
 * The mechanism, stripped to six words and one round, drawn once. Everything
 * is present from the start; the controller only sets data-beat on the wrapper
 * and CSS transitions the page from one beat to the next.
 */
export function primerPlate(width = 660) {
  const rowH = 32, top = 26, n = PRIMER_WORDS.length;
  const height = top + n * rowH + 16;
  const chipW = 150, chipX = 14, coinX = chipX + chipW + 20;
  const winX = width - 186, winY = top + (n * rowH) / 2;

  let s = `<svg viewBox="0 0 ${width} ${height}" class="pm" role="img" `
    + `aria-label="Candidate tokens, one g-value each, one survivor">`;

  s += `<text class="pm-cap" x="${chipX}" y="16">the candidates</text>`;
  s += `<text class="pm-cap" x="${coinX - 4}" y="16">its g-value</text>`;
  s += `<text class="pm-cap pm-cap--win" x="${winX}" y="16">printed</text>`;

  PRIMER_WORDS.forEach((w, i) => {
    const y = top + (i + 0.5) * rowH;
    const win = PRIMER_BITS[i] === 1 && i === 0;
    s += `<g class="pm-row${win ? " is-win" : ""}" style="--d:${i * 70}ms">`
      + `<rect class="pm-chip" x="${chipX}" y="${y - 12}" width="${chipW}" height="24" rx="1"/>`
      + `<text class="pm-word" x="${chipX + 10}" y="${y + 4.5}">${esc(w)}</text>`
      + `<g class="pm-coin" data-bit="${PRIMER_BITS[i]}">`
      + `<circle cx="${coinX + 11}" cy="${y}" r="11"/>`
      + `<text x="${coinX + 11}" y="${y + 4}">${PRIMER_BITS[i]}</text></g>`
      + `<path class="pm-link" d="M${coinX + 26} ${y} H${winX - 34} V${winY}"/>`
      + `</g>`;
  });

  s += `<g class="pm-winner">`
    + `<rect x="${winX}" y="${winY - 16}" width="150" height="32" rx="1"/>`
    + `<text x="${winX + 12}" y="${winY + 5.5}">months</text></g>`;
  return s + "</svg>";
}

/**
 * The detector's whole arithmetic, as a line of type that fills in.
 * Each term carries a class so it can be lit while it is being explained.
 */
export function equation() {
  return `
<div class="wm-eq" aria-label="the mean score equals the sum of the g-values divided by how many were counted">
  <div class="wm-eq-line">
    <span class="eq-t eq-mean"><i>ḡ</i></span>
    <span class="eq-op">=</span>
    <span class="eq-frac">
      <span class="eq-num eq-t eq-sum">g<sub>1</sub> + g<sub>2</sub> + &hellip; + g<sub>N</sub></span>
      <span class="eq-bar"></span>
      <span class="eq-den eq-t eq-n">N</span>
    </span>
  </div>
  <dl class="wm-eq-keys">
    <div class="eq-key" data-for="sum"><dt>g</dt><dd>one <b>g-value</b>: a single bit, 1 or 0</dd></div>
    <div class="eq-key" data-for="n"><dt>N</dt><dd>how many g-values were counted</dd></div>
    <div class="eq-key" data-for="mean"><dt><i>ḡ</i></dt><dd>the <b>mean score</b>: their average, and the whole watermark</dd></div>
  </dl>
  <div class="wm-eq-verdict">
    <div class="eq-side"><b>0.500</b><span>without the key</span></div>
    <div class="eq-arrow" aria-hidden="true">&rarr;</div>
    <div class="eq-side eq-side--marked"><b id="eqMarked">0.714</b><span>the page below &middot; watermarked</span></div>
  </div>
</div>`;
}
