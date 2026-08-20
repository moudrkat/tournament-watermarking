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
    + ` letter-spacing="6" fill="currentColor" font-family="var(--wm-sans)">EIGHT WORDS ENTER &#183; ONE IS PRINTED</text>`;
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

  const heads = ["the candidates", ...Array.from({ length: depth }, (_, i) => `g-value ${i + 1}`)];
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
      + ` aria-label="how far the running score has drifted from fair, against the number of words set">`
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
