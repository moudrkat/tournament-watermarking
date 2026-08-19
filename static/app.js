/* The static Space. A real causal LM runs in this browser via transformers.js;
 * tournament sampling is applied through a logits processor, which lets the
 * library manage the KV cache while we keep full control of token choice.
 */
import {
  AutoTokenizer, AutoModelForCausalLM, LogitsProcessor, LogitsProcessorList,
} from "https://cdn.jsdelivr.net/npm/@huggingface/transformers@3.7.6";

import { tournamentStep, plainStep, detect, rng } from "./synthid.js";
import * as viz from "./viz.js";

const $ = (id) => document.getElementById(id);
const EXAMPLES = [
  "The lighthouse keeper had not spoken to another person in",
  "In the third year of the drought, the villagers decided to",
  "Scientists announced today that the deep-sea expedition had recovered",
  "def quicksort(arr):\n    if len(arr) <= 1:",
];

/** Trim an example to a whole word, so chips do not cut mid-syllable. */
function chipLabel(text, limit = 46) {
  const one = text.replace(/\s+/g, " ").trim();
  if (one.length <= limit) return one;
  const cut = one.slice(0, limit);
  return cut.slice(0, Math.max(cut.lastIndexOf(" "), 20)).trimEnd() + "…";
}

const state = { traces: [], pieces: [], tokens: [], promptTokens: [], cfg: null, tokenizer: null };
const cache = new Map();

/* ------------------------------------------------------------- chrome */

function setStatus(msg, frac) {
  $("status").firstChild.textContent = msg;
  $("status").querySelector("i").style.width = frac == null ? "0" : `${Math.round(frac * 100)}%`;
}

function wireRanges() {
  document.querySelectorAll('input[type="range"]').forEach((el) => {
    const out = document.querySelector(`.wm-range-val[data-for="${el.id}"]`);
    const show = () => {
      if (!out) return;
      out.textContent = el.id === "temp" ? (+el.value).toFixed(2)
        : el.id === "stepIdx" ? String(+el.value + 1) : el.value;
    };
    el.addEventListener("input", show); show();
  });
}

function wireTabs() {
  document.querySelectorAll(".wm-tabs button").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".wm-tabs button").forEach((b) =>
        b.setAttribute("aria-selected", String(b === btn)));
      document.querySelectorAll(".wm-panel").forEach((p) =>
        { p.hidden = p.dataset.panel !== btn.dataset.tab; });
    });
  });
}

/* -------------------------------------------------------------- model */

async function getModel(name) {
  if (cache.has(name)) return cache.get(name);
  setStatus(`Downloading ${name.split("/")[1]} — this happens once, then it is cached.`, 0.01);
  const progress = (p) => {
    if (p.status === "progress" && p.total) {
      setStatus(`Downloading ${p.file} — ${(p.loaded / 1e6).toFixed(1)} of ${(p.total / 1e6).toFixed(1)} MB`,
        p.loaded / p.total);
    }
  };
  const tokenizer = await AutoTokenizer.from_pretrained(name, { progress_callback: progress });
  const model = await AutoModelForCausalLM.from_pretrained(name, {
    dtype: "q8", device: "wasm", progress_callback: progress,
  });
  const bundle = { tokenizer, model };
  cache.set(name, bundle);
  return bundle;
}

/** Temperature + top-k + nucleus filter over raw logits -> {ids, probs}. */
function filterLogits(logits, temperature, topK, topP) {
  const n = logits.length;
  let max = -Infinity;
  for (let i = 0; i < n; i++) if (logits[i] > max) max = logits[i];
  const idx = Array.from({ length: n }, (_, i) => i);
  idx.sort((a, b) => logits[b] - logits[a]);
  const keep = Math.min(topK > 0 ? topK : n, n);

  const ids = [], probs = [];
  let total = 0;
  for (let i = 0; i < keep; i++) {
    const p = Math.exp((logits[idx[i]] - max) / Math.max(temperature, 1e-5));
    ids.push(idx[i]); probs.push(p); total += p;
  }
  let acc = 0, cut = probs.length;
  for (let i = 0; i < probs.length; i++) {
    probs[i] /= total; acc += probs[i];
    if (acc >= topP) { cut = i + 1; break; }
  }
  const outIds = ids.slice(0, cut), outP = probs.slice(0, cut);
  const s = outP.reduce((a, b) => a + b, 0);
  return { ids: outIds, probs: outP.map((p) => p / s) };
}

const entropyOf = (probs) => -probs.reduce((a, p) => a + (p > 0 ? p * Math.log2(p) : 0), 0);

/**
 * Chooses each token by tournament sampling (or plain sampling for the control),
 * then pins the logits to that choice so greedy decoding emits it.
 */
class TournamentProcessor extends LogitsProcessor {
  constructor(cfg, watermark, rand, sink) {
    super();
    Object.assign(this, { cfg, watermark, rand, sink });
  }
  _call(input_ids, logits) {
    const row = input_ids[0];
    const seq = Array.from(row, (v) => Number(v));
    const data = logits.data;
    const vocab = data.length;
    const raw = new Float64Array(vocab);
    for (let i = 0; i < vocab; i++) raw[i] = data[i];

    // never emit end-of-text: a truncated sample leaves nothing to detect
    if (this.cfg.eos != null) raw[this.cfg.eos] = -Infinity;
    if (this.cfg.repetitionPenalty !== 1) {
      for (const t of new Set(seq)) {
        raw[t] = raw[t] > 0 ? raw[t] / this.cfg.repetitionPenalty
                            : raw[t] * this.cfg.repetitionPenalty;
      }
    }

    const { ids, probs } = filterLogits(raw, this.cfg.temperature, this.cfg.topK, this.cfg.topP);
    this.sink.entropy.push(entropyOf(probs));
    const context = seq.slice(Math.max(0, seq.length - this.cfg.contextWidth));

    let token;
    if (this.watermark) {
      const trace = tournamentStep(ids, probs, context, this.cfg.key, this.cfg.depth, this.rand);
      token = trace.token;
      this.sink.traces.push(trace);
    } else {
      token = plainStep(ids, probs, this.rand);
    }

    for (let i = 0; i < vocab; i++) data[i] = -Infinity;
    data[token] = 0;
    return logits;
  }
}

async function runOnce(bundle, promptIds, cfg, watermark, rand) {
  const sink = { traces: [], entropy: [] };
  const processor = new LogitsProcessorList();
  processor.push(new TournamentProcessor(cfg, watermark, rand, sink));
  const out = await bundle.model.generate({
    ...promptIds,
    max_new_tokens: cfg.maxNewTokens,
    do_sample: false,
    logits_processor: processor,
  });
  const full = Array.from(out.tolist ? out.tolist()[0] : out[0], (v) => Number(v));
  const nPrompt = promptIds.input_ids.dims[1];
  const tokens = full.slice(nPrompt);
  return { tokens, promptTokens: full.slice(0, nPrompt), ...sink };
}

/* ----------------------------------------------------------- generate */

function readCfg(tokenizer) {
  return {
    maxNewTokens: +$("nTok").value,
    temperature: +$("temp").value,
    topK: +$("topk").value,
    topP: 0.95,
    depth: +$("depth").value,
    contextWidth: +$("ctx").value,
    key: +$("key").value,
    seed: +$("seed").value,
    repetitionPenalty: 1.15,
    eos: tokenizer.model?.eos_token_id ?? tokenizer.eos_token_id ?? 50256,
  };
}

async function generate() {
  const btn = $("go");
  btn.disabled = true;
  try {
    const bundle = await getModel($("model").value);
    const cfg = readCfg(bundle.tokenizer);
    state.tokenizer = bundle.tokenizer;

    setStatus("Generating with tournament sampling…", 0.35);
    const promptIds = await bundle.tokenizer($("prompt").value || " ");
    const wm = await runOnce(bundle, promptIds, cfg, true, rng(cfg.seed));

    setStatus("Generating the un-watermarked control…", 0.7);
    const pl = await runOnce(bundle, promptIds, cfg, false, rng(cfg.seed));

    setStatus("Scoring…", 0.92);
    const rWm = detect(wm.tokens, cfg.key, cfg.depth, cfg.contextWidth, wm.promptTokens);
    const rPl = detect(pl.tokens, cfg.key, cfg.depth, cfg.contextWidth, pl.promptTokens);

    const dec = (ids) => ids.map((t) => bundle.tokenizer.decode([t]));
    const wmPieces = dec(wm.tokens), plPieces = dec(pl.tokens);

    Object.assign(state, {
      traces: wm.traces, pieces: wmPieces, tokens: wm.tokens,
      promptTokens: wm.promptTokens, cfg,
    });

    $("cards").innerHTML = `<div class="wm-grid2">
      ${viz.verdictCard("Watermarked run", "Generated with tournament sampling under this key.", rWm)}
      ${viz.verdictCard("Control run", "Same model, same prompt, ordinary sampling.", rPl)}
    </div>`;

    $("evidence").innerHTML = `<div class="wm-card">
      <div class="wm-eyebrow">Evidence as the text grows</div>
      ${viz.legend([["watermarked", "var(--wm-s1)"], ["control", "var(--wm-s2)"]])}
      ${viz.evidenceChart([
        { label: "watermarked", values: rWm.cumulativeZ, color: "var(--wm-s1)" },
        { label: "control", values: rPl.cumulativeZ, color: "var(--wm-s2)" }])}
      <div class="wm-note">The detector is not looking for a phrase, it is accumulating
      small biases. Each token nudges the running z-score; the watermarked line walks
      out of the band a keyless text stays inside.</div></div>`;

    const model = $("model").value.split("/")[1];
    $("streams").innerHTML = `
      <div class="wm-section-rule" style="margin-bottom:14px">Printed as filed &mdash; the machine's own words</div>
      <div class="wm-grid2">
        <div class="wm-story">
          <h3>Under the Key</h3>
          <div class="wm-storyline">By ${viz.esc(model)} &middot; tournament sampling &middot; key ${cfg.key}
            &middot; mean g ${rWm.score.toFixed(3)}</div>
          ${viz.tokenStream(wmPieces, rWm.perToken, cfg.depth)}
        </div>
        <div class="wm-story">
          <h3>The Same Model, Unmarked</h3>
          <div class="wm-storyline">By ${viz.esc(model)} &middot; ordinary sampling
            &middot; no key &middot; mean g ${rPl.score.toFixed(3)}</div>
          ${viz.tokenStream(plPieces, rPl.perToken, cfg.depth)}
        </div>
      </div>${viz.streamLegend()}`;

    $("entropy").innerHTML = viz.entropyChart(wm.entropy)
      + `<div class="wm-note">Entropy is the watermark's raw material. Where the model
      is certain what comes next, every candidate in the bracket is the same token,
      every match is a tie, and the coin flips leave no signal.</div>`;

    const slider = $("stepIdx");
    slider.max = String(Math.max(state.traces.length - 1, 0));
    slider.value = "0";
    slider.dispatchEvent(new Event("input"));
    showBracket();
    setStatus(`Done — ${wm.tokens.length} tokens, z = ${rWm.z.toFixed(2)}, p = ${rWm.pValue.toExponential(1)}.`, 1);
  } catch (err) {
    console.error(err);
    setStatus(`Something went wrong: ${err.message}`, 0);
  } finally {
    btn.disabled = false;
  }
}

/* ------------------------------------------------------------ bracket */

function showBracket() {
  if (!state.traces.length) {
    $("bracket").innerHTML = `<div class="wm-note">Generate some text on the first tab,
      then come back to inspect any single step.</div>`;
    $("bracketTable").innerHTML = "";
    return;
  }
  const i = Math.min(Math.max(+$("stepIdx").value, 0), state.traces.length - 1);
  const trace = state.traces[i];
  const dec = (t) => state.tokenizer.decode([t]);
  const candidateText = Array.from(trace.candidates, dec);
  let won = 0;
  for (const b of trace.g[trace.winnerSlot]) won += b;

  $("bracket").innerHTML = `<div class="wm-card" style="margin-bottom:12px">
      <div class="wm-eyebrow">Step ${i + 1} of ${state.traces.length}</div>
      <div style="font-size:14px;color:var(--wm-ink2);margin-bottom:6px">
        context window <span class="wm-mono">${viz.esc(JSON.stringify(trace.context.map(dec).join("")))}</span>
        &nbsp;&rarr;&nbsp; emitted <span class="wm-mono" style="font-weight:700;color:var(--wm-ink)">${viz.esc(JSON.stringify(dec(trace.token)))}</span>
      </div>
      <div class="wm-note">The winner carries g = ${won}/${trace.depth}. Averaged over
      enough tokens, that fraction is the entire watermark.</div>
    </div>` + viz.bracket(trace, candidateText);
  $("bracketTable").innerHTML = viz.bracketTable(trace, candidateText);
}

/* -------------------------------------------------------------- score */

async function scoreText() {
  const text = $("scoreText").value;
  if (!text.trim()) {
    $("scoreCard").innerHTML = `<div class="wm-note">Paste some text to score it.</div>`;
    $("scoreStream").innerHTML = ""; $("scoreNull").innerHTML = "";
    return;
  }
  const btn = $("scoreGo"); btn.disabled = true;
  try {
    const bundle = await getModel($("model").value);
    const depth = +$("scoreDepth").value, ctx = +$("scoreCtx").value, key = +$("scoreKey").value;
    const enc = await bundle.tokenizer(text);
    const ids = Array.from(enc.input_ids.data, (v) => Number(v));
    const pieces = ids.map((t) => bundle.tokenizer.decode([t]));
    const r = detect(ids, key, depth, ctx);
    $("scoreCard").innerHTML = viz.verdictCard("Scored text",
      "Only the text and the key were used — no metadata, no hidden characters.", r);
    $("scoreStream").innerHTML = `<div class="wm-card"><div class="wm-eyebrow">Per-token evidence</div>
      ${viz.tokenStream(pieces, r.perToken, depth)}</div>${viz.streamLegend()}`;
    $("scoreNull").innerHTML = `<div class="wm-card">${viz.nullDistribution(r)}</div>`;
  } finally { btn.disabled = false; }
}

/* --------------------------------------------------------- robustness */

function robustness() {
  if (!state.tokens.length) {
    $("robustEdit").innerHTML = `<div class="wm-note">Generate some text on the first tab first.</div>`;
    return;
  }
  const { cfg } = state;
  const trials = +$("trials").value;
  const V = 50257;
  const levels = [0, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5];
  const mean = [], lo = [], hi = [];
  for (const frac of levels) {
    const zs = [];
    for (let t = 0; t < trials; t++) {
      const rand = rng(1234 + t);
      const edited = state.tokens.slice();
      const k = Math.round(frac * edited.length);
      const picked = new Set();
      while (picked.size < k) picked.add(Math.floor(rand() * edited.length));
      for (const i of picked) edited[i] = Math.floor(rand() * V);
      zs.push(detect(edited, cfg.key, cfg.depth, cfg.contextWidth, state.promptTokens).z);
    }
    mean.push(zs.reduce((a, b) => a + b, 0) / zs.length);
    lo.push(Math.min(...zs)); hi.push(Math.max(...zs));
  }
  $("robustEdit").innerHTML = `<div class="wm-card"><div class="wm-eyebrow">Editing the text away</div>`
    + viz.lineBandChart(levels.map((f) => f * 100), mean, lo, hi, "percent of tokens replaced", "z")
    + `<div class="wm-note">Each level replaces that share of tokens at random and re-scores.
       The signal decays smoothly rather than switching off — which is why light editing
       survives detection and a genuine rewrite does not.</div></div>`;

  const lengths = [...new Set([0.05, 0.1, 0.2, 0.35, 0.5, 0.7, 0.85, 1]
    .map((f) => Math.max(8, Math.round(state.tokens.length * f))))].sort((a, b) => a - b);
  const lz = lengths.map((n) =>
    detect(state.tokens.slice(0, n), cfg.key, cfg.depth, cfg.contextWidth, state.promptTokens).z);
  $("robustLen").innerHTML = `<div class="wm-card"><div class="wm-eyebrow">How much text detection needs</div>`
    + viz.lineBandChart(lengths, lz, lz, lz, "tokens scored", "z")
    + `<div class="wm-note">Evidence accumulates with the square root of length. A sentence
       is not enough; a few paragraphs usually are.</div></div>`;
}

/* --------------------------------------------------------------- boot */

async function boot() {
  // Listeners first: the fetches below are slow enough that an eager click
  // would otherwise land on a button nothing is listening to.
  wireTabs(); wireRanges(); showBracket();
  $("go").addEventListener("click", generate);
  $("scoreGo").addEventListener("click", scoreText);
  $("robustGo").addEventListener("click", robustness);
  $("stepIdx").addEventListener("input", showBracket);

  $("article").innerHTML = await (await fetch("static/article.html")).text();
  $("diagram").innerHTML = viz.mechanismDiagram();
  document.querySelector('[data-panel="about"]').innerHTML =
    await (await fetch("static/about.html")).text();

  $("examples").innerHTML = EXAMPLES.map((e, i) =>
    `<button class="wm-chip" data-ex="${i}">${viz.esc(chipLabel(e))}</button>`).join("");
  $("examples").addEventListener("click", (ev) => {
    const b = ev.target.closest("[data-ex]");
    if (b) $("prompt").value = EXAMPLES[+b.dataset.ex];
  });

}

boot();
