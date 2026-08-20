/* The static Space. A real causal LM runs in this browser via transformers.js;
 * tournament sampling is applied through a logits processor, which lets the
 * library manage the KV cache while we keep full control of token choice.
 */
import {
  AutoTokenizer, AutoModelForCausalLM, LogitsProcessor, LogitsProcessorList,
} from "https://cdn.jsdelivr.net/npm/@huggingface/transformers@3.7.6";

import { tournamentStep, plainStep, detect, rng, contextHash, gValues, binomSf } from "./synthid.js";
import * as viz from "./viz.js";
import { Press, loadRecording } from "./press.js";

const $ = (id) => document.getElementById(id);


const state = { traces: [], pieces: [], tokens: [], promptTokens: [], cfg: null, tokenizer: null };
const cache = new Map();

/* ------------------------------------------------------------- chrome */

function setStatus(msg, frac) {
  $("status").firstChild.textContent = msg;
  $("status").querySelector("i").style.width =
    frac == null ? "0" : `${Math.round(frac * 100)}%`;
}



/* -------------------------------------------------------------- model */

async function getModel(name, { tokenizerOnly = false } = {}) {
  if (cache.has(name)) return cache.get(name);
  if (tokenizerOnly) {
    if (cache.has(name + ":tok")) return cache.get(name + ":tok");
    const tokenizer = await AutoTokenizer.from_pretrained(name);
    const bundle = { tokenizer, model: null };
    cache.set(name + ":tok", bundle);
    return bundle;
  }
  setStatus(`Fetching ${name.split("/")[1]} — 85 MB, once, then cached.`, 0.01);
  const progress = (p) => {
    if (p.status === "progress" && p.total) {
      setStatus(`Downloading ${p.file} — ${(p.loaded / 1e6).toFixed(1)} of ${(p.total / 1e6).toFixed(1)} MB`,
        p.loaded / p.total);
    }
  };
  const tokenizer = await AutoTokenizer.from_pretrained(name, { progress_callback: progress });
  // The default merged export is a 237 MB download; the legacy
  // decoder-with-past export of the same weights is 85 MB and generates
  // identically. Worth 150 MB of someone's connection.
  const model = await AutoModelForCausalLM.from_pretrained(name, {
    model_file_name: "decoder_model_merged",
    dtype: "q8", device: "wasm", progress_callback: progress,
  });
  const bundle = { tokenizer, model };
  cache.set(name, bundle);
  cache.set(name + ":tok", bundle);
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

    // The g-values of the emitted token -- exactly what a detector will later
    // recompute, so the ink that appears now is the evidence, not a preview.
    if (this.sink.onToken) {
      const g = gValues(contextHash(this.cfg.key, context), token, this.cfg.depth);
      let ones = 0;
      for (const bit of g) ones += bit;
      this.sink.onToken(token, ones / this.cfg.depth, context, g);
    }

    for (let i = 0; i < vocab; i++) data[i] = -Infinity;
    data[token] = 0;
    return logits;
  }
}

async function runOnce(bundle, promptIds, cfg, watermark, rand, onToken) {
  const sink = { traces: [], entropy: [], onToken };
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

const MODEL = "Xenova/distilgpt2";

/* Fixed, all of it. Every one of these was a slider once; none of them taught
   anything the page does not say better in words, and depth in particular could
   only ever disagree with the bracket drawn on the plate. */
function readCfg(tokenizer) {
  return {
    maxNewTokens: 140,
    temperature: 1.0,
    topK: 40,
    topP: 0.95,
    // Fixed, not offered. Depth 3 is what the bracket on the front page draws,
    // so a reader who changed it would be shown a winner that is not the word
    // that got printed; the rest were controls with nothing to teach.
    depth: 3,
    contextWidth: 4,
    key: 20260819,
    seed: 0,
    repetitionPenalty: 1.15,
    eos: tokenizer.model?.eos_token_id ?? tokenizer.eos_token_id ?? 50256,
  };
}

/**
 * Run the model on the reader's own line and hand the result to the press
 * upstairs. There is no second display: the same plate that replayed the
 * recording now replays this, bracket by bracket, and the same light goes over
 * the result. Everything the deleted tab section showed, it showed twice.
 */
async function generate() {
  const btn = $("writeMine");
  btn.disabled = true;
  try {
    setStatus("Fetching an 85 MB model \u2014 once, then it is cached.", 0.15);
    const bundle = await getModel(MODEL);
    const cfg = readCfg(bundle.tokenizer);
    const prompt = $("yourText").value.trim() || state.recording.prompt;
    const promptIds = await bundle.tokenizer(prompt);

    setStatus("Setting the watermarked edition\u2026", 0.4);
    const wm = await runOnce(bundle, promptIds, cfg, true, rng(cfg.seed), null);
    setStatus("Now the same model, unmarked\u2026", 0.7);
    const pl = await runOnce(bundle, promptIds, cfg, false, rng(cfg.seed), null);

    setStatus("Reading both back with the key\u2026", 0.92);
    const rWm = detect(wm.tokens, cfg.key, cfg.depth,
      cfg.contextWidth, wm.promptTokens);
    const rPl = detect(pl.tokens, cfg.key, cfg.depth, cfg.contextWidth, pl.promptTokens);
    const dec = (ids) => ids.map((t) => bundle.tokenizer.decode([t]));

    // The same shape tools/pregenerate.py bakes, so the press cannot tell a live
    // run from the recording it ships with.
    const side = (run, r) => ({
      pieces: dec(run.tokens), perToken: Array.from(r.perToken),
      cumZ: Array.from(r.cumulativeZ), score: r.score, z: r.z, p: r.pValue,
      nTokens: run.tokens.length, nScored: r.nScored, successes: r.successes,
      verdict: r.verdict,
    });
    const rec = {
      model: MODEL, prompt, cfg,
      steps: wm.traces.map((t, i) => ({
        cands: Array.from(t.candidates, (c) => bundle.tokenizer.decode([c])),
        p: Array.from(t.probs),
        g: t.g,
        m: t.matches.map((m) => [m.layer, m.left, m.right, m.winner, m.tie ? 1 : 0]),
        w: t.winnerSlot,
        piece: bundle.tokenizer.decode([t.token]),
      })),
      entropy: wm.entropy,
      wm: side(wm, rWm), pl: side(pl, rPl),
    };

    setStatus(`Set in type \u2014 ${wm.tokens.length} words, mean score `
      + `${rWm.score.toFixed(3)} against 0.5 without the key. `
      + `Chance of that: ${oddsInWords(rWm.pValue)}.`, 1);
    press?.stop();
    putItDown();
    // The caption described the shipped recording, which this is not. Set it
    // before the replay, not after: it is true for the whole of it.
    $("liveNote").innerHTML = `Your own line, set by ${viz.esc(MODEL.split("/")[1])} `
      + `in this browser &mdash; every candidate and every g-value below came from `
      + `that run, not from the recording the page ships with.`;
    await startPress(rec);
    $("pressTitle").scrollIntoView({ behavior: "smooth", block: "start" });
  } catch (err) {
    console.error(err);
    setStatus(`Something went wrong: ${err.message}`, 0);
  } finally {
    btn.disabled = false;
  }
}

/**
 * Pass a light behind the two columns.
 *
 * Token positions are measured once, then the lamp travels across and each
 * token is lit while it lies inside the oval. What comes up is not an emblem
 * standing for the watermark: it is the tokens whose g-values are all 1, in
 * their own places in the text. Lighting everything above a half was useless --
 * unmarked text clears a half about as often as marked text does, so both
 * columns lit identically. A full mark is the discriminating event.
 */
/** Upper tail of the normal, so the running head can speak in odds. */
function erfcApprox(x) {
  const z = Math.abs(x), t = 1 / (1 + z / 2);
  const r = t * Math.exp(-z * z - 1.26551223 + t * (1.00002368 + t * (0.37409196 +
    t * (0.09678418 + t * (-0.18628806 + t * (0.27886807 + t * (-1.13520398 +
    t * (1.48851587 + t * (-0.82215223 + t * 0.17087277)))))))));
  return x >= 0 ? r : 2 - r;
}

let holding = false;

/** Token centres, measured once: they do not move while the light does. */
function lampSpots(wrap) {
  const box = wrap.getBoundingClientRect();
  return {
    box,
    rx: box.width * 0.23,
    ry: box.height * 0.55,
    spots: [...wrap.querySelectorAll(".wm-tok")].map((t) => {
      const r = t.getBoundingClientRect();
      return {
        el: t, full: t.classList.contains("wm-g8"),
        bare: t.classList.contains("wm-g0"),
        // Which text this word belongs to. The light is wider than a column,
        // so it routinely straddles the gutter; pooling the two into one count
        // would average a watermarked text with an unwatermarked one and report
        // a number that describes neither.
        side: t.closest("#printedPl") ? "pl" : "wm",
        x: r.left + r.width / 2 - box.left, y: r.top + r.height / 2 - box.top,
      };
    }),
  };
}

function shine(lamp, geo, cx, cy) {
  lamp.style.setProperty("--lx", `${(cx / geo.box.width) * 100}%`);
  lamp.style.setProperty("--ly", `${(cy / geo.box.height) * 100}%`);
  const seen = { wm: { under: 0, marked: 0, bare: 0 },
                 pl: { under: 0, marked: 0, bare: 0 } };
  for (const s of geo.spots) {
    const dx = (s.x - cx) / geo.rx, dy = (s.y - cy) / geo.ry;
    const lit = dx * dx + dy * dy <= 1;
    s.el.classList.toggle("is-lit", lit);
    if (lit) {
      const c = seen[s.side];
      c.under += 1;
      if (s.full) c.marked += 1;
      if (s.bare) c.bare += 1;
    }
  }
  // A watermark is not visible in one word; it is visible in how many. Counting
  // what is under the light, against what chance would put there, is the only
  // way to read it at a glance without overstating what the glow shows.
  const tally = $("lampTally");
  if (tally) {
    // Exact, not a rule of thumb: three g-values all landing on 1 has
    // probability one in eight, so what is under the light is a binomial tail.
    // Same chip and same glyph the verdict badges and the chart use, so the
    // reader does not have to learn a second vocabulary at the one moment they
    // are being asked to read a number.
    // Every figure carries its own label. Nothing here refers to another number
    // by its position.
    const row = (side, label, glyph) => {
      const { under, marked, bare } = seen[side];
      if (under < 6) return "";
      const p = binomSf(marked, under, 1 / 8);
      return `<div class="wm-tally-row wm-tally-${side}">
        <span class="wm-tally-key">${glyph} ${label}</span>
        <span class="wm-tally-fig"><b>${marked}</b> all&#8209;1
          <i>&nbsp;vs&nbsp;</i> <b>${bare}</b> all&#8209;0
          <em>out of ${under} words lit &mdash; a fair coin makes these two
          equal</em></span>
        <span class="wm-tally-p"><b>${oddsShort(p)}</b>
          <em>chance of ${marked} all&#8209;1 in ${under} words</em></span>
        </div>`;
    };
    const html = row("wm", "Left column", "\u25c9")
               + row("pl", "Right column", "\u25cb");
    tally.innerHTML = html;
  }
}

/**
 * Pick the light up. It sweeps once to show what it does, then follows the
 * pointer so the light is held rather than watched -- move it over either
 * column and the tokens carrying the whole mark come up under it, in their own
 * places in the text. Not an emblem standing for the watermark: the watermark.
 */
async function sweepLight() {
  const wrap = $("pressTexts"), lamp = $("lamp"), btn = $("lampBtn");
  if (holding) return putItDown();
  if (!wrap.querySelector(".wm-tok")) {
    $("litNote").textContent = "Run the press first, then hold a light behind it.";
    return;
  }
  holding = true;
  wrap.classList.add("is-holding");
  lamp.classList.add("is-on");
  btn.querySelector(".wm-lamp-label").textContent = "Put it down";

  let geo = lampSpots(wrap);
  const onMove = (e) => {
    const r = geo.box;
    shine(lamp, geo, e.clientX - r.left, e.clientY - r.top);
  };
  const onResize = () => { geo = lampSpots(wrap); };
  wrap._lampMove = onMove;
  wrap._lampResize = onResize;
  wrap.addEventListener("pointermove", onMove);
  window.addEventListener("resize", onResize);

  // one pass, so it is obvious the light can be moved
  const travel = geo.box.width / 2 + geo.rx * 2;
  const t0 = performance.now(), dur = 2400;
  await new Promise((done) => {
    const step = (now) => {
      if (!holding) return done();
      const k = Math.min(1, (now - t0) / dur);
      shine(lamp, geo, -geo.rx * 2 + k * travel, geo.box.height / 2);
      if (k < 1) requestAnimationFrame(step);
      else done();
    };
    requestAnimationFrame(step);
  });
  if (holding) {
    describeLight();
    $("litNote").insertAdjacentHTML("beforeend",
      ' <b>Move it over either column.</b>');
  }
}

function putItDown() {
  const wrap = $("pressTexts"), lamp = $("lamp"), btn = $("lampBtn");
  holding = false;
  wrap.classList.remove("is-holding");
  lamp.classList.remove("is-on");
  if (wrap._lampMove) wrap.removeEventListener("pointermove", wrap._lampMove);
  if (wrap._lampResize) window.removeEventListener("resize", wrap._lampResize);
  wrap.querySelectorAll(".wm-tok.is-lit").forEach((t) => t.classList.remove("is-lit"));
  $("lampTally").textContent = "";
  const lab = btn.querySelector(".wm-lamp-label");
  if (lab) lab.textContent = "Hold a light";
}

/** What the light revealed, counted rather than asserted. */
function describeLight() {
  const note = $("litNote");
  const full = (id) => document.querySelectorAll(`#${id} .wm-tok.wm-g8`).length;
  const all = (id) => document.querySelectorAll(`#${id} .wm-tok`).length;
  const a = full("printed"), b = full("printedPl");
  const n = all("printed"), m = all("printedPl");
  if (!n) return;
  note.innerHTML = `<b>Over the whole page.</b> ${a} of ${n} words on the left have all
    three bits at 1, where luck gives ${(n / 8).toFixed(0)}; on the right, ${b} of ${m}
    against ${(m / 8).toFixed(0)}. That surplus is all a detector ever sees, and it is
    what the chart above has been adding up. Move the light around: the more words you
    light, the surer the reading, which is why a sentence proves nothing and a page
    proves a great deal.`;
}

/* ------------------------------------------------------------ bracket */


/* -------------------------------------------------------------- score */


/* --------------------------------------------------------- robustness */


/* --------------------------------------------------------------- boot */

/** The same probability, short enough for a running head: 1 in 35 bn. */
function oddsShort(prob) {
  if (!(prob > 0)) return "1 in \u221e";
  if (prob > 0.2) return "not surprising at all";
  const n = 1 / prob;
  const units = [[1e12, "tn"], [1e9, "bn"], [1e6, "M"], [1e3, "k"]];
  for (const [v, u] of units) {
    if (n >= v) {
      const q = n / v;
      const digits = q < 10 && q % 1 >= 0.05 ? 1 : 0;
      return `1 in ${q.toFixed(digits)}${u}`;
    }
  }
  return `1 in ${Math.round(n)}`;
}

/** A probability said in words. "1 in 1" is not a sentence anyone should read. */
function oddsInWords(prob) {
  if (!(prob > 0)) return "less than 1 in 10 million billion";
  if (prob > 0.2) return "about what chance does anyway";
  const n = Math.round(1 / prob);
  return `about 1 in ${n.toLocaleString("en")}`;
}

/* ------------------------------------------------------------ the primer */

// The press is the thing that moves. The explanation beside it holds still, so
// there is only ever one animation asking for attention.
// Only the paper's own terms: candidate tokens, watermarking key, g-value,
// tournament sampling, mean score. Each is defined where it first appears.
const STEPS = [
  ["The model proposes candidate tokens",
   "A model writes one token at a time \u2014 a word, or a piece of one. It rarely has just one right next token: asked how long the keeper had not spoken, it will accept any of these. They are the candidates."],
  ["The key fixes a g-value for each{*}",
   "A g-value is one bit, 0 or 1. The watermarking key and the preceding few tokens determine it. Without the key there is no telling which it will be \u2014 it falls like the coin it is drawn as, and comes up 1 half the time. With the key it is not a gamble at all: it can be recomputed exactly, from the finished text alone."],
  ["Tournament sampling picks the winner",
   "The candidates are paired off. In each match the token whose g-value is 1 beats the token whose g-value is 0. Ties are settled at random, and ties are common: the eight draws often contain the same token twice, and two different tokens agree half the time anyway. So the winner need not carry a 1 at all \u2014 in this recording it does in the last round about three times in four."],
  ["The detector takes the mean score",
   "The mean score is the average of every g-value in the text. Without the key it comes to 0.5. Watermarked text comes to more."],
];



function renderPrimer() {
  $("primerPlate").innerHTML = viz.primerPlate();
  $("equation").innerHTML = viz.equation();
  const AST = '<a class="wm-ast" href="#onthekey" title="What a key is">\u2736</a>';
  $("primerSteps").innerHTML = STEPS.map(([h, b], i) =>
    `<li><b>${i + 1}. ${viz.esc(h).replace("{*}", AST)}</b>`
    + `<span>${viz.esc(b)}</span></li>`).join("");
}

/* ------------------------------------------------------------- the press */

let press = null;

let spark = null;

async function startPress(rec) {
  state.recording = rec;
  // Clear the last run's conclusions before replaying the next one; otherwise a
  // finished edition's headline sits over a press that has just started again.
  $("pressTitle").textContent = "The press is running";
  $("printedLine").textContent = "setting\u2026";
  $("printedLinePl").textContent = "setting\u2026";
  const printed = $("printed"), printedPl = $("printedPl");
  // The words it was handed, before the words it chose. Set in grey so the
  // reader can see where the prompt stops and the machine starts.
  const given = `<span class="wm-given">${viz.esc(rec.prompt)}</span>`;
  printed.innerHTML = given; printedPl.innerHTML = given;

  $("sparkKey").innerHTML = viz.legend([
    ["watermarked", "var(--wm-mark)"],
    ["not watermarked", "var(--wm-plain)"],
  ]);
  spark = new viz.SparkChart($("spark"), [
    { color: "var(--wm-mark)", label: "watermarked" },
    { color: "var(--wm-plain)", label: "not watermarked", dash: true },
  ]);

  const ink = (el, piece, gFrac, depth) => {
    const span = document.createElement("span");
    const g = gFrac == null ? 0.5 : gFrac;
    span.className = `wm-tok wm-ink-in wm-g${viz.bucket(g)}`;
    span.textContent = piece;
    span.title = gFrac == null
      ? "not scored: this context had already been seen"
      : `g = ${Math.round(g * depth)}/${depth}`;
    el.appendChild(span);
  };

  const ROUND = {
    draws: () => "eight candidate tokens, drawn from the model's own distribution",
    flip: (l) => `reading g-value ${l + 1} for every survivor\u2026`,
    called: (l) => `g-value ${l + 1} read \u2014 1 beats 0, and \u27f3 marks a tie, settled at random`,
  };

  press = new Press(rec, {
    onBeat(kind, layer) {
      const el = $("plateCaption");
      if (el) el.textContent = ROUND[kind](layer);
    },
    onWord(i, step, gFrac, cumZ) {
      const d = rec.cfg.depth;
      // both runs are set at once, word for word, from the same prompt
      ink(printed, step.piece, gFrac, d);
      ink(printedPl, rec.pl.pieces[i] ?? "", rec.pl.perToken[i], d);

      spark.push([cumZ == null ? NaN : cumZ,
                  rec.pl.cumZ[i] == null ? NaN : rec.pl.cumZ[i]]);

      $("statWord").textContent = `${i + 1} / ${rec.steps.length}`;
      if (cumZ != null) {
        // z means nothing to a first-time reader; the same number as odds does
        $("statZ").textContent = oddsShort(0.5 * erfcApprox(cumZ / Math.SQRT2));
        const scored = (i + 1) * d;
        $("statG").textContent = (0.5 + cumZ / (2 * Math.sqrt(scored))).toFixed(3);
      }
      $("printedLine").innerHTML = `By ${rec.model} &middot; watermarked with the secret number`
        + `<a class="wm-ast" href="#onthekey" title="What a key is">&#10038;</a>`
        + ` ${rec.cfg.key} &middot; ${i + 1} words`;
      $("printedLinePl").textContent =
        `By ${rec.model} \u00b7 no secret number, no watermark \u00b7 ${i + 1} words`;
    },
  });

  await press.run($("plate"));
  if (!press.stopped) {
    $("pressTitle").textContent = "The edition is set";
    $("printedLine").innerHTML =
      `By ${rec.model} &middot; watermarked with the secret number`
      + `<a class="wm-ast" href="#onthekey" title="What a key is">&#10038;</a>`
      + ` ${rec.cfg.key} &middot; mean score ${rec.wm.score.toFixed(3)}`;
    $("printedLinePl").textContent =
      `By ${rec.model} \u00b7 no secret number, no watermark`
      + ` \u00b7 mean score ${rec.pl.score.toFixed(3)}`;
    $("sparkCaption").innerHTML = `Same model, same prompt, same number of words.
      Only the secret number differs. For the watermarked page, the words fell this
      way by chance <b>${oddsInWords(rec.wm.p)}</b>. For the other,
      <b>${oddsInWords(rec.pl.p)}</b> &mdash; which is to say, nothing unusual happened.`;
    $("plateCaption").innerHTML = `Every token above went through that tournament.
      Across ${rec.wm.nTokens} of them the mean score is
      <b>${rec.wm.score.toFixed(3)}</b>, where text written without the key comes to
      0.5. The chance of that happening on its own:
      <b>${oddsInWords(rec.wm.p)}</b>.`;
  }
}

/* --------------------------------------------------- the reader's line */

async function scoreMine() {
  const text = $("yourText").value.trim();
  const note = $("yoursNote");
  if (!text) { note.textContent = "Type or paste something first."; return; }
  const btn = $("scoreMine");
  btn.disabled = true;
  try {
    note.textContent = "Fetching the tokeniser \u2014 a couple of megabytes\u2026";
    const { tokenizer } = await getModel(MODEL, { tokenizerOnly: true });
    const rec = state.recording;
    const ids = Array.from((await tokenizer(text)).input_ids.data, Number);
    const r = detect(ids, rec.cfg.key, rec.cfg.depth, rec.cfg.contextWidth);

    // Coloured by what it turns out to be, on the same axis as everything else.
    const marked = r.pValue < 0.01;
    spark.series = spark.series.filter((s) => s.label !== "yours");
    spark.series.push({
      color: marked ? "var(--wm-mark)" : "var(--wm-plain)",
      label: "yours", dash: !marked,
      values: Array.from(r.cumulativeZ, (v) => (v == null ? NaN : v)),
    });
    spark.el.innerHTML = spark.frame();
    spark.svg = spark.el.firstElementChild;
    spark.t = 1;
    spark.draw();

    note.innerHTML = r.nScored < 24
      ? `Only ${r.nTokens} words could be scored \u2014 too few to say anything. Paste a paragraph.`
      : `Across your ${r.nTokens} tokens the mean score is
         <b>${r.score.toFixed(3)}</b>, against 0.5 for text written without this key.
         The chance of that on its own: <b>${oddsInWords(r.pValue)}</b> \u2014 ${
           marked ? "this key wrote that." : "nothing unusual, exactly as expected for text this key never touched."}`;
  } catch (e) {
    console.error(e);
    note.textContent = `Could not score that: ${e.message}`;
  } finally {
    btn.disabled = false;
  }
}


async function boot() {
  // Listeners first: the fetches below are slow enough that an eager click
  // would otherwise land on a button nothing is listening to.
  $("pressPause").addEventListener("click", () => {
    if (!press) return;
    const btn = $("pressPause");
    if (press.stopped) { press.stopped = false; btn.textContent = "Pause"; press.run($("plate")); }
    else { press.stop(); btn.textContent = "Resume"; }
  });
  $("pressFaster").addEventListener("click", () => {
    if (!press) return;
    const next = { 1: 2, 2: 4, 4: 1 }[press.pace] ?? 1;
    press.pace = next;
    $("pressFaster").textContent = next === 1 ? "Faster" : `${next}\u00d7`;
  });
  $("scoreMine").addEventListener("click", scoreMine);
  $("writeMine").addEventListener("click", generate);
  $("yourText").addEventListener("keydown", (e) => { if (e.key === "Enter") scoreMine(); });

  $("emblem").innerHTML = viz.watermarkEmblem();
  $("lampBtn").addEventListener("click", sweepLight);

  $("article").innerHTML = await (await fetch("static/article.html")).text();

  renderPrimer();
  $("loading").classList.add("is-done");
  startPress(await loadRecording()).catch((e) => {
    console.error(e);
    $("plateCaption").textContent = `The recording could not be loaded: ${e.message}`;
  });

}

boot();
