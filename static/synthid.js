/* SynthID-Text tournament watermarking -- the algorithm, with no UI and no model.
 *
 * This is a direct port of the Python package in synthid/; the two are checked
 * against each other in tests/cross_check.mjs, which requires bit-identical
 * g-values for the same key, context and token.
 */

const M64 = (1n << 64n) - 1n;
const C1 = 0xbf58476d1ce4e5b9n;
const C2 = 0x94d049bb133111ebn;
const GOLDEN = 0x9e3779b97f4a7c15n;

/** splitmix64 finaliser -- avalanches every input bit across all 64 outputs. */
function mix(x) {
  x &= M64;
  x = ((x ^ (x >> 30n)) * C1) & M64;
  x = ((x ^ (x >> 27n)) * C2) & M64;
  return (x ^ (x >> 31n)) & M64;
}

/** Fold the watermark key and sliding context window into one 64-bit seed. */
export function contextHash(key, context) {
  let h = mix(BigInt(key) & M64 ^ GOLDEN);
  for (const t of context) h = mix(h ^ ((BigInt(t) + GOLDEN) & M64));
  return h;
}

/** g-values for one token under one context: an array of `depth` 0/1 bits. */
export function gValues(ctxHash, token, depth) {
  const seed = mix(ctxHash ^ mix((BigInt(token) + GOLDEN) & M64));
  const out = new Uint8Array(depth);
  for (let m = 0; m < depth; m++) out[m] = Number((mix(seed ^ BigInt(m + 1)) >> 63n) & 1n);
  return out;
}

/* ------------------------------------------------------------------ rng */

/** mulberry32 -- small, seedable, good enough for candidate draws. */
export function rng(seed) {
  let a = seed >>> 0;
  return function () {
    a |= 0; a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/** Draw one index from a probability array (already normalised). */
function sampleIndex(probs, u) {
  let acc = 0;
  for (let i = 0; i < probs.length; i++) {
    acc += probs[i];
    if (u < acc) return i;
  }
  return probs.length - 1;
}

/* ---------------------------------------------------------- tournament */

/**
 * Emit one watermarked token and record the whole bracket.
 *
 * `ids`/`probs` are the filtered candidate pool (top-k/top-p already applied).
 * Draws 2**depth candidates i.i.d. from it, then runs a knockout bracket where
 * layer m is refereed by g-value m: a 1 beats a 0, ties go to a fair coin.
 */
export function tournamentStep(ids, probs, context, key, depth, rand) {
  const n = 1 << depth;
  const ctxHash = contextHash(key, context);
  const candidates = new Int32Array(n);
  const candProbs = new Float64Array(n);
  const g = [];
  for (let i = 0; i < n; i++) {
    const k = sampleIndex(probs, rand());
    candidates[i] = ids[k];
    candProbs[i] = probs[k];
    g.push(gValues(ctxHash, ids[k], depth));
  }

  const matches = [];
  let slots = Array.from({ length: n }, (_, i) => i);
  for (let layer = 0; layer < depth; layer++) {
    const next = [];
    for (let i = 0; i < slots.length; i += 2) {
      const left = slots[i], right = slots[i + 1];
      const gl = g[left][layer], gr = g[right][layer];
      const tie = gl === gr;
      const winner = tie ? (rand() < 0.5 ? left : right) : (gl > gr ? left : right);
      matches.push({ layer, left, right, winner, tie });
      next.push(winner);
    }
    slots = next;
  }
  const winnerSlot = slots[0];
  return {
    candidates, probs: candProbs, g, matches, winnerSlot,
    token: candidates[winnerSlot], context, depth,
  };
}

/** Unwatermarked baseline: one ordinary draw from the same distribution. */
export function plainStep(ids, probs, rand) {
  return ids[sampleIndex(probs, rand())];
}

/* ------------------------------------------------------------ detector */

const LG_C = [
  676.5203681218851, -1259.1392167224028, 771.32342877765313,
  -176.61502916214059, 12.507343278686905, -0.13857109526572012,
  9.9843695780195716e-6, 1.5056327351493116e-7,
];

/** Lanczos log-gamma, so the binomial tail can be summed in log space. */
function lgamma(z) {
  if (z < 0.5) return Math.log(Math.PI / Math.sin(Math.PI * z)) - lgamma(1 - z);
  z -= 1;
  let x = 0.99999999999980993;
  for (let i = 0; i < LG_C.length; i++) x += LG_C[i] / (z + i + 1);
  const t = z + LG_C.length - 0.5;
  return 0.5 * Math.log(2 * Math.PI) + (z + 0.5) * Math.log(t) - t + Math.log(x);
}

function erfc(x) {
  const z = Math.abs(x);
  const t = 1 / (1 + z / 2);
  const r = t * Math.exp(-z * z - 1.26551223 + t * (1.00002368 + t * (0.37409196 +
    t * (0.09678418 + t * (-0.18628806 + t * (0.27886807 + t * (-1.13520398 +
    t * (1.48851587 + t * (-0.82215223 + t * 0.17087277)))))))));
  return x >= 0 ? r : 2 - r;
}

/** P(X >= k) for X ~ Binomial(n, 1/2). Exact below the cutoff, normal beyond. */
export function binomSf(k, n, p = 0.5) {
  if (k <= 0) return 1;
  if (k > n) return 0;
  if (n <= 20000) {
    const logP = Math.log(p), logQ = Math.log1p(-p);
    let total = 0;
    for (let i = k; i <= n; i++) {
      total += Math.exp(lgamma(n + 1) - lgamma(i + 1) - lgamma(n - i + 1)
        + i * logP + (n - i) * logQ);
    }
    return Math.min(1, total);
  }
  const mu = n * p, sigma = Math.sqrt(n * p * (1 - p));
  return 0.5 * erfc((k - 0.5 - mu) / sigma / Math.SQRT2);
}

/**
 * Score a token sequence. `prefix` supplies context for the first few tokens;
 * repeated (context, token) pairs are counted once, as in the paper.
 */
export function detect(tokens, key, depth, contextWidth, prefix = [], maskRepeats = true) {
  const stream = [...prefix, ...tokens];
  const start = prefix.length;
  const perToken = new Array(tokens.length).fill(NaN);
  const cumulativeZ = new Array(tokens.length).fill(NaN);
  const seen = new Set();
  let successes = 0, scored = 0, nTokens = 0;

  for (let i = 0; i < tokens.length; i++) {
    const pos = start + i;
    if (pos < contextWidth) continue;
    const context = stream.slice(pos - contextWidth, pos);
    const token = stream[pos];
    if (maskRepeats) {
      const ngram = context.join(",") + ">" + token;
      if (seen.has(ngram)) continue;
      seen.add(ngram);
    }
    const g = gValues(contextHash(key, context), token, depth);
    let ones = 0;
    for (const b of g) ones += b;
    perToken[i] = ones / depth;
    successes += ones;
    scored += depth;
    nTokens += 1;
    cumulativeZ[i] = (successes - 0.5 * scored) / Math.sqrt(0.25 * scored);
  }

  if (scored === 0) {
    return { score: 0.5, nScored: 0, nTokens: 0, successes: 0, z: 0,
             pValue: 1, perToken, cumulativeZ, verdict: "inconclusive" };
  }
  const score = successes / scored;
  const z = (successes - 0.5 * scored) / Math.sqrt(0.25 * scored);
  const pValue = binomSf(successes, scored);
  let verdict;
  if (scored < 24) verdict = "inconclusive";
  else if (pValue < 1e-4) verdict = "watermarked";
  else if (pValue < 0.01) verdict = "likely watermarked";
  else verdict = "no evidence";
  return { score, nScored: scored, nTokens, successes, z, pValue, perToken, cumulativeZ, verdict };
}
