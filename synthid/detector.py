"""Mean-g detector.

Scoring is the mirror image of generation: walk the text, recompute each token's
g-values from the key and the tokens that precede it, and average them. A keyless
text averages 0.5 (each g is a fair coin). Watermarked text averages above 0.5,
because tournament sampling systematically preferred the 1s.

Everything the detector needs is in the text itself -- no metadata, no hidden
characters, no lookup of what was generated when.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .ghash import context_hash, g_values


@dataclass
class DetectionResult:
    score: float                 # mean g over all scored (token, layer) pairs
    n_scored: int                # number of scored pairs -- the evidence budget
    n_tokens: int                # tokens that survived repeated-context masking
    successes: int               # number of 1s
    z: float                     # standard normal deviate under the null
    p_value: float               # P(as extreme as this | no watermark)
    per_token: np.ndarray        # (T,) mean g per token, NaN where masked
    cumulative_z: np.ndarray     # (T,) running z, NaN until evidence exists

    @property
    def verdict(self) -> str:
        if self.n_scored < 24:
            return "inconclusive"
        if self.p_value < 1e-4:
            return "watermarked"
        if self.p_value < 0.01:
            return "likely watermarked"
        return "no evidence"


def binom_sf(k: int, n: int, p: float = 0.5) -> float:
    """P(X >= k) for X ~ Binomial(n, p). Exact for small n, normal beyond."""
    if k <= 0:
        return 1.0
    if k > n:
        return 0.0
    if n <= 20000:
        # exact, in log space so the ratio never overflows
        log_p, log_q = math.log(p), math.log1p(-p)
        total = 0.0
        for i in range(k, n + 1):
            total += math.exp(
                math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1)
                + i * log_p + (n - i) * log_q
            )
        return min(1.0, total)
    mu, sigma = n * p, math.sqrt(n * p * (1 - p))
    z = (k - 0.5 - mu) / sigma
    return 0.5 * math.erfc(z / math.sqrt(2))


def detect(
    tokens: np.ndarray,
    key: int,
    depth: int,
    context_width: int,
    prefix: np.ndarray | None = None,
    mask_repeats: bool = True,
) -> DetectionResult:
    """Score `tokens`; `prefix` supplies context for the first few tokens."""
    tokens = np.asarray(tokens, dtype=np.int64).reshape(-1)
    prefix = (
        np.asarray(prefix, dtype=np.int64).reshape(-1)
        if prefix is not None
        else np.zeros(0, dtype=np.int64)
    )
    stream = np.concatenate([prefix, tokens])
    start = len(prefix)

    per_token = np.full(len(tokens), np.nan)
    seen: set[tuple[int, ...]] = set()
    successes = 0
    scored = 0
    n_tokens = 0
    cumulative_z = np.full(len(tokens), np.nan)

    for i in range(len(tokens)):
        pos = start + i
        lo = max(0, pos - context_width)
        context = tuple(int(t) for t in stream[lo:pos])
        if len(context) < context_width:
            continue  # not enough history to reproduce the generator's context

        token = int(stream[pos])
        if mask_repeats:
            ngram = context + (token,)
            if ngram in seen:
                continue
            seen.add(ngram)

        g = g_values(context_hash(key, context), np.array([token]), depth)[0]
        per_token[i] = float(g.mean())
        successes += int(g.sum())
        scored += depth
        n_tokens += 1
        cumulative_z[i] = (successes - 0.5 * scored) / math.sqrt(0.25 * scored)

    if scored == 0:
        return DetectionResult(
            0.5, 0, 0, 0, 0.0, 1.0, per_token, cumulative_z
        )

    score = successes / scored
    z = (successes - 0.5 * scored) / math.sqrt(0.25 * scored)
    p_value = binom_sf(successes, scored, 0.5)
    return DetectionResult(
        score, scored, n_tokens, successes, z, p_value, per_token, cumulative_z
    )
