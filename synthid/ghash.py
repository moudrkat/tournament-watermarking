"""Pseudorandom g-value function for SynthID-Text style watermarking.

A g-value is a deterministic Bernoulli(1/2) bit derived from
``(watermark key, sliding context window, candidate token, tournament layer)``.

Because the bit is a *function* of the key and the preceding context, anyone who
knows the key can recompute it from the text alone -- that is the whole trick.
Without the key the bits are indistinguishable from coin flips, so the watermark
carries no user, organisation or conversation identifier.
"""

from __future__ import annotations

import numpy as np

_MASK = np.uint64(0xFFFFFFFFFFFFFFFF)
_C1 = np.uint64(0xBF58476D1CE4E5B9)
_C2 = np.uint64(0x94D049BB133111EB)
_GOLDEN = np.uint64(0x9E3779B97F4A7C15)
_S30, _S27, _S31, _S63 = (np.uint64(s) for s in (30, 27, 31, 63))


def _mix(x: np.ndarray) -> np.ndarray:
    """splitmix64 finaliser -- avalanches every input bit across all 64 outputs."""
    x = np.asarray(x, dtype=np.uint64)
    with np.errstate(over="ignore"):  # wraparound mod 2**64 is the point
        x = (x ^ (x >> _S30)) * _C1
        x = (x ^ (x >> _S27)) * _C2
    return x ^ (x >> _S31)


def context_hash(key: int, context: tuple[int, ...]) -> np.uint64:
    """Fold the watermark key and the sliding context window into one 64-bit seed."""
    h = _mix(np.uint64(key & 0xFFFFFFFFFFFFFFFF) ^ _GOLDEN)
    with np.errstate(over="ignore"):
        for token in context:
            h = _mix(h ^ (np.uint64(int(token) & 0xFFFFFFFFFFFFFFFF) + _GOLDEN))
    return h


def g_values(ctx_hash: np.uint64, tokens: np.ndarray, depth: int) -> np.ndarray:
    """g-values for `tokens` under one context.

    Returns an ``(len(tokens), depth)`` array of 0/1 uint8. Each column is one
    tournament layer; each entry is an independent-looking fair coin flip that is
    nonetheless fully reproducible from the key.
    """
    tokens = np.asarray(tokens, dtype=np.uint64).reshape(-1)
    with np.errstate(over="ignore"):
        seeds = _mix(np.uint64(ctx_hash) ^ _mix(tokens + _GOLDEN))
    layers = np.arange(1, depth + 1, dtype=np.uint64)
    bits = _mix(seeds[:, None] ^ layers[None, :]) >> _S63
    return bits.astype(np.uint8)


def g_values_for_context(
    key: int, context: tuple[int, ...], tokens: np.ndarray, depth: int
) -> np.ndarray:
    """Convenience wrapper: hash the context, then score the tokens."""
    return g_values(context_hash(key, context), tokens, depth)
