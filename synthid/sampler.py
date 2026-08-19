"""Tournament sampling -- the SynthID-Text generation rule.

At each step we draw ``2**depth`` candidate tokens i.i.d. from the model's own
(already temperature/top-k/top-p filtered) distribution, then run a single
elimination bracket over them. Layer *m* of the bracket is refereed by g-value
column *m*: in each match the token whose g-bit is 1 beats the token whose g-bit
is 0, and a tie is broken by a fair coin.

The emitted token is therefore still a draw from the model's distribution -- the
watermark biases *which* of several equally-likely continuations gets picked, not
what the model believes. That is why the text stays fluent while its g-values
drift above the 0.5 a keyless observer would expect.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .ghash import context_hash, g_values


@dataclass
class Match:
    """One bracket match, kept for the visualiser."""

    layer: int
    left: int          # index into the candidate list
    right: int
    winner: int
    tie: bool


@dataclass
class StepTrace:
    """Everything that happened while emitting a single token."""

    candidates: np.ndarray          # (2**depth,) token ids, i.i.d. draws
    probs: np.ndarray               # model probability of each candidate
    g: np.ndarray                   # (2**depth, depth) g-values
    matches: list[Match] = field(default_factory=list)
    winner_slot: int = 0            # index into `candidates`
    token: int = 0                  # the emitted token id
    context: tuple[int, ...] = ()

    @property
    def depth(self) -> int:
        return int(self.g.shape[1])

    @property
    def winner_g(self) -> np.ndarray:
        return self.g[self.winner_slot]


def tournament_step(
    probs: np.ndarray,
    context: tuple[int, ...],
    key: int,
    depth: int,
    rng: np.random.Generator,
) -> StepTrace:
    """Emit one watermarked token from `probs` and record the whole bracket."""
    n = 1 << depth
    vocab = np.flatnonzero(probs > 0)
    p = probs[vocab]
    p = p / p.sum()
    candidates = rng.choice(vocab, size=n, replace=True, p=p)

    g = g_values(context_hash(key, context), candidates, depth)

    trace = StepTrace(
        candidates=candidates,
        probs=probs[candidates],
        g=g,
        context=context,
    )

    slots = np.arange(n)
    for layer in range(depth):
        nxt = []
        for i in range(0, len(slots), 2):
            left, right = int(slots[i]), int(slots[i + 1])
            gl, gr = int(g[left, layer]), int(g[right, layer])
            tie = gl == gr
            if tie:
                winner = left if rng.random() < 0.5 else right
            else:
                winner = left if gl > gr else right
            trace.matches.append(Match(layer, left, right, winner, tie))
            nxt.append(winner)
        slots = np.array(nxt)

    trace.winner_slot = int(slots[0])
    trace.token = int(candidates[trace.winner_slot])
    return trace


def plain_step(
    probs: np.ndarray, rng: np.random.Generator
) -> tuple[int, np.ndarray]:
    """Unwatermarked baseline: one ordinary draw from the same distribution."""
    vocab = np.flatnonzero(probs > 0)
    p = probs[vocab]
    p = p / p.sum()
    token = int(rng.choice(vocab, p=p))
    return token, probs
