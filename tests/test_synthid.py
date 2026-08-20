"""Correctness tests for the watermark itself -- no model required."""

import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import math

import numpy as np
import pytest

from synthid.detector import binom_sf, detect
from synthid.ghash import context_hash, g_values, g_values_for_context
from synthid.sampler import plain_step, tournament_step

KEY, DEPTH, H, V = 20260819, 3, 4, 4000


# ------------------------------------------------------------------ g-values

def test_g_values_are_fair_coins():
    g = g_values_for_context(KEY, (1, 2, 3, 4), np.arange(200_000), 4)
    assert g.shape == (200_000, 4)
    assert abs(g.mean() - 0.5) < 0.005
    for layer in range(4):
        assert abs(g[:, layer].mean() - 0.5) < 0.01


def test_g_values_are_deterministic():
    a = g_values_for_context(KEY, (7, 8), np.arange(64), 3)
    b = g_values_for_context(KEY, (7, 8), np.arange(64), 3)
    assert np.array_equal(a, b)


def test_g_values_depend_on_key_and_context():
    base = g_values_for_context(KEY, (7, 8), np.arange(4000), 3)
    other_key = g_values_for_context(KEY + 1, (7, 8), np.arange(4000), 3)
    other_ctx = g_values_for_context(KEY, (7, 9), np.arange(4000), 3)
    # a one-bit change to either input decorrelates the output
    assert 0.45 < (base == other_key).mean() < 0.55
    assert 0.45 < (base == other_ctx).mean() < 0.55


def test_layers_are_independent():
    g = g_values_for_context(KEY, (3,), np.arange(50_000), 2)
    assert 0.24 < ((g[:, 0] == 1) & (g[:, 1] == 1)).mean() < 0.26


# ------------------------------------------------------------------ sampler

def _dist(step, alpha, vocab=V):
    rng = np.random.default_rng(1000 + step)
    p = 1.0 / np.power(np.arange(1, vocab + 1), alpha)
    return (p[rng.permutation(vocab)] / p.sum())


def _run(alpha, n=250, watermark=True, key=KEY, depth=DEPTH, seed=0):
    rng = np.random.default_rng(seed)
    prefix = rng.integers(0, V, size=H)
    stream, out = list(prefix), []
    for i in range(n):
        p = _dist(i, alpha)
        if watermark:
            token = tournament_step(p, tuple(stream[-H:]), key, depth, rng).token
        else:
            token, _ = plain_step(p, rng)
        stream.append(token)
        out.append(token)
    return np.array(prefix), np.array(out)


def test_tournament_emits_a_candidate_and_records_every_match():
    rng = np.random.default_rng(0)
    trace = tournament_step(_dist(0, 1.0), (1, 2, 3, 4), KEY, 3, rng)
    assert len(trace.candidates) == 8
    assert trace.token in trace.candidates
    assert trace.token == trace.candidates[trace.winner_slot]
    assert len(trace.matches) == 4 + 2 + 1
    for m in trace.matches:
        assert m.winner in (m.left, m.right)
        if not m.tie:  # the g-bit, not the coin, decided it
            assert trace.g[m.winner, m.layer] == 1


def test_tournament_never_invents_tokens_outside_the_support():
    probs = np.zeros(V)
    probs[[3, 17, 91]] = 1 / 3
    rng = np.random.default_rng(1)
    for _ in range(50):
        assert tournament_step(probs, (0,) * H, KEY, 3, rng).token in (3, 17, 91)


def test_deterministic_distribution_forces_that_token():
    probs = np.zeros(V)
    probs[42] = 1.0
    rng = np.random.default_rng(2)
    trace = tournament_step(probs, (0,) * H, KEY, 3, rng)
    assert trace.token == 42
    assert all(m.tie for m in trace.matches)  # nothing for the watermark to bias


# ------------------------------------------------------------------ detector

def test_watermarked_text_is_detected():
    prefix, tokens = _run(0.7, watermark=True)
    r = detect(tokens, KEY, DEPTH, H, prefix=prefix)
    assert r.score > 0.6
    assert r.z > 6
    assert r.p_value < 1e-6
    assert r.verdict == "watermarked"


def test_unwatermarked_text_is_not_detected():
    prefix, tokens = _run(0.7, watermark=False)
    r = detect(tokens, KEY, DEPTH, H, prefix=prefix)
    assert abs(r.z) < 3
    assert r.verdict == "no evidence"


def test_wrong_key_sees_nothing():
    prefix, tokens = _run(0.7, watermark=True)
    r = detect(tokens, KEY + 1, DEPTH, H, prefix=prefix)
    assert abs(r.z) < 3
    assert r.verdict == "no evidence"


def test_low_entropy_weakens_the_mark():
    """The article's claim: source code and rote text watermark poorly."""
    hi_prefix, hi_tokens = _run(0.7)   # flat distribution: lots of entropy
    lo_prefix, lo_tokens = _run(3.0)   # peaked distribution: code-like
    hi = detect(hi_tokens, KEY, DEPTH, H, prefix=hi_prefix)
    lo = detect(lo_tokens, KEY, DEPTH, H, prefix=lo_prefix)
    assert hi.z > lo.z > 0


def test_evidence_grows_with_length():
    prefix, tokens = _run(0.7, n=400)
    zs = [detect(tokens[:n], KEY, DEPTH, H, prefix=prefix).z for n in (25, 100, 400)]
    assert zs[0] < zs[1] < zs[2]


def test_editing_degrades_detection():
    prefix, tokens = _run(0.7, n=300)
    rng = np.random.default_rng(5)
    clean = detect(tokens, KEY, DEPTH, H, prefix=prefix).z
    edited = tokens.copy()
    idx = rng.choice(len(edited), size=len(edited) // 2, replace=False)
    edited[idx] = rng.integers(0, V, size=len(idx))
    assert detect(edited, KEY, DEPTH, H, prefix=prefix).z < clean * 0.75


def test_repeated_context_masking_skips_duplicates():
    tokens = np.tile(np.array([5, 6, 7, 8]), 40)
    masked = detect(tokens, KEY, DEPTH, H, prefix=np.zeros(H, dtype=np.int64))
    unmasked = detect(tokens, KEY, DEPTH, H, prefix=np.zeros(H, dtype=np.int64),
                      mask_repeats=False)
    stream = np.concatenate([np.zeros(H, dtype=np.int64), tokens])
    distinct = {tuple(stream[i - H : i + 1]) for i in range(H, len(stream))}
    assert unmasked.n_tokens == len(tokens)
    assert masked.n_tokens == len(distinct)   # each context->token pair counts once
    assert masked.n_tokens < unmasked.n_tokens


def test_deeper_tournaments_carry_more_evidence():
    z = {}
    for d in (1, 3):
        prefix, tokens = _run(0.7, n=250, depth=d)
        z[d] = detect(tokens, KEY, d, H, prefix=prefix).z
    assert z[3] > z[1]


# ------------------------------------------------------------------ statistics

@pytest.mark.parametrize("n,k,expected", [(10, 0, 1.0), (10, 11, 0.0), (2, 1, 0.75)])
def test_binom_sf_edges(n, k, expected):
    assert binom_sf(k, n) == pytest.approx(expected, abs=1e-9)


def test_binom_sf_matches_a_hand_computed_value():
    # P(X >= 50 | n=100) = (1 + P(X = 50)) / 2, and C(100,50)/2^100 = 0.0795892
    assert binom_sf(50, 100) == pytest.approx(0.5397946, abs=1e-6)


def test_binom_sf_exact_and_normal_branches_agree():
    """The n > 20000 fallback must line up with the exact sum below the cutoff."""
    n, k = 20_000, 10_200
    exact = binom_sf(k, n)
    mu, sigma = n * 0.5, math.sqrt(n * 0.25)
    normal = 0.5 * math.erfc((k - 0.5 - mu) / sigma / math.sqrt(2))
    assert exact == pytest.approx(normal, rel=0.02)


def test_p_values_are_uniform_under_the_null():
    """False-positive rate must match the nominal level."""
    ps = []
    for seed in range(60):
        prefix, tokens = _run(0.7, n=120, watermark=False, seed=seed)
        ps.append(detect(tokens, KEY, DEPTH, H, prefix=prefix).p_value)
    assert np.mean(np.array(ps) < 0.05) < 0.15  # nominal 5%, small-sample slack


# ------------------------------------------------------------ generated CSS

def test_generated_gradients_are_valid_css():
    """A single malformed layer silently voids the whole background-image list.

    `circle` takes a length radius; a percentage is only legal on `ellipse`.
    One `radial-gradient(circle 7% ...)` once discarded all 163 ageing layers
    at a stroke, and nothing rendered -- no stains, no creases -- with no error
    anywhere. Guard the shape of every generated gradient.
    """
    import re
    import theme

    for name, css in (("light", theme._AGING_LIGHT), ("dark", theme._AGING_DARK),
                      ("crumple", theme._CRUMPLE_MASK)):
        bad = re.findall(r"radial-gradient\(\s*circle\s+[\d.]+%", css)
        assert not bad, f"{name}: percentage radius on circle is invalid CSS: {bad[:3]}"

        opens = css.count("(")
        closes = css.count(")")
        assert opens == closes, f"{name}: unbalanced parentheses ({opens} vs {closes})"

    # one background-size and one blend mode per layer, or the list silently
    # repeats and every other layer is composited wrongly
    n = theme._N_AGING
    assert theme._AGING_SIZES.count(",") == n
    assert theme._AGING_BLEND.count(",") == n


# ------------------------------------------------- the defining property

def test_tournament_sampling_is_non_distortionary():
    """The paper's central claim: the emitted token is still a draw from the
    model's own distribution.

    Tournament sampling biases *which* of several equally plausible
    continuations wins, not what the model believes. That holds in expectation
    over the key and context, so the context is varied per draw, exactly as it
    is during real generation. If the scheme distorted the distribution, the
    text would degrade -- this is the property that makes it "non-distortionary".
    """
    vocab = 12
    probs = np.array([0.28, 0.19, 0.13, 0.10, 0.08, 0.07, 0.05, 0.04,
                      0.03, 0.02, 0.007, 0.003])
    probs = probs / probs.sum()
    full = np.zeros(2000)
    full[:vocab] = probs

    rng = np.random.default_rng(7)
    draws = 60_000
    counts = np.zeros(vocab)
    for _ in range(draws):
        context = tuple(int(t) for t in rng.integers(0, 50257, size=H))
        counts[tournament_step(full, context, KEY, DEPTH, rng).token] += 1
    empirical = counts / draws

    # a plain multinomial draw of this size has standard error sqrt(p(1-p)/n);
    # allow five of those, which no distortionary scheme would survive
    se = np.sqrt(probs * (1 - probs) / draws)
    deviation = np.abs(empirical - probs)
    worst = float(np.max(deviation / se))
    print(f"\n  worst deviation from the model's distribution: {worst:.2f} standard errors")
    assert worst < 5.0, f"distribution distorted by {worst:.1f} SE"

    # and the ordering of the distribution is preserved exactly
    assert list(np.argsort(-empirical)[:4]) == list(np.argsort(-probs)[:4])


def test_watermark_still_present_in_that_same_setting():
    """The counterpart: undistorted, yet detectable. Guards against a trivial
    pass of the test above by a sampler that simply ignores the key."""
    rng = np.random.default_rng(11)
    probs = np.zeros(2000)
    probs[:12] = 1 / 12
    stream = [int(t) for t in rng.integers(0, 50257, size=H)]
    out = []
    for _ in range(400):
        tok = tournament_step(probs, tuple(stream[-H:]), KEY, DEPTH, rng).token
        stream.append(tok)
        out.append(tok)
    r = detect(np.array(out), KEY, DEPTH, H, prefix=np.array(stream[:H]))
    assert r.z > 5, f"undistorted but also undetectable: z={r.z:.2f}"
