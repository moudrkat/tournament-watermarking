"""Bake a real run to JSON so the page can animate immediately.

The visitor should see the mechanism working before deciding whether to
download 80 MB of model weights. This records an actual run -- every candidate
draw, every g-value, every match, the emitted token -- so the animation is a
replay of something that really happened, not a mock-up.
"""

from __future__ import annotations

import json
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from synthid.detector import detect
from synthid.generate import GenConfig, generate, load_model

OUT = pathlib.Path(__file__).resolve().parents[1] / "static" / "pregenerated.json"
PROMPT = "The lighthouse keeper had not spoken to another person in"
MODEL = "distilgpt2"


def main() -> None:
    cfg = GenConfig(max_new_tokens=88, temperature=1.0, top_k=40, depth=3,
                    context_width=4, key=20260819, seed=0)
    tokenizer, _ = load_model(MODEL)

    wm = generate(PROMPT, cfg, watermark=True, model_name=MODEL)
    pl = generate(PROMPT, cfg, watermark=False, model_name=MODEL, keep_traces=False)

    r_wm = detect(wm.tokens, cfg.key, cfg.depth, cfg.context_width, prefix=wm.prompt_tokens)
    r_pl = detect(pl.tokens, cfg.key, cfg.depth, cfg.context_width, prefix=pl.prompt_tokens)

    steps = []
    for trace, piece in zip(wm.traces, wm.pieces):
        steps.append({
            "cands": [tokenizer.decode([int(t)]) for t in trace.candidates],
            "p": [round(float(x), 5) for x in trace.probs],
            "g": [[int(b) for b in row] for row in trace.g],
            "m": [[m.layer, m.left, m.right, m.winner, int(m.tie)] for m in trace.matches],
            "w": int(trace.winner_slot),
            "piece": piece,
        })

    data = {
        "model": MODEL,
        "prompt": PROMPT,
        "cfg": {"depth": cfg.depth, "contextWidth": cfg.context_width,
                "key": cfg.key, "temperature": cfg.temperature, "topK": cfg.top_k},
        "steps": steps,
        "entropy": [round(float(x), 3) for x in wm.entropy],
        "wm": {"pieces": wm.pieces,
               "perToken": [None if np.isnan(v) else round(float(v), 4) for v in r_wm.per_token],
               "cumZ": [None if np.isnan(v) else round(float(v), 4) for v in r_wm.cumulative_z],
               "score": round(r_wm.score, 6), "z": round(r_wm.z, 4),
               "p": r_wm.p_value, "nTokens": r_wm.n_tokens,
               "nScored": r_wm.n_scored, "successes": r_wm.successes,
               "verdict": r_wm.verdict},
        "pl": {"pieces": pl.pieces,
               "perToken": [None if np.isnan(v) else round(float(v), 4) for v in r_pl.per_token],
               "cumZ": [None if np.isnan(v) else round(float(v), 4) for v in r_pl.cumulative_z],
               "score": round(r_pl.score, 6), "z": round(r_pl.z, 4),
               "p": r_pl.p_value, "nTokens": r_pl.n_tokens,
               "nScored": r_pl.n_scored, "successes": r_pl.successes,
               "verdict": r_pl.verdict},
    }

    OUT.write_text(json.dumps(data, separators=(",", ":")))
    kb = OUT.stat().st_size // 1024
    print(f"wrote {OUT.name}: {len(steps)} steps, {kb} KB")
    print(f"  watermarked z={r_wm.z:+.2f} p={r_wm.p_value:.2e} -> {r_wm.verdict}")
    print(f"  control     z={r_pl.z:+.2f} p={r_pl.p_value:.2e} -> {r_pl.verdict}")
    print(f"  text: {wm.text[:90]!r}")


if __name__ == "__main__":
    main()
