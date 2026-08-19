"""Emit a fixture of Python-computed values for the JS port to match."""
import json, pathlib, sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import numpy as np
from synthid.detector import binom_sf, detect
from synthid.ghash import context_hash, g_values

rng = np.random.default_rng(0)
out = {"gvalues": [], "detections": [], "binom": []}

for key in (20260819, 1, 2**40 + 7):
    for depth in (1, 2, 3, 4):
        for _ in range(40):
            width = int(rng.integers(1, 7))
            ctx = [int(t) for t in rng.integers(0, 50257, size=width)]
            tok = int(rng.integers(0, 50257))
            g = g_values(context_hash(key, tuple(ctx)), np.array([tok]), depth)[0]
            out["gvalues"].append(
                {"key": key, "context": ctx, "token": tok, "depth": depth,
                 "g": [int(b) for b in g]}
            )

for seed, n, depth, width in ((1, 60, 3, 4), (2, 200, 2, 3), (3, 340, 4, 5), (4, 25, 1, 2)):
    r2 = np.random.default_rng(seed)
    prefix = [int(t) for t in r2.integers(0, 50257, size=width)]
    tokens = [int(t) for t in r2.integers(0, 900, size=n)]  # small vocab -> real repeats
    d = detect(np.array(tokens), 20260819, depth, width, prefix=np.array(prefix))
    out["detections"].append(
        {"tokens": tokens, "prefix": prefix, "key": 20260819, "depth": depth,
         "contextWidth": width, "successes": d.successes, "nScored": d.n_scored,
         "z": d.z, "pValue": d.p_value}
    )

for n, k in ((100, 50), (420, 294), (1000, 520), (24, 24), (60, 0), (300, 150)):
    out["binom"].append({"n": n, "k": k, "p": binom_sf(k, n)})

path = pathlib.Path(__file__).parent / "fixture.json"
path.write_text(json.dumps(out))
print(f"wrote {path.name}: {len(out['gvalues'])} g-values, "
      f"{len(out['detections'])} detections, {len(out['binom'])} tails")
