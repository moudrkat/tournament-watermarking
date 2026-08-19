---
title: Tournament Watermarking
emoji: 🎲
colorFrom: blue
colorTo: red
sdk: gradio
sdk_version: 6.24.0
app_file: app.py
pinned: false
license: mit
short_description: Interactive simulation of SynthID-Text watermarking
---

# Tournament Watermarking

An interactive simulation of the **SynthID-Text** scheme that Anthropic now uses
to watermark Claude's output, including Claude Code
([root.cz](https://www.root.cz/zpravicky/watermarking-u-claude-code-je-tu/)).

The watermark is not metadata and not hidden Unicode. It lives in the statistical
fingerprint of the token sequence itself. This Space implements the scheme end to
end on a real GPT-2 so you can watch it happen.

![The generate & detect tab](assets/screenshot.png)

## What you can do

| Tab | What it shows |
|---|---|
| **Generate & detect** | Generates the same prompt twice — once through the watermark bracket, once normally — then hands both to a detector that sees only the text and a key. |
| **Inside one token** | The knockout bracket behind any single emitted token: the candidate draws, the g-bit refereeing each match, and the ties settled by a coin. |
| **Score any text** | Paste anything and score it, with the observed statistic plotted against the keyless null distribution. |
| **Robustness** | How fast the signal decays under editing, and how much text a detector needs. |

## The mechanism

1. **A keyed coin per token.** A pseudorandom function maps
   `(key, last H tokens, candidate token, layer m)` to a bit — the *g-value*.
   Without the key those bits look like fair coin flips; with it, anyone can
   recompute them from the text alone.
2. **Generation biases toward the 1s.** The model draws `2^M` candidates from its
   own distribution and runs a single-elimination bracket. Layer *m* is refereed
   by g-value *m*: 1 beats 0, ties go to a coin. The model's beliefs are never
   altered — the watermark only picks among continuations the model already
   considered plausible, which is why the text stays fluent.
3. **Detection is an average.** Recompute every token's g-values and take the
   mean. Keyless text sits at 0.5; watermarked text drifts above. The p-value is
   the binomial tail.

## What the simulation reproduces

- **No identifiers.** The mark answers "did this key generate this text" and
  nothing else — no user, organisation or conversation ID.
- **Entropy is the budget.** On low-entropy text the bracket fills with identical
  tokens, every match ties, and the coin flips leave nothing behind. Lower the
  temperature to see it: measured on distilgpt2 over 140 tokens at depth 3,
  entropy 3.65 bits gives z = +8.2 while 0.90 bits gives z = +4.1. (A model this
  small writes high-entropy pseudo-code, so the code prompt does *not* reproduce
  the weak-on-source-code effect — temperature is the honest lever here.)
- **Length matters.** Evidence grows with the square root of the token count.
- **It is removable.** Substantial rewriting destroys it. It is a provenance
  signal, not a lock.
- **The key is the whole secret.** Score watermarked text under the wrong key and
  you get noise centred on 0.5.

## Running locally

```bash
uv venv && uv pip install -r requirements.txt
python app.py
```

## Tests

The watermark logic is tested independently of any model — fairness and key
sensitivity of the g-value hash, bracket invariants, detection power, the
false-positive rate under the null, and the entropy/length/editing effects above:

```bash
python -m pytest tests/ -q
```

## Design

The page is set as a newspaper: cream stock, warm black ink, a serif display
face, hairline and double rules, square corners. That is a design-system swap,
not a coat of paint — the categorical inks were re-validated against the paper
surface rather than inherited, because the usual screen palette fails contrast on
cream. Both modes clear every gate:

| | worst adjacent CVD ΔE | normal-vision ΔE | contrast vs surface |
|---|---|---|---|
| paper `#f5efe2` | 8.0 | 23.3 | all ≥ 3:1 |
| night `#1c1a17` | 8.5 | 23.5 | all ≥ 3:1 |

Every chart is hand-built inline SVG driven by CSS custom properties, so one
markup string renders correctly in both themes without a re-render. Gradio only
supplies the controls.

## Layout

```
synthid/ghash.py      keyed pseudorandom g-values
synthid/sampler.py    tournament sampling, instrumented for the visualiser
synthid/detector.py   mean-g detector with exact binomial p-values
synthid/generate.py   decoding loop over a real causal LM
theme.py              palette and CSS
viz.py                inline-SVG charts and the bracket diagram
app.py                Gradio UI
```

## Sources

- Root.cz — [Watermarking u Claude Code je tu](https://www.root.cz/zpravicky/watermarking-u-claude-code-je-tu/)
- Dathathri et al., *Scalable watermarking for identifying large language model outputs*,
  **Nature** 634 (2024) — the SynthID-Text paper this implements.

## Note

This is an independent educational reimplementation of the published SynthID-Text
scheme. It is not Anthropic's production watermark, and its keys and parameters
are arbitrary — it cannot detect real Claude output.

MIT licensed.
