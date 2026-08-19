"""Tournament Watermarking -- an interactive simulation of SynthID-Text.

Anthropic now ships a machine-detectable watermark in Claude's output, using a
variant of Google DeepMind's SynthID-Text. This Space implements that scheme end
to end on a real (small) language model so you can watch it work: the bracket
that picks each token, the statistical trace it leaves, and the conditions under
which it fades away.
"""

from __future__ import annotations

import numpy as np
import gradio as gr

import theme
import viz
from synthid.detector import detect
from synthid.generate import (
    DEFAULT_MODEL,
    GenConfig,
    generate,
    load_model,
    tokenize,
    vocab_size,
)

MODELS = ["distilgpt2", "gpt2"]

EXAMPLES = [
    "The lighthouse keeper had not spoken to another person in",
    "In the third year of the drought, the villagers decided to",
    "Scientists announced today that the deep-sea expedition had recovered",
    "def quicksort(arr):\n    if len(arr) <= 1:",
]


def _cfg(max_new, temperature, top_k, depth, ctx, key, seed) -> GenConfig:
    return GenConfig(
        max_new_tokens=int(max_new),
        temperature=float(temperature),
        top_k=int(top_k),
        top_p=0.95,
        depth=int(depth),
        context_width=int(ctx),
        key=int(key),
        seed=int(seed),
    )


# ---------------------------------------------------------------- tab 1

def run_generation(
    prompt, model_name, max_new, temperature, top_k, depth, ctx, key, seed,
    progress=gr.Progress(),
):
    cfg = _cfg(max_new, temperature, top_k, depth, ctx, key, seed)
    progress(0.02, desc="loading model")
    load_model(model_name)

    progress(0.05, desc="generating with tournament sampling")
    wm = generate(prompt, cfg, watermark=True, model_name=model_name)
    progress(0.55, desc="generating the un-watermarked control")
    plain = generate(prompt, cfg, watermark=False, model_name=model_name, keep_traces=False)
    progress(0.9, desc="scoring")

    r_wm = detect(wm.tokens, cfg.key, cfg.depth, cfg.context_width, prefix=wm.prompt_tokens)
    r_pl = detect(plain.tokens, cfg.key, cfg.depth, cfg.context_width, prefix=plain.prompt_tokens)

    cards = f"""<div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(300px,1fr));gap:14px">
      {viz.verdict_card("Watermarked run", "Generated with tournament sampling under this key.", r_wm)}
      {viz.verdict_card("Control run", "Same model, same prompt, ordinary sampling.", r_pl)}
    </div>"""

    chart = (
        '<div class="wm-card"><div class="wm-eyebrow">Evidence as the text grows</div>'
        + viz.legend([("watermarked", "var(--wm-s1)"), ("control", "var(--wm-s2)")])
        + viz.evidence_chart([
            {"label": "watermarked", "values": list(r_wm.cumulative_z), "color": "var(--wm-s1)"},
            {"label": "control", "values": list(r_pl.cumulative_z), "color": "var(--wm-s2)"},
        ])
        + '<div class="wm-note">The detector is not looking for a phrase, it is '
        "accumulating small biases. Each token nudges the running z-score; the "
        "watermarked line walks out of the band a keyless text stays inside.</div></div>"
    )

    streams = f"""<div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(320px,1fr));gap:16px">
      <div class="wm-card"><div class="wm-eyebrow">Watermarked</div>
        {viz.token_stream(wm.pieces, r_wm.per_token, cfg.depth)}</div>
      <div class="wm-card"><div class="wm-eyebrow">Control</div>
        {viz.token_stream(plain.pieces, r_pl.per_token, cfg.depth)}</div>
    </div>{viz.stream_legend(cfg.depth)}"""

    entropy = (
        viz.entropy_chart(wm.entropy)
        + '<div class="wm-note">Entropy is the watermark\'s raw material. Where the model '
        "is certain what comes next, every candidate in the bracket is the same token, "
        "every match is a tie, and the coin flips leave no signal.</div>"
    )

    state = {
        "cfg": cfg,
        "model": model_name,
        "wm_tokens": wm.tokens,
        "wm_prompt": wm.prompt_tokens,
        "wm_pieces": wm.pieces,
        "traces": wm.traces,
    }

    return (
        viz.wrap(cards),
        viz.wrap(chart),
        viz.wrap(streams),
        viz.wrap(entropy),
        state,
        gr.update(maximum=max(len(wm.traces) - 1, 1), value=0,
                  info=f"{len(wm.traces)} tokens were generated"),
    )


# ---------------------------------------------------------------- tab 2

def show_bracket(state, index):
    if not state or not state.get("traces"):
        return viz.wrap('<div class="wm-note">Generate some text on the first tab, '
                        "then come back to inspect any single step.</div>"), ""
    traces = state["traces"]
    i = int(min(max(index, 0), len(traces) - 1))
    trace = traces[i]
    tokenizer, _ = load_model(state["model"])
    candidate_text = [tokenizer.decode([int(t)]) for t in trace.candidates]

    ctx_text = tokenizer.decode([int(t) for t in trace.context])
    ones = int(trace.winner_g.sum())
    header = f"""<div class="wm-card" style="margin-bottom:12px">
      <div class="wm-eyebrow">Step {i + 1} of {len(traces)}</div>
      <div style="font-size:14px;color:var(--wm-ink2);margin-bottom:6px">
        context window <span class="wm-mono">{viz.esc(repr(ctx_text))}</span>
        &nbsp;&rarr;&nbsp; emitted <span class="wm-mono"
        style="font-weight:600;color:var(--wm-ink)">{viz.esc(repr(tokenizer.decode([trace.token])))}</span>
      </div>
      <div class="wm-note">The winner carries g = {ones}/{trace.depth}. Averaged over
      enough tokens, that fraction is the entire watermark.</div>
    </div>"""

    return (
        viz.wrap(header + viz.bracket(trace, candidate_text)),
        viz.wrap(viz.bracket_table(trace, candidate_text)),
    )


# ---------------------------------------------------------------- tab 3

def run_detect(text, model_name, depth, ctx, key):
    if not text.strip():
        return viz.wrap('<div class="wm-note">Paste some text to score it.</div>'), "", ""
    ids, pieces = tokenize(text, model_name)
    r = detect(ids, int(key), int(depth), int(ctx))
    card = viz.verdict_card(
        "Scored text",
        "Only the text and the key were used -- no metadata, no hidden characters.",
        r,
    )
    stream = (
        f'<div class="wm-card" style="margin-top:14px">'
        f'<div class="wm-eyebrow">Per-token evidence</div>'
        f"{viz.token_stream(pieces, r.per_token, int(depth))}</div>"
        f"{viz.stream_legend(int(depth))}"
    )
    return viz.wrap(card), viz.wrap(stream), viz.wrap(viz.null_distribution(r))


# ---------------------------------------------------------------- tab 4

def run_robustness(state, trials, progress=gr.Progress()):
    if not state or state.get("wm_tokens") is None:
        return (viz.wrap('<div class="wm-note">Generate some text on the first tab first.</div>'), "")
    cfg: GenConfig = state["cfg"]
    tokens = np.asarray(state["wm_tokens"])
    prompt = np.asarray(state["wm_prompt"])
    V = vocab_size(state["model"])

    levels = [0.0, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5]
    mean, lo, hi = [], [], []
    for n, frac in enumerate(levels):
        progress(n / len(levels), desc=f"editing {frac:.0%} of tokens")
        zs = []
        for t in range(int(trials)):
            rng = np.random.default_rng(1234 + t)
            edited = tokens.copy()
            k = int(round(frac * len(edited)))
            if k:
                idx = rng.choice(len(edited), size=k, replace=False)
                edited[idx] = rng.integers(0, V, size=k)
            zs.append(
                detect(edited, cfg.key, cfg.depth, cfg.context_width, prefix=prompt).z
            )
        zs = np.array(zs)
        mean.append(float(zs.mean()))
        lo.append(float(zs.min()))
        hi.append(float(zs.max()))

    edit_chart = viz.line_band_chart(
        [f * 100 for f in levels], mean, lo, hi,
        "percent of tokens replaced", "z",
    )

    lengths = sorted({max(8, int(len(tokens) * f)) for f in (0.05, 0.1, 0.2, 0.35, 0.5, 0.7, 0.85, 1.0)})
    lz = [detect(tokens[:n], cfg.key, cfg.depth, cfg.context_width, prefix=prompt).z for n in lengths]
    len_chart = viz.line_band_chart(
        [float(n) for n in lengths], lz, lz, lz, "tokens scored", "z",
    )

    left = (
        '<div class="wm-card"><div class="wm-eyebrow">Editing the text away</div>'
        + edit_chart
        + '<div class="wm-note">Each level replaces that share of tokens at random and '
        "re-scores. The signal decays smoothly rather than switching off -- which is why "
        "light editing survives detection and a genuine rewrite does not.</div></div>"
    )
    right = (
        '<div class="wm-card" style="margin-top:14px"><div class="wm-eyebrow">'
        "How much text detection needs</div>"
        + len_chart
        + '<div class="wm-note">Evidence accumulates with the square root of length. A '
        "sentence is not enough; a few paragraphs usually are.</div></div>"
    )
    return viz.wrap(left), viz.wrap(right)


# ---------------------------------------------------------------- explainer

ABOUT = """
## What this Space is

In August 2026 Anthropic began embedding a machine-detectable watermark in
Claude's text output, Claude Code included. It is **not** metadata and **not**
hidden Unicode: the mark lives in the statistical fingerprint of the token
sequence itself, using a variant of Google DeepMind's **SynthID-Text** called
*tournament sampling*.

This Space is a working implementation of that scheme, running on a real (if
small) GPT-2. Nothing here is mocked — the brackets you see are the brackets that
produced the text, and the p-values come from the same arithmetic a real detector
would use.

## The mechanism in three steps

**1 — A keyed coin for every token.** A pseudorandom function turns
`(watermark key, the last H tokens, a candidate token, layer m)` into a bit called
a *g-value*. Without the key those bits are indistinguishable from fair coin
flips. With the key, anyone can recompute them from the text alone.

**2 — Generation biases toward the 1s.** Instead of drawing one token, the model
draws `2^M` candidates from its own distribution and runs a knockout bracket.
Layer *m* is refereed by g-value *m*: a 1 beats a 0, and a tie is settled by a
fair coin. The winner is emitted. Crucially the model's beliefs are untouched —
the watermark only decides *which* of several plausible continuations wins, so
the text stays fluent.

**3 — Detection is an average.** Recompute each token's g-values and take the
mean. A keyless text sits at 0.5; watermarked text drifts above it. The p-value
is the binomial tail: the chance a text with no watermark would look this biased.

## What it does and does not do

- **No identifiers.** The mark carries no user, organisation or conversation ID.
  It answers "did this key generate this text", nothing more.
- **Entropy is the budget.** When the model is certain what comes next, every
  bracket slot holds the same token, every match is a tie, and the coin flips
  leave nothing behind. This is why the mark is weak on short answers, rote
  factual passages and boilerplate code. **Drag the temperature slider down to
  watch it happen** — that is the honest lever here, because a 82M-parameter
  model writes high-entropy pseudo-code rather than the predictable boilerplate
  the effect is really about.
- **Length matters.** Evidence grows with the square root of the token count.
- **It is removable.** Substantial rewriting destroys it, as the robustness tab
  shows. It is a provenance signal, not a lock.
- **The key is the whole secret.** Score any text under the wrong key and you get
  noise centred on 0.5, exactly as for unwatermarked text.


### Measured on this Space

distilgpt2, 140 tokens, depth M = 3, one seed — the numbers you should expect to
reproduce:

| temperature | entropy | z | p |
|---|---|---|---|
| 0.3 | 0.90 bits | +4.1 | 2e-05 |
| 0.5 | 1.85 bits | +5.1 | 2e-07 |
| 0.7 | 2.55 bits | +6.2 | 4e-10 |
| 1.0 | 3.65 bits | +8.2 | 7e-17 |
| 1.3 | 4.13 bits | +8.8 | 4e-19 |

Entropy is the whole story: halve it and the evidence roughly halves with it.
Deeper brackets buy evidence too, because each layer contributes its own g-value —
at temperature 1.0, M = 1 gives z = +5.2 and M = 4 gives z = +9.7.

## Sources

- [Root.cz — Watermarking u Claude Code je tu](https://www.root.cz/zpravicky/watermarking-u-claude-code-je-tu/)
- Dathathri et al., *Scalable watermarking for identifying large language model
  outputs*, **Nature** 634 (2024) — the SynthID-Text paper this implements.
"""

MASTHEAD = """
<div class="wm-masthead">
  <h1>Tournament Watermarking</h1>
  <div class="wm-dateline">
    <span>Vol. I &middot; No. 1</span>
    <span>A working simulation of SynthID-Text</span>
    <span>Price: one g-value</span>
  </div>
</div>
<div class="wm-rule-double"></div>
<div class="wm-standfirst">
Anthropic now embeds a machine-detectable watermark in Claude&rsquo;s output,
Claude Code included. It is <strong>not</strong> metadata and <strong>not</strong>
hidden Unicode &mdash; the mark lives in the statistical fingerprint of the token
sequence itself, through a variant of Google DeepMind&rsquo;s
<strong>SynthID-Text</strong> called <em>tournament sampling</em>.
</div>
<div class="wm-standfirst" style="margin-top:12px">
The whole idea in one breath: a language model rarely has one right next word, it
has dozens of near-equally good ones &mdash; and that freedom is the hiding place.
A secret key becomes a coin flip for every candidate word, generation quietly
prefers the words whose coin came up heads, and the prose reads exactly as it
would have anyway. Anyone holding the key can then measure the bias and recover
the signal. Below, the mechanism in full &mdash; and nothing here is mocked: the
brackets you see are the brackets that wrote the text.
</div>
"""

with gr.Blocks(title="Tournament Watermarking") as demo:
    # Injected as a component rather than via Blocks(css=...), which moved to
    # launch() in Gradio 6 -- this works on both major versions.
    gr.HTML(f"<style>{theme.CSS}</style>", padding=False)
    state = gr.State(None)
    gr.HTML(viz.wrap(MASTHEAD + viz.mechanism_diagram()), padding=False)

    with gr.Tabs():
        # ------------------------------------------------ generate
        with gr.Tab("Generate & detect"):
            with gr.Row():
                prompt = gr.Textbox(
                    label="Prompt", lines=3, scale=4, value=EXAMPLES[0],
                    placeholder="Give the model something to continue…",
                )
                with gr.Column(scale=1, min_width=170):
                    go = gr.Button("Generate", variant="primary", size="lg")
                    model_name = gr.Dropdown(MODELS, value=DEFAULT_MODEL, label="Model")
            gr.Examples(EXAMPLES, inputs=prompt, label="Try one")

            with gr.Accordion("Sampling and watermark settings", open=False):
                with gr.Row():
                    max_new = gr.Slider(32, 300, 140, step=4, label="Tokens to generate")
                    temperature = gr.Slider(0.3, 1.6, 1.0, step=0.05, label="Temperature",
                                            info="higher = more entropy = stronger mark")
                    top_k = gr.Slider(0, 200, 40, step=5, label="Top-k")
                with gr.Row():
                    depth = gr.Slider(1, 4, 3, step=1, label="Tournament depth M",
                                      info="2^M candidates per token; M g-values per token")
                    ctx = gr.Slider(1, 6, 4, step=1, label="Context width H",
                                    info="tokens of history that seed the g-value hash")
                    key = gr.Number(20260819, label="Watermark key", precision=0)
                    seed = gr.Number(0, label="Sampling seed", precision=0)

            cards_out = gr.HTML()
            chart_out = gr.HTML()
            streams_out = gr.HTML()
            with gr.Accordion("Where the signal comes from (entropy)", open=False):
                entropy_out = gr.HTML()

        # ------------------------------------------------ bracket
        with gr.Tab("Inside one token"):
            gr.Markdown(
                "Every emitted token is the survivor of a knockout bracket. "
                "Red nodes carry the g-bit **1** for the match they are in, blue nodes **0**; "
                "1 beats 0, and ⟳ marks a tie settled by a coin flip — a match that "
                "contributed no watermark signal at all."
            )
            step_idx = gr.Slider(0, 1, 0, step=1, label="Generation step",
                                 info="generate some text first")
            bracket_out = gr.HTML()
            table_out = gr.HTML()

        # ------------------------------------------------ detect
        with gr.Tab("Score any text"):
            gr.Markdown(
                "Paste anything — model output, your own prose, text from the first tab. "
                "The detector sees only the text and the key."
            )
            with gr.Row():
                detect_text = gr.Textbox(label="Text", lines=9, scale=3)
                with gr.Column(scale=1, min_width=180):
                    d_go = gr.Button("Score", variant="primary")
                    d_model = gr.Dropdown(MODELS, value=DEFAULT_MODEL, label="Tokenizer")
                    d_key = gr.Number(20260819, label="Key", precision=0)
                    d_depth = gr.Slider(1, 4, 3, step=1, label="Depth M")
                    d_ctx = gr.Slider(1, 6, 4, step=1, label="Context H")
            d_card = gr.HTML()
            d_stream = gr.HTML()
            d_null = gr.HTML()

        # ------------------------------------------------ robustness
        with gr.Tab("Robustness"):
            gr.Markdown(
                "How much editing does it take to wash the mark out, and how much text "
                "does a detector need? Both sweeps run on the watermarked text from the "
                "first tab."
            )
            with gr.Row():
                trials = gr.Slider(1, 12, 5, step=1, label="Trials per level")
                r_go = gr.Button("Run sweeps", variant="primary")
            r_edit = gr.HTML()
            r_len = gr.HTML()

        with gr.Tab("How it works"):
            gr.Markdown(ABOUT)

    gen_inputs = [prompt, model_name, max_new, temperature, top_k, depth, ctx, key, seed]
    gen_outputs = [cards_out, chart_out, streams_out, entropy_out, state, step_idx]
    go.click(run_generation, gen_inputs, gen_outputs).then(
        show_bracket, [state, step_idx], [bracket_out, table_out]
    )
    step_idx.change(show_bracket, [state, step_idx], [bracket_out, table_out])
    d_go.click(run_detect, [detect_text, d_model, d_depth, d_ctx, d_key],
               [d_card, d_stream, d_null])
    r_go.click(run_robustness, [state, trials], [r_edit, r_len])


if __name__ == "__main__":
    demo.queue(max_size=16).launch()
