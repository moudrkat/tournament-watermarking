"""Drive a real causal LM through watermarked and unwatermarked decoding.

The two runs share a prompt, a sampling configuration and a seed, so any
difference in the detector's verdict comes from tournament sampling alone.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from functools import lru_cache

import numpy as np
import torch

from .sampler import StepTrace, plain_step, tournament_step

DEFAULT_MODEL = "distilgpt2"


@lru_cache(maxsize=2)
def load_model(name: str = DEFAULT_MODEL):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(name)
    model = AutoModelForCausalLM.from_pretrained(name)
    model.eval()
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer, model


@dataclass
class GenConfig:
    max_new_tokens: int = 120
    temperature: float = 1.0
    top_k: int = 40
    top_p: float = 0.95
    depth: int = 3
    context_width: int = 4
    key: int = 20260819
    seed: int = 0
    repetition_penalty: float = 1.15
    suppress_eos: bool = True


@dataclass
class Generation:
    tokens: np.ndarray
    prompt_tokens: np.ndarray
    text: str
    pieces: list[str] = field(default_factory=list)   # decoded text per token
    traces: list[StepTrace] = field(default_factory=list)
    entropy: np.ndarray = field(default_factory=lambda: np.zeros(0))


def _filter(logits: np.ndarray, temperature: float, top_k: int, top_p: float) -> np.ndarray:
    """Temperature + top-k + nucleus filtering, returned as a probability vector."""
    logits = logits.astype(np.float64) / max(temperature, 1e-5)
    logits -= logits[np.isfinite(logits)].max()
    probs = np.exp(logits)
    probs /= probs.sum()

    if top_k and top_k < probs.size:
        cut = np.argpartition(probs, -top_k)[:-top_k]
        probs[cut] = 0.0

    if top_p and top_p < 1.0:
        order = np.argsort(probs)[::-1]
        cumulative = np.cumsum(probs[order])
        keep = int(np.searchsorted(cumulative, top_p) + 1)
        probs[order[keep:]] = 0.0

    total = probs.sum()
    return probs / total if total > 0 else probs


def _entropy(probs: np.ndarray) -> float:
    p = probs[probs > 0]
    return float(-(p * np.log2(p)).sum())


@torch.no_grad()
def generate(
    prompt: str,
    cfg: GenConfig,
    watermark: bool,
    model_name: str = DEFAULT_MODEL,
    keep_traces: bool = True,
    progress=None,
) -> Generation:
    tokenizer, model = load_model(model_name)
    prompt_ids = tokenizer(prompt, return_tensors="pt").input_ids
    if prompt_ids.shape[1] == 0:
        prompt_ids = torch.tensor([[tokenizer.bos_token_id or tokenizer.eos_token_id]])

    rng = np.random.default_rng(cfg.seed)
    stream = [int(t) for t in prompt_ids[0]]
    n_prompt = len(stream)

    generated: list[int] = []
    traces: list[StepTrace] = []
    entropies: list[float] = []

    eos = tokenizer.eos_token_id
    past = None
    step_input = prompt_ids
    for step in range(cfg.max_new_tokens):
        out = model(step_input, past_key_values=past, use_cache=True)
        past = out.past_key_values
        logits = out.logits[0, -1].float().numpy().astype(np.float64)

        # Plain decoding hygiene -- neither of these touches the watermark, they
        # just stop a small model from collapsing into a loop or halting after a
        # handful of tokens, which would leave nothing to detect.
        if cfg.repetition_penalty != 1.0:
            seen_ids = np.unique(np.asarray(stream, dtype=np.int64))
            seen = logits[seen_ids]
            logits[seen_ids] = np.where(
                seen > 0, seen / cfg.repetition_penalty, seen * cfg.repetition_penalty
            )
        if cfg.suppress_eos and eos is not None:
            logits[eos] = -np.inf

        probs = _filter(logits, cfg.temperature, cfg.top_k, cfg.top_p)
        entropies.append(_entropy(probs))

        context = tuple(stream[-cfg.context_width:])
        if watermark:
            trace = tournament_step(probs, context, cfg.key, cfg.depth, rng)
            token = trace.token
            if keep_traces:
                traces.append(trace)
        else:
            token, _ = plain_step(probs, rng)

        stream.append(token)
        generated.append(token)
        if token == eos:
            break
        step_input = torch.tensor([[token]])
        if progress is not None:
            progress((step + 1) / cfg.max_new_tokens)

    pieces = [tokenizer.decode([t]) for t in generated]
    return Generation(
        tokens=np.array(generated, dtype=np.int64),
        prompt_tokens=np.array(stream[:n_prompt], dtype=np.int64),
        text=tokenizer.decode(generated),
        pieces=pieces,
        traces=traces,
        entropy=np.array(entropies),
    )


def tokenize(text: str, model_name: str = DEFAULT_MODEL) -> tuple[np.ndarray, list[str]]:
    tokenizer, _ = load_model(model_name)
    ids = tokenizer(text, return_tensors="np").input_ids[0].astype(np.int64)
    return ids, [tokenizer.decode([t]) for t in ids]


def decode(tokens: np.ndarray, model_name: str = DEFAULT_MODEL) -> str:
    tokenizer, _ = load_model(model_name)
    return tokenizer.decode([int(t) for t in tokens])


def vocab_size(model_name: str = DEFAULT_MODEL) -> int:
    tokenizer, _ = load_model(model_name)
    return int(len(tokenizer))
