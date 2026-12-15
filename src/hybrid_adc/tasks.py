"""Evaluation tasks.

A task is a HuggingFace auto class that loads the model, plus a function
``evaluate(model, tokenizer, task_cfg, device) -> dict`` of metrics. To add
a task, write that function and add an entry to ``TASKS``.
"""

import math

import torch
from transformers import AutoModelForCausalLM


@torch.no_grad()
def perplexity(model, tokenizer, cfg, device: str) -> dict:
    """Perplexity of a causal language model over non-overlapping windows."""
    from datasets import load_dataset

    dataset = load_dataset(cfg.dataset, cfg.subset or None, split=cfg.split)
    text = "\n\n".join(dataset[cfg.text_column])
    ids = tokenizer(text, return_tensors="pt").input_ids

    starts = list(range(0, ids.size(1) - 1, cfg.max_length))
    if cfg.max_windows:
        starts = starts[: cfg.max_windows]

    total_nll, total_tokens = 0.0, 0
    for start in starts:
        window = ids[:, start : start + cfg.max_length].to(device)
        predicted = window.size(1) - 1  # the first token has no prediction
        total_nll += model(window, labels=window).loss.item() * predicted
        total_tokens += predicted

    return {"perplexity": math.exp(total_nll / total_tokens), "tokens": total_tokens}


TASKS = {
    "perplexity": (AutoModelForCausalLM, perplexity),
}
