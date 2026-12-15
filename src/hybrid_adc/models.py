"""Load HuggingFace models and move their linear layers onto crossbars."""

import re

import torch
from torch import nn

from simulator.algorithms.dnn.torch.linear import AnalogLinear


def load_model(name: str, auto_class, device: str):
    """Load a HuggingFace model and tokenizer for inference in float32."""
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(name)
    model = auto_class.from_pretrained(name, torch_dtype=torch.float32)
    return model.to(device).eval(), tokenizer


def to_analog(model: nn.Module, params, include: str = ".*", exclude: str = "") -> list[str]:
    """Replace ``nn.Linear`` layers with CrossSim analog layers, in place.

    Only exact ``nn.Linear`` layers are converted (not subclasses, and not
    GPT-2's ``Conv1D``). A layer is converted when its name matches
    ``include`` and does not match ``exclude``.

    Returns:
        Names of the converted layers.
    """
    names = [
        name
        for name, module in model.named_modules()
        if type(module) is nn.Linear
        and re.search(include, name)
        and not (exclude and re.search(exclude, name))
    ]
    for name in names:
        parent_name, _, child_name = name.rpartition(".")
        parent = model.get_submodule(parent_name)
        setattr(parent, child_name, AnalogLinear.from_torch(getattr(parent, child_name), params))
    return names
