"""Command line entry point: evaluate one model under one crossbar and ADC config.

    python -m hybrid_adc configs/opt125m_hybrid.yaml [section.key=value ...]
"""

import argparse
import dataclasses
import json
import time
from pathlib import Path

from hybrid_adc.config import load_config


def run(cfg) -> dict:
    """Evaluate the digital model, then the same model on analog crossbars."""
    # Imported here so that config errors surface before the heavy imports.
    import numpy as np
    import torch

    from hybrid_adc.crossbar import build_params
    from hybrid_adc.models import load_model, to_analog
    from hybrid_adc.tasks import TASKS

    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    if cfg.device.startswith("cuda"):
        import cupy

        cupy.random.seed(cfg.seed)

    auto_class, evaluate = TASKS[cfg.task.name]
    model, tokenizer = load_model(cfg.model.name, auto_class, cfg.device)
    result = {"config": dataclasses.asdict(cfg)}

    if cfg.baseline:
        result["digital"] = evaluate(model, tokenizer, cfg.task, cfg.device)

    layers = to_analog(model, build_params(cfg), cfg.model.include, cfg.model.exclude)
    result["analog_layers"] = len(layers)

    start = time.time()
    result["analog"] = evaluate(model, tokenizer, cfg.task, cfg.device)
    result["analog_seconds"] = round(time.time() - start, 1)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(prog="hybrid-adc", description=__doc__.splitlines()[0])
    parser.add_argument("config", help="YAML config file")
    parser.add_argument("overrides", nargs="*", help="section.key=value, e.g. adc.bits=6")
    args = parser.parse_args(argv)

    cfg = load_config(args.config, args.overrides)
    result = run(cfg)

    print(json.dumps(result, indent=2))
    output = Path(cfg.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("a") as f:
        f.write(json.dumps(result) + "\n")


if __name__ == "__main__":
    main()
