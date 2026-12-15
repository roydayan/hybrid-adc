"""Run configuration: plain dataclasses filled from a YAML file.

Unknown keys are errors, so a typo cannot silently fall back to a default.
"""

import dataclasses
import typing
from dataclasses import dataclass, field

import yaml


@dataclass
class ModelConfig:
    name: str = "facebook/opt-125m"  # any HuggingFace model id the task can load
    include: str = ".*"  # regex: nn.Linear layers to run on crossbars
    exclude: str = "lm_head"  # regex: layers kept digital ("" keeps none)


@dataclass
class TaskConfig:
    name: str = "perplexity"
    dataset: str = "Salesforce/wikitext"
    subset: str = "wikitext-2-raw-v1"
    split: str = "test"
    text_column: str = "text"
    max_length: int = 512  # tokens per window
    max_windows: int = 16  # 0 evaluates the whole split


@dataclass
class CrossbarConfig:
    input_bits: int = 8  # DAC resolution, sign included
    input_bitslicing: bool = True  # one MVM and one ADC conversion per input slice
    input_slice_bits: int = 1  # input bits per slice
    weight_bits: int = 0  # weight resolution, sign included (0 = full precision)
    weight_slices: int = 1  # arrays each weight is split over, each with its own ADC
    input_percentile: float = 1.0  # input range per batch: 1.0 = max |x|, <1 clips outliers
    max_rows: int = 0  # inputs per array; larger layers are split (0 = no limit)
    max_cols: int = 0  # outputs per array (0 = no limit)


@dataclass
class ADCConfig:
    kind: str = "uniform"  # "uniform" or "hybrid"
    bits: typing.Any = 8  # int, or for hybrid a list with one entry per bucket
    thresholds: list = field(default_factory=list)  # hybrid: bucket boundaries, fraction of full scale
    v_refs: list = field(default_factory=list)  # hybrid: SAR reference per bucket (default: bucket upper edge)
    range_scale: float = 1.0  # full scale as a fraction of the worst-case column output
    columns_per_adc: int = 1  # columns sharing one ADC, and so one offset
    offset_sigma: float = 0.0  # std of the per-ADC input offset, fraction of full scale


@dataclass
class Config:
    model: ModelConfig = field(default_factory=ModelConfig)
    task: TaskConfig = field(default_factory=TaskConfig)
    crossbar: CrossbarConfig = field(default_factory=CrossbarConfig)
    adc: ADCConfig = field(default_factory=ADCConfig)
    device: str = "cuda:0"  # "cpu" or "cuda:N"
    seed: int = 0
    baseline: bool = True  # also evaluate the unmodified digital model
    output: str = "outputs/results.jsonl"


def _build(cls, data: dict):
    """Fill dataclass ``cls`` from a dict, recursing into nested dataclasses."""
    hints = typing.get_type_hints(cls)
    unknown = set(data) - set(hints)
    if unknown:
        raise ValueError(f"Unknown {cls.__name__} keys {sorted(unknown)}; valid keys are {sorted(hints)}")
    kwargs = {}
    for key, value in data.items():
        nested = dataclasses.is_dataclass(hints[key])
        kwargs[key] = _build(hints[key], value or {}) if nested else value
    return cls(**kwargs)


def load_config(path: str | None = None, overrides: list[str] = ()) -> Config:
    """Load a YAML config, then apply ``section.key=value`` overrides."""
    data = {}
    if path:
        with open(path) as f:
            data = yaml.safe_load(f) or {}
    for item in overrides:
        dotted, sep, value = item.partition("=")
        if not sep:
            raise ValueError(f"Override '{item}' is not of the form key=value")
        *parents, leaf = dotted.split(".")
        node = data
        for name in parents:
            node = node.setdefault(name, {})
        node[leaf] = yaml.safe_load(value)
    return _build(Config, data)
