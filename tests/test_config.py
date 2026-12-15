from pathlib import Path

import pytest

from hybrid_adc.adc import HybridADC, UniformADC, build_adc
from hybrid_adc.config import Config, load_config

CONFIGS = Path(__file__).parent.parent / "configs"


def test_defaults_without_a_file():
    assert load_config() == Config()


@pytest.mark.parametrize("path", sorted(CONFIGS.glob("*.yaml")), ids=lambda p: p.name)
def test_example_configs_load(path):
    cfg = load_config(path)
    assert isinstance(build_adc(cfg.adc), (UniformADC, HybridADC))


def test_overrides_are_typed_and_nested():
    cfg = load_config(overrides=["adc.bits=6", "model.name=facebook/opt-1.3b", "adc.thresholds=[0.1, 0.5]"])
    assert cfg.adc.bits == 6
    assert cfg.model.name == "facebook/opt-1.3b"
    assert cfg.adc.thresholds == [0.1, 0.5]


def test_unknown_keys_are_errors():
    with pytest.raises(ValueError, match="bitz"):
        load_config(overrides=["adc.bitz=6"])
