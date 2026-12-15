"""End-to-end checks through CrossSim on CPU. Skipped when it is not installed."""

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("simulator")

from hybrid_adc.config import Config  # noqa: E402
from hybrid_adc.crossbar import build_params  # noqa: E402
from hybrid_adc.models import to_analog  # noqa: E402


def _analog_copy(linear, cfg):
    model = torch.nn.Sequential(torch.nn.Linear(linear.in_features, linear.out_features))
    model[0].load_state_dict(linear.state_dict())
    assert to_analog(model, build_params(cfg)) == ["0"]
    return model


def _config(**adc):
    cfg = Config(device="cpu")
    cfg.crossbar.input_bits = 0  # no input quantization
    cfg.crossbar.input_bitslicing = False
    for key, value in adc.items():
        setattr(cfg.adc, key, value)
    return cfg


def test_fine_uniform_adc_reproduces_the_digital_layer():
    torch.manual_seed(0)
    linear = torch.nn.Linear(16, 8)
    x = torch.randn(4, 16)
    expected = linear(x)

    out = _analog_copy(linear, _config(kind="uniform", bits=16))(x)

    assert torch.allclose(out, expected, atol=1e-2 * expected.abs().max().item())


def test_coarse_adc_changes_the_output_and_hybrid_recovers_accuracy():
    torch.manual_seed(0)
    linear = torch.nn.Linear(64, 8)
    x = torch.randn(32, 64)
    expected = linear(x)

    def error(**adc):
        return (_analog_copy(linear, _config(**adc))(x) - expected).abs().mean().item()

    uniform = error(kind="uniform", bits=4)
    hybrid = error(kind="hybrid", bits=4, thresholds=[0.125])

    assert uniform > 0
    assert hybrid < uniform


@pytest.mark.parametrize(
    "crossbar",
    [
        {"weight_bits": 8},
        {"weight_bits": 8, "weight_slices": 2},
        {"weight_bits": 8, "weight_slices": 4, "input_bits": 8, "input_bitslicing": True},
        {"input_bits": 9, "input_bitslicing": True, "input_slice_bits": 2},
    ],
)
def test_weight_and_input_slicing_stay_close_to_digital(crossbar):
    torch.manual_seed(0)
    linear = torch.nn.Linear(16, 8)
    x = torch.randn(4, 16)
    expected = linear(x)

    cfg = _config(kind="uniform", bits=16)
    for key, value in crossbar.items():
        setattr(cfg.crossbar, key, value)
    out = _analog_copy(linear, cfg)(x)

    assert torch.allclose(out, expected, atol=5e-2 * expected.abs().max().item())
