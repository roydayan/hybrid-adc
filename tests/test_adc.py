import numpy as np
import pytest

from hybrid_adc.adc import HybridADC, UniformADC


def test_uniform_signed_range_keeps_zero_as_a_code():
    out = UniformADC(3).convert(np.linspace(-1, 1, 10001), -1.0, 1.0)
    assert len(np.unique(out)) == 7
    assert 0.0 in out


def test_uniform_unsigned_range_uses_every_code():
    out = UniformADC(3).convert(np.linspace(0, 1, 10001), 0.0, 1.0)
    assert len(np.unique(out)) == 8


def test_uniform_error_is_at_most_half_a_step():
    x = np.linspace(0, 1, 10001)
    out = UniformADC(4).convert(x, 0.0, 1.0)
    assert np.abs(out - x).max() <= 0.5 / 15 + 1e-12


def test_uniform_clips_out_of_range_values():
    out = UniformADC(4).convert(np.array([-5.0, 5.0]), -1.0, 1.0)
    assert out.tolist() == [-1.0, 1.0]


def test_hybrid_is_finer_below_the_threshold():
    adc = HybridADC(bits=4, thresholds=[0.125])
    small = np.linspace(-0.12, 0.12, 2001)
    large = np.linspace(0.13, 1.0, 2001)
    fine_step = 2 * 0.125 / 14
    coarse_step = 2 * 1.0 / 14
    assert np.abs(adc.convert(small, -1.0, 1.0) - small).max() <= fine_step / 2 + 1e-12
    assert np.abs(adc.convert(large, -1.0, 1.0) - large).max() <= coarse_step / 2 + 1e-12
    # The coarse SAR alone could not reach the fine error.
    assert np.abs(UniformADC(4).convert(small, -1.0, 1.0) - small).max() > fine_step / 2


def test_hybrid_scales_with_the_full_scale_range():
    adc = HybridADC(bits=4, thresholds=[0.125])
    x = np.linspace(-1, 1, 501)
    np.testing.assert_allclose(adc.convert(8 * x, -8.0, 8.0), 8 * adc.convert(x, -1.0, 1.0))


def test_hybrid_with_equal_references_matches_uniform():
    x = np.linspace(-1, 1, 1001)
    hybrid = HybridADC(bits=5, thresholds=[0.3], v_refs=[1.0, 1.0])
    np.testing.assert_array_equal(hybrid.convert(x, -1.0, 1.0), UniformADC(5).convert(x, -1.0, 1.0))


def test_hybrid_unsigned_range():
    adc = HybridADC(bits=[3, 4], thresholds=[0.25])
    x = np.linspace(0, 1, 1001)
    out = adc.convert(x, 0.0, 1.0)
    assert out.min() == 0.0 and out.max() == 1.0
    assert np.abs(out - x)[x < 0.25].max() <= 0.25 / 7 / 2 + 1e-12


@pytest.mark.parametrize(
    "kwargs",
    [
        {"bits": 4, "thresholds": [0.5, 0.2]},
        {"bits": 4, "thresholds": [1.5]},
        {"bits": 4, "thresholds": [0.5], "v_refs": [1.0]},
        {"bits": [4], "thresholds": [0.5]},
    ],
)
def test_hybrid_rejects_inconsistent_settings(kwargs):
    with pytest.raises(ValueError):
        HybridADC(**kwargs)
