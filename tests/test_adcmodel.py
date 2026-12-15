import math

import numpy as np
import pytest

from hybrid_adc.adcmodel import ADCModelConfig, Coarse, Effects, Process, derive, theory
from hybrid_adc.adcmodel.model import adc, convert, draw_instance, ideal_coarse, sar_convert
from hybrid_adc.adcmodel.selfcheck import run

LAYOUTS = [
    {},  # default: three buckets, fine one around zero
    {"edges": [0.0, 0.1, 1.0], "bits": [5, 7], "process": Process(differential=False)},  # two SARs, unsigned
    {"edges": [-1.0, -0.3, 0.0, 0.05, 1.0], "bits": [4, 6, 8, 5], "coarse": Coarse(kind="sar", bits=None)},
]


def ideal(**kwargs) -> ADCModelConfig:
    kwargs.setdefault("coarse", Coarse(bits=None))
    return ADCModelConfig(effects=Effects.ideal(), **kwargs)


@pytest.mark.parametrize("layout", LAYOUTS)
def test_ideal_error_is_at_most_half_an_lsb_in_every_bucket(layout):
    cfg = ideal(**layout)
    d = derive(cfg)
    for b in d.buckets:
        v = np.linspace(*b.region, 20001)
        # Strict > routes each internal threshold to the lower bucket.
        if b.index > 0:
            v = v[1:]
        out = convert(v, cfg, np.random.default_rng(0))
        assert np.all(out.bucket == b.index)
        assert np.abs(out.value - v).max() <= b.lsb / 2 + 1e-12


@pytest.mark.parametrize("layout", LAYOUTS)
def test_sar_ranges_cover_their_regions_and_codes_are_global(layout):
    cfg = ideal(**layout)
    d = derive(cfg)
    for b in d.buckets:
        assert b.lo <= b.region[0] + 1e-12 and b.hi >= b.region[1] - 1e-12
        assert b.lo == pytest.approx((b.origin + b.n_off) * b.lsb)
    out = convert(np.linspace(d.edges[0], d.edges[-1], 5001), cfg, np.random.default_rng(0))
    assert np.array_equal(out.code - np.array(d.code_offsets)[out.bucket], out.sar_code)
    assert out.code.max() < sum(b.levels for b in d.buckets)


def test_out_of_range_inputs_clip_to_the_end_codes():
    cfg = ideal()
    d = derive(cfg)
    _, value = adc(np.array([-5.0, 5.0]), cfg, np.random.default_rng(0))
    first, last = d.buckets[0], d.buckets[-1]
    np.testing.assert_allclose(value, [first.lo + first.lsb / 2, last.hi - last.lsb / 2])


def test_output_keeps_the_input_shape_and_one_instance_is_repeatable():
    cfg = ADCModelConfig(effects=Effects(ktc_noise=False, comparator_noise=False, coarse_noise=False))
    rng = np.random.default_rng(1)
    inst = draw_instance(cfg, rng)
    v = rng.uniform(-0.5, 0.5, (4, 50))
    a = convert(v, cfg, rng, inst)
    b = convert(v, cfg, rng, inst)
    assert a.value.shape == (4, 50)
    np.testing.assert_array_equal(a.code, b.code)


def test_blocks_can_be_swapped():
    cfg = ADCModelConfig()  # noisy coarse stage
    d = derive(cfg)
    v = np.random.default_rng(2).uniform(d.edges[0], d.edges[-1], 20000)
    out = convert(v, cfg, np.random.default_rng(3), coarse=ideal_coarse)
    assert np.array_equal(out.bucket, np.searchsorted(np.asarray(d.edges[1:-1]), v, side="right"))


def test_ideal_single_bucket_theory_gives_n_bits():
    cfg = ideal(edges=[0.0, 1.0], bits=7, process=Process(differential=False))
    assert theory.bucket_error(cfg, 0)["enob"] == pytest.approx(7.0)


@pytest.mark.parametrize("bits", [4, 6, 10])
def test_dac_energy_matches_the_conventional_switching_formula(bits):
    cfg = ideal(edges=[-1.0, 1.0], bits=bits, parasitic_ratio=0.0)  # differential, no offset cap
    b = derive(cfg).buckets[0]
    assert b.n_off == 0
    known = sum(2 ** (bits + 1 - 2 * i) * (2**i - 1) for i in range(1, bits + 1))
    assert theory.dac_energy(cfg, 0) / (cfg.unit_cap * b.vref**2) == pytest.approx(known)


def test_simulated_dac_energy_matches_the_closed_form():
    cfg = ideal()
    d = derive(cfg)
    rng = np.random.default_rng(4)
    inst = draw_instance(cfg, rng, d)
    for b in d.buckets:
        _, e = sar_convert(rng.uniform(b.lo, b.hi, 200000), b.index, cfg, d, inst, rng, energy=True)
        assert e.mean() == pytest.approx(theory.dac_energy(cfg, b.index, d), rel=0.01)


def test_wrong_bucket_probability_is_one_half_at_an_unbiased_edge():
    cfg = ADCModelConfig()
    assert theory.wrong_probability(cfg, 0, 0.0) == pytest.approx(0.5)
    assert theory.wrong_probability(cfg, 0, 0.1) < 1e-6


def test_cost_is_positive_and_grows_with_bits():
    small, large = theory.cost(ADCModelConfig(bits=5)), theory.cost(ADCModelConfig(bits=8))
    for key in ("energy", "area"):
        assert 0 < small[key]["total"] < large[key]["total"]
    assert 0 < small["latency"]["worst"] < large["latency"]["worst"]


def test_selfcheck_passes():
    assert run(ADCModelConfig(), quick=True, seed=0) == 0
