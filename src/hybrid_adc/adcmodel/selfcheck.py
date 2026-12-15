"""Monte Carlo self-check: measure the behavioural model and compare with theory.py.

    python -m hybrid_adc.adcmodel.selfcheck [--quick] [--params] [--seed N]

Non-idealities are added one at a time (levels L0..L4). At each level the
per-bucket ENOB is measured over many chip instances and compared with the
closed-form estimate; DNL/INL, wrong-bucket rate, clipping and DAC energy are
checked at the level where they first appear. Tolerances are 3 standard
errors of the Monte Carlo estimate plus a small allowance for the
approximations in theory.py. Exit status 1 if any check fails.
"""

from __future__ import annotations

import argparse
import dataclasses
import math
import sys

import numpy as np

from . import theory
from .config import ADCModelConfig, Effects, derive, describe
from .model import convert, draw_instance, sar_convert

LEVELS = [
    ("L0 ideal: quantization and clipping", ()),
    ("L1 + kT/C and comparator noise", ("ktc_noise", "comparator_noise")),
    ("L2 + capacitor mismatch", ("cap_mismatch",)),
    ("L3 + comparator offset and reference (gain) error", ("comparator_offset", "reference_error")),
    ("L4 + coarse-decision noise and offset", ("coarse_noise", "coarse_offset")),
]


def with_effects(cfg: ADCModelConfig, names) -> ADCModelConfig:
    on = set(names)
    return dataclasses.replace(cfg, effects=Effects(**{f.name: f.name in on for f in dataclasses.fields(Effects)}))


class Report:
    def __init__(self):
        self.failed = 0

    def row(self, name, theory_value, mc_value, tol, fmt="{:.4g}"):
        ok = abs(mc_value - theory_value) <= tol
        self.failed += not ok
        print(
            f"  {name:<42} theory {fmt.format(theory_value):>11}  MC {fmt.format(mc_value):>11}"
            f"  |diff| {fmt.format(abs(mc_value - theory_value)):>9}  tol {fmt.format(tol):>9}  {'ok' if ok else 'FAIL'}"
        )


def check_enob(cfg, rng, report, n_inst, n_samp):
    d = derive(cfg)
    power = np.zeros((n_inst, len(d.buckets)))
    for i in range(n_inst):
        inst = draw_instance(cfg, rng, d)
        for b in d.buckets:
            v = rng.uniform(*b.region, n_samp)
            power[i, b.index] = np.mean((convert(v, cfg, rng, inst, d).value - v) ** 2)
    for b in d.buckets:
        est = theory.bucket_error(cfg, b.index, d)
        p_mc = power[:, b.index].mean()
        se_bits = power[:, b.index].std(ddof=1) / math.sqrt(n_inst) / p_mc / (2 * math.log(2))
        enob_mc = b.bits - 0.5 * math.log2(p_mc / (b.lsb**2 / 12))
        report.row(f"ENOB bucket {b.index} ({b.bits} b)", est["enob"], enob_mc, 3 * se_bits + 0.05, "{:.3f}")


def check_dnl_inl(cfg, rng, report, n_inst, hits=512):
    cfg = with_effects(cfg, ["cap_mismatch"])
    d = derive(cfg)
    for b in d.buckets:
        m = b.levels
        v = b.lo - b.lsb + (np.arange((m + 2) * hits) + 0.5) * b.lsb / hits
        c_dnl, c_inl = m // 2 - 1, m // 2  # code below the MSB transition; the MSB transition
        dnl_mid, inl_mid = [], []
        for _ in range(n_inst):
            code, _ = sar_convert(v, b.index, cfg, d, draw_instance(cfg, rng, d), rng)
            hist = np.bincount(code, minlength=m).astype(float)
            dnl = hist / hist[1 : m - 1].mean() - 1
            dnl_mid.append(dnl[c_dnl])
            inl_mid.append(dnl[1:c_inl].sum())
        sig_dnl, sig_inl = theory.dnl_inl_sigma(cfg, b.index, d)
        rel = 3 / math.sqrt(2 * (n_inst - 1)) + 0.05
        th, mc = sig_dnl[c_dnl - 1], float(np.std(dnl_mid, ddof=1))
        report.row(f"sigma DNL bucket {b.index}, code {c_dnl} (LSB)", th, mc, rel * th)
        th, mc = sig_inl[c_inl - 1], float(np.std(inl_mid, ddof=1))
        report.row(f"sigma INL bucket {b.index}, code {c_inl} (LSB)", th, mc, rel * th)


def check_wrong_bucket(cfg, rng, report, n_inst, n_samp, label=""):
    d = derive(cfg)
    est = theory.wrong_bucket(cfg, d)
    lo = np.array([b.lo for b in d.buckets])
    hi = np.array([b.hi for b in d.buckets])
    rates = np.zeros((n_inst, 2))
    for i in range(n_inst):
        inst = draw_instance(cfg, rng, d)
        v = rng.uniform(d.edges[0], d.edges[-1], n_samp)
        got = convert(v, cfg, rng, inst, d).bucket
        wrong = got != np.searchsorted(np.asarray(d.edges[1:-1]), v, side="right")
        clipped = wrong & ((v < lo[got]) | (v > hi[got]))
        rates[i] = wrong.mean(), clipped.mean()
    floor = 3 / (n_inst * n_samp)
    for col, key in enumerate(("wrong", "uncovered")):
        se = rates[:, col].std(ddof=1) / math.sqrt(n_inst)
        report.row(f"P({key} bucket){label}", est[key], rates[:, col].mean(), 3 * se + floor + 0.05 * est[key])


def check_clipping(cfg, rng, report, n_samp):
    d = derive(cfg)
    sigma_in = 0.6 * max(abs(d.edges[0]), abs(d.edges[-1]))
    v = rng.normal(0.0, sigma_in, n_samp)
    out = convert(v, cfg, rng, draw_instance(cfg, rng, d), d)
    outside = (v < d.buckets[0].lo) | (v > d.buckets[-1].hi)
    sq = np.where(outside, (out.value - v) ** 2, 0.0)
    th = theory.clipping_power(cfg, sigma_in, d)
    report.row(f"clipping MSE, input sigma {sigma_in:.2f} V (V^2)", th, sq.mean(), 3 * sq.std() / math.sqrt(n_samp) + 0.01 * th)


def check_energy(cfg, rng, report, n_samp):
    d = derive(cfg)
    inst = draw_instance(cfg, rng, d)
    for b in d.buckets:
        v = rng.uniform(b.lo, b.hi, n_samp)
        _, e = sar_convert(v, b.index, cfg, d, inst, rng, energy=True)
        th = theory.dac_energy(cfg, b.index, d)
        report.row(f"DAC energy bucket {b.index} (fJ)", th * 1e15, e.mean() * 1e15, (3 * e.std() / math.sqrt(n_samp) + 0.005 * th) * 1e15)


def print_design(cfg):
    print("Derived design")
    for name, value, formula in describe(cfg):
        print(f"  {name:<46} {value:<36} {formula}")
    c = theory.cost(cfg)
    e, a, t = c["energy"], c["area"], c["latency"]
    print("Cost per conversion (uniform input over the full range)")
    print(f"  energy  {e['total'] * 1e15:8.1f} fJ = sampling {e['sampling'] * 1e15:.1f} + coarse {e['coarse'] * 1e15:.1f}"
          f" + SAR {e['sar_mean'] * 1e15:.1f}  (per bucket: {', '.join(f'{x * 1e15:.1f}' for x in e['sar_per_bucket'])} fJ)")
    print(f"  area    {a['total'] * 1e12:8.0f} um^2 = CDACs {a['sar_cdac'] * 1e12:.0f} + coarse caps {a['coarse_caps'] * 1e12:.0f}"
          f" + comparators {a['comparators'] * 1e12:.0f} + logic {a['logic'] * 1e12:.0f}")
    print(f"  latency {t['worst'] * 1e9:8.2f} ns worst, {t['mean'] * 1e9:.2f} ns mean = sampling {t['sampling'] * 1e9:.2f}"
          f" + coarse {t['coarse'] * 1e9:.2f} + N_k x cycle ({', '.join(f'{x * 1e12:.0f}' for x in t['sar_cycle'])} ps)")
    print()


def run(cfg: ADCModelConfig, quick: bool = False, seed: int = 0, params: bool = False) -> int:
    rng = np.random.default_rng(seed)
    n_inst, n_samp = (100, 2000) if quick else (400, 5000)
    report = Report()
    if params:
        print_design(cfg)
    names: list[str] = []
    for title, added in LEVELS:
        names += added
        level = with_effects(cfg, names)
        print(title)
        check_enob(level, rng, report, n_inst, n_samp)
        if not added:
            check_clipping(level, rng, report, 50 * n_samp)
            check_energy(level, rng, report, 20 * n_samp)
        if "cap_mismatch" in added:
            check_dnl_inl(level, rng, report, n_inst)
        if "coarse_noise" in added:
            check_wrong_bucket(level, rng, report, n_inst, n_samp)
            no_overlap = dataclasses.replace(level, overlap=0.0)
            print("L4 again with no overlap between SAR ranges")
            check_enob(no_overlap, rng, report, n_inst, n_samp)
            check_wrong_bucket(no_overlap, rng, report, n_inst, n_samp, ", no overlap")
    print(f"\n{report.failed} check(s) failed" if report.failed else "\nall checks passed")
    return 1 if report.failed else 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--quick", action="store_true", help="fewer Monte Carlo samples")
    parser.add_argument("--params", action="store_true", help="print the derived design and its cost first")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    return run(ADCModelConfig(), quick=args.quick, seed=args.seed, params=args.params)


if __name__ == "__main__":
    sys.exit(main())
