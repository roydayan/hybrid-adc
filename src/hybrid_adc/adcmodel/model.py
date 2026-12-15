"""Behavioural model of the hybrid ADC, vectorised over samples with NumPy.

Blocks, each a plain function that can be replaced through ``convert``:

    draw_instance   static errors of one chip (mismatch, offsets, reference errors)
    coarse_decide   picks the bucket (``ideal_coarse`` is the error-free version)
    sar_convert     one bucket's SAR, bit by bit
    reconstruct     (bucket, SAR code) -> global code and value

Each non-ideality is switched by ``cfg.effects``. docs/adc_model.md gives the equations.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .config import ADCModelConfig, Derived, derive


@dataclass
class Instance:
    """Static random errors of one ADC instance (one chip)."""

    caps: list  # per bucket: realised binary caps in unit caps, index 0 = LSB
    dummy: np.ndarray  # per bucket: realised dummy cap, unit caps
    offset_cap: np.ndarray  # per bucket: realised |C_off|, unit caps
    sar_offset: np.ndarray  # per bucket: input-referred comparator offset, V
    ref_gain: np.ndarray  # per bucket: 1 + eps, relative reference error
    coarse_offset: np.ndarray  # per threshold: comparator offset, V


def draw_instance(cfg: ADCModelConfig, rng: np.random.Generator, d: Derived | None = None) -> Instance:
    """Draw the static errors: C_i = 2^i C_u (1 + sigma_u / sqrt(2^i) z_i), offsets, eps."""
    d = d or derive(cfg)
    fx = cfg.effects
    caps, dummy, offset_cap = [], [], []
    for b in d.buckets:
        nominal = 2.0 ** np.arange(b.bits)
        n = abs(b.n_off)
        if fx.cap_mismatch:
            caps.append(nominal + b.sigma_u * np.sqrt(nominal) * rng.standard_normal(b.bits))
            dummy.append(1.0 + b.sigma_u * rng.standard_normal())
            offset_cap.append(n + b.sigma_u * math.sqrt(n) * rng.standard_normal())
        else:
            caps.append(nominal)
            dummy.append(1.0)
            offset_cap.append(float(n))
    n_buckets, n_thr = len(d.buckets), len(d.thresholds)
    sar_os = np.array([b.sigma_os for b in d.buckets]) if fx.comparator_offset else np.zeros(n_buckets)
    ref = cfg.reference_sigma if fx.reference_error else 0.0
    c_os = d.coarse_offset if fx.coarse_offset else 0.0
    shared = cfg.coarse.kind == "sar"  # one comparator makes every coarse decision
    coarse_draw = rng.standard_normal(1 if shared else n_thr) * c_os
    return Instance(
        caps=caps,
        dummy=np.array(dummy),
        offset_cap=np.array(offset_cap),
        sar_offset=sar_os * rng.standard_normal(n_buckets),
        ref_gain=1.0 + ref * rng.standard_normal(n_buckets),
        coarse_offset=np.broadcast_to(coarse_draw, (n_thr,)).copy(),
    )


def ideal_coarse(v, cfg, d, inst, rng):
    """Error-free bucket choice: the bucket whose region [e_k, e_k+1) holds v."""
    return np.searchsorted(np.asarray(d.edges[1:-1]), v, side="right")


def coarse_decide(v, cfg, d, inst, rng):
    """Bucket from comparisons v + n > t_j + os_j (n fresh per decision).

    flash: all K-1 comparators fire; the bucket is the number of ones (tolerates bubbles).
    sar: one comparator binary-searches the thresholds.
    """
    t = np.asarray(d.thresholds) + inst.coarse_offset
    sigma = d.coarse_noise if cfg.effects.coarse_noise else 0.0
    if cfg.coarse.kind == "flash":
        noise = sigma * rng.standard_normal((v.size, t.size)) if sigma else 0.0
        return ((v[:, None] + noise) > t).sum(axis=1)
    lo = np.zeros(v.shape, np.int64)
    hi = np.full(v.shape, t.size, np.int64)
    for _ in range(math.ceil(math.log2(t.size + 1))):
        mid = (lo + hi + 1) // 2
        noise = sigma * rng.standard_normal(v.shape) if sigma else 0.0
        above = v + noise > t[np.clip(mid - 1, 0, t.size - 1)]
        active = lo < hi
        lo = np.where(active & above, mid, lo)
        hi = np.where(active & ~above, mid - 1, hi)
    return lo


def sar_convert(v, k, cfg, d, inst, rng, energy: bool = False):
    """Convert v with bucket k's SAR. Returns (code, energy per sample in J, or None).

    Bit i is kept when v + n_kTC + os + n_cmp > V_ref (1 + eps) (origin + s C_off + sum of kept C + C_i) / C_arr,
    origin = -M/2 unit caps for a differential (mid-scale) CDAC, else 0.
    """
    b, fx = d.buckets[k], cfg.effects
    caps = inst.caps[k]
    c_arr = caps.sum() + inst.dummy[k]
    sign = 1.0 if b.n_off >= 0 else -1.0
    c_off = inst.offset_cap[k]
    vref = b.vref * inst.ref_gain[k]
    volts_per_unit = vref / c_arr

    vin = v + inst.sar_offset[k]
    if fx.ktc_noise:
        vin = vin + b.sigma_ktc * rng.standard_normal(v.shape)
    acc = np.zeros(v.shape)
    code = np.zeros(v.shape, np.int64)
    if energy:
        c_sum = c_arr + c_off + b.c_par / cfg.unit_cap
        p_on = c_off if sign > 0 else 0.0
        charge = np.full(v.shape, 0.0 if sign > 0 else c_off)  # precharge of a negative offset cap
        prev_net = float(b.origin)
    for step, i in enumerate(range(b.bits - 1, -1, -1)):
        net = b.origin + sign * c_off + acc + caps[i]
        if energy:
            new = caps[i] + (p_on if step == 0 else 0.0)
            charge += new - (p_on + acc + caps[i]) * (net - prev_net) / c_sum
            prev_net = net
        x = vin + b.sigma_cmp * rng.standard_normal(v.shape) if fx.comparator_noise else vin
        bit = x > net * volts_per_unit
        acc = np.where(bit, acc + caps[i], acc)
        code |= bit.astype(np.int64) << i
    if not energy:
        return code, None
    n_d = 2 if cfg.process.differential else 1
    return code, n_d * charge * cfg.unit_cap * vref**2


def reconstruct(bucket, sar_code, d):
    """Global code = first code of the bucket + SAR code; value = lo_k + (code + 1/2) LSB_k."""
    lo = np.array([b.lo for b in d.buckets])
    lsb = np.array([b.lsb for b in d.buckets])
    first = np.array(d.code_offsets)
    return first[bucket] + sar_code, lo[bucket] + (sar_code + 0.5) * lsb[bucket]


@dataclass
class Conversion:
    code: np.ndarray
    value: np.ndarray
    bucket: np.ndarray
    sar_code: np.ndarray


def convert(
    v,
    cfg: ADCModelConfig,
    rng: np.random.Generator,
    inst: Instance | None = None,
    d: Derived | None = None,
    coarse=coarse_decide,
    sar=sar_convert,
    recon=reconstruct,
) -> Conversion:
    """Run every block on v (any shape). Pass ``inst`` to keep one chip across calls."""
    d = d or derive(cfg)
    inst = inst if inst is not None else draw_instance(cfg, rng, d)
    v = np.asarray(v, dtype=float)
    flat = v.ravel()
    bucket = np.asarray(coarse(flat, cfg, d, inst, rng), dtype=np.int64)
    sar_code = np.zeros(flat.shape, np.int64)
    for k in range(len(d.buckets)):
        mask = bucket == k
        if mask.any():
            sar_code[mask], _ = sar(flat[mask], k, cfg, d, inst, rng)
    code, value = recon(bucket, sar_code, d)
    return Conversion(*(a.reshape(v.shape) for a in (code, value, bucket, sar_code)))


def adc(v, cfg: ADCModelConfig, rng: np.random.Generator, inst: Instance | None = None):
    """Convert v; returns (code, value). A new chip instance is drawn unless ``inst`` is given."""
    out = convert(v, cfg, rng, inst)
    return out.code, out.value
