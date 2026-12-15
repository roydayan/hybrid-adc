"""ADC transfer functions, independent of any simulator.

An ADC here maps an array of analog values to the values its output codes
stand for. The code uses only array methods and arithmetic, so it runs
unchanged on NumPy, CuPy and PyTorch arrays.

To add an ADC: write a class with a ``bits`` attribute and a
``convert(x, lo, hi)`` method, then add it to ``build_adc``.
"""

from __future__ import annotations


def uniform_quantize(x, lo: float, hi: float, bits: int):
    """Round ``x`` to the nearest level of an ideal ADC spanning [lo, hi].

    A range symmetric about zero gets 2**bits - 1 levels so that zero is a
    code (as in CrossSim's SignMagnitudeADC). Any other range gets 2**bits
    levels (as in CrossSim's QuantizerADC).
    """
    levels = 2**bits - 1 if lo == -hi else 2**bits
    if levels < 2:
        raise ValueError(f"{bits} bit(s) leave fewer than two levels on [{lo}, {hi}]")
    scale = (levels - 1) / (hi - lo)
    return ((x.clip(lo, hi) - lo) * scale).round() / scale + lo


class UniformADC:
    """Ideal ADC with equally spaced levels over the full range."""

    def __init__(self, bits: int):
        self.bits = int(bits)

    def convert(self, x, lo: float, hi: float):
        return uniform_quantize(x, lo, hi, self.bits)


class HybridADC:
    """Range-selecting ADC: comparators pick which SAR ADC converts a value.

    The magnitude of the input is compared with the bucket thresholds. The
    bucket it falls in decides which SAR ADC, and so which reference voltage,
    converts it. Each SAR is modelled as an ideal uniform quantizer over
    [-v_ref, v_ref] for a signed range, or [0, v_ref] for an unsigned one.

    Args:
        bits: Resolution of every SAR, or a list with one entry per bucket.
        thresholds: Bucket boundaries on |x|, ascending, as fractions of the
            full-scale range. N thresholds make N + 1 buckets.
        v_refs: Reference of the SAR used in each bucket, as fractions of
            full scale. Defaults to each bucket's upper boundary.
    """

    def __init__(self, bits, thresholds, v_refs=None):
        self.thresholds = [float(t) for t in thresholds]
        n_buckets = len(self.thresholds) + 1
        self.v_refs = [float(v) for v in (v_refs or self.thresholds + [1.0])]
        self.sar_bits = [int(b) for b in bits] if isinstance(bits, (list, tuple)) else [int(bits)] * n_buckets
        self.bits = max(self.sar_bits)

        if self.thresholds != sorted(self.thresholds) or not all(0 < t < 1 for t in self.thresholds):
            raise ValueError(f"thresholds must be ascending and inside (0, 1): {self.thresholds}")
        if len(self.v_refs) != n_buckets or len(self.sar_bits) != n_buckets:
            raise ValueError(f"{n_buckets} buckets need {n_buckets} v_refs and bits entries")

    def convert(self, x, lo: float, hi: float):
        full_scale = max(abs(lo), abs(hi))
        x = x.clip(lo, hi)
        magnitude = abs(x)
        edges = [0.0] + [t * full_scale for t in self.thresholds] + [float("inf")]

        out = x * 0
        for k, (v_ref, bits) in enumerate(zip(self.v_refs, self.sar_bits)):
            in_bucket = (magnitude >= edges[k]) & (magnitude < edges[k + 1])
            sar_hi = v_ref * full_scale
            sar_lo = -sar_hi if lo < 0 else 0.0
            out = out + in_bucket * uniform_quantize(x, sar_lo, sar_hi, bits)
        return out


def build_adc(cfg):
    """Create the ADC described by an ``ADCConfig``."""
    if cfg.kind == "uniform":
        return UniformADC(cfg.bits)
    if cfg.kind == "hybrid":
        return HybridADC(cfg.bits, cfg.thresholds, cfg.v_refs)
    raise ValueError(f"Unknown ADC kind '{cfg.kind}'. Choose 'uniform' or 'hybrid'.")
