"""Behavioural model of the hybrid (bucket-selected SAR) ADC, with closed-form estimates.

config.py    parameters and derived design (standard library only)
theory.py    closed-form error, ENOB, DNL/INL, wrong-bucket, clipping and cost (standard library only)
model.py     vectorised NumPy model: adc(v, cfg, rng) -> (code, value)
selfcheck.py Monte Carlo comparison of model.py with theory.py

See docs/adc_model.md.
"""

from .config import ADCModelConfig, Coarse, Comparator, Effects, Process, derive

__all__ = ["ADCModelConfig", "Coarse", "Comparator", "Effects", "Process", "derive"]
