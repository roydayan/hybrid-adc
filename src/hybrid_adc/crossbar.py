"""Glue between this repo's config and CrossSim.

``build_params`` turns a ``Config`` into the ``CrossSimParameters`` that
describe one crossbar layer. ``register_adc`` exposes an ADC from ``adc.py``
to CrossSim under a model name.
"""

import dataclasses
import hashlib

from simulator import CrossSimParameters
from simulator.backend import ComputeBackend
from simulator.circuits.adc.iadc import IADC

from hybrid_adc.adc import build_adc

# CrossSim looks ADC models up by class name among the subclasses of IADC, and
# its ADC parameters cannot carry extra fields. So each ADC config gets its
# own subclass with the config attached. This dict keeps those classes alive.
_adapters = {}


class CrossSimADC(IADC):
    """Runs an ADC from ``adc.py`` at the output of a CrossSim array."""

    cfg = None  # ADCConfig, set on the generated subclass
    adc = None  # ADC built from cfg

    def set_limits(self, matrix):
        """Set the full-scale range, and draw one offset per physical ADC."""
        super().set_limits(matrix)  # worst-case range for this array size
        self.min = float(self.min) * self.cfg.range_scale
        self.max = float(self.max) * self.cfg.range_scale
        self.range = self.max - self.min

        self.offsets = None
        if self.cfg.offset_sigma > 0:
            xp = ComputeBackend()
            n_columns = matrix.shape[0]  # CrossSim reads one output per matrix row
            group = self.cfg.columns_per_adc
            sigma = self.cfg.offset_sigma * max(abs(self.min), abs(self.max))
            per_adc = xp.random.normal(0.0, sigma, -(-n_columns // group))
            self.offsets = xp.repeat(per_adc, group)[:n_columns].astype(xp.float32)

    def convert(self, vector):
        """Convert column outputs, shaped (columns,) or (columns, batch)."""
        if self.offsets is not None:
            vector = vector + (self.offsets if vector.ndim == 1 else self.offsets[:, None])
        return self.adc.convert(vector, self.min, self.max)


def register_adc(adc_cfg) -> str:
    """Make ``adc_cfg`` available to CrossSim and return its model name."""
    name = "HybridAdc_" + hashlib.sha1(repr(adc_cfg).encode()).hexdigest()[:10]
    if name not in _adapters:
        cfg = dataclasses.replace(adc_cfg)  # private copy: later edits must not leak in
        _adapters[name] = type(name, (CrossSimADC,), {"cfg": cfg, "adc": build_adc(cfg)})
    return name


def build_params(cfg) -> CrossSimParameters:
    """CrossSim parameters for one analog layer, from a ``Config``."""
    xbar, adc = cfg.crossbar, cfg.adc
    params = CrossSimParameters()

    use_gpu = cfg.device.startswith("cuda")
    params.simulation.useGPU = use_gpu
    if use_gpu and ":" in cfg.device:
        params.simulation.gpu_id = int(cfg.device.split(":")[1])

    # Array: differential pairs, outputs subtracted in analog.
    # Weights: quantized to weight_bits, optionally split over several arrays.
    if xbar.weight_slices > 1:
        if xbar.weight_bits < 2:
            raise ValueError("weight_slices > 1 needs crossbar.weight_bits >= 2")
        params.core.style = "BITSLICED"
        params.core.bit_sliced.style = "BALANCED"
        params.core.bit_sliced.num_slices = xbar.weight_slices
    else:
        params.core.style = "BALANCED"
    if xbar.weight_bits > 0:
        params.core.weight_bits = xbar.weight_bits
        # Bits per cell; the sign is carried by the differential pair.
        params.xbar.device.cell_bits = -(-(xbar.weight_bits - 1) // xbar.weight_slices)
    params.core.rows_max = xbar.max_rows
    params.core.cols_max = xbar.max_cols

    # Inputs: signed, quantized by the DAC, range taken from each batch.
    params.core.mapping.inputs.mvm.min = None
    params.core.mapping.inputs.mvm.max = None
    params.core.mapping.inputs.mvm.percentile = xbar.input_percentile
    params.xbar.dac.mvm.model = "SignMagnitudeDAC"
    params.xbar.dac.mvm.signed = True
    params.xbar.dac.mvm.bits = xbar.input_bits
    params.xbar.dac.mvm.input_bitslicing = xbar.input_bitslicing
    params.xbar.dac.mvm.slice_size = xbar.input_slice_bits

    # ADC: with input bit slicing it converts the partial sum of every input slice.
    # Set the model first: CrossSim rebuilds the ADC parameters when it changes.
    params.xbar.adc.mvm.model = register_adc(adc)
    params.xbar.adc.mvm.bits = build_adc(adc).bits
    params.xbar.adc.mvm.adc_per_ibit = xbar.input_bitslicing
    params.xbar.adc.mvm.adc_range_option = "MAX"

    return params
