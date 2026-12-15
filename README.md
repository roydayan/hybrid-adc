# hybrid-adc

Measures how the ADC at the output of an analog crossbar affects the inference
accuracy of HuggingFace models. Crossbars are simulated with
[CrossSim](https://github.com/sandialabs/cross-sim) 3.2.1; the ADCs are defined here.

Developed locally and synced to the compute server (`asic2-gpus`,
`~/projects/scratch/hybrid-adc`) through this remote.

## Status

First minimal version. The ADC maths and config loading were checked locally;
nothing that needs PyTorch or CrossSim has been run yet. `tests/test_crosssim.py`
is the first thing to run once an environment exists. The circuit-level model in `adcmodel/` and its tests have not been run
either (no NumPy or pytest locally).

## Install and run

```
pip install -e ".[dev]"        # add ",gpu" for CuPy; CrossSim needs it on GPU
pytest
python -m hybrid_adc configs/opt125m_hybrid.yaml
python -m hybrid_adc configs/opt125m_hybrid.yaml model.name=facebook/opt-1.3b adc.bits=5 device=cuda:1
```

A run evaluates the digital model, converts its `nn.Linear` layers to analog,
evaluates again, prints both results and appends them to `outputs/results.jsonl`.
Any config value can be overridden on the command line as `section.key=value`.

## What is modelled

- **Crossbar**: differential (balanced) arrays, signed inputs through a DAC of
  `crossbar.input_bits`. With `crossbar.input_bitslicing` each slice of
  `crossbar.input_slice_bits` input bits is a separate MVM, and the ADC converts
  every partial sum.
- **Weights**: quantized to `crossbar.weight_bits` (0 keeps full precision). With
  `crossbar.weight_slices > 1` each weight is split over that many arrays, each
  with its own ADC, and the results are shifted and added digitally.
- **Uniform ADC** (`adc.kind: uniform`): equally spaced levels over the full range.
- **Hybrid ADC** (`adc.kind: hybrid`): the magnitude of the partial sum is compared
  with `adc.thresholds` to pick a bucket; each bucket has its own SAR ADC with
  reference `adc.v_refs[k]` and `adc.bits` of resolution. Thresholds and references
  are fractions of the full-scale range.
- **Full-scale range**: the worst-case column output for the array size, times
  `adc.range_scale`. This is a fixed placeholder until per-layer calibration exists.
- **ADC sharing**: `adc.columns_per_adc` columns share one ADC. Sharing only changes
  accuracy through per-ADC errors, so it takes effect with `adc.offset_sigma > 0`:
  each ADC then has one random input offset, common to the columns it serves.

Everything else in CrossSim (device errors, read noise, parasitics) is at its
ideal default.

## Layout

| File | Role |
|---|---|
| `src/hybrid_adc/adc.py` | ADC transfer functions; no simulator dependency |
| `src/hybrid_adc/config.py` | Config dataclasses and YAML loading |
| `src/hybrid_adc/crossbar.py` | Config to CrossSim parameters; ADC adapter |
| `src/hybrid_adc/models.py` | Model loading; `nn.Linear` to analog conversion |
| `src/hybrid_adc/tasks.py` | Evaluation tasks (perplexity so far) |
| `src/hybrid_adc/run.py` | Command line entry point |
| `src/hybrid_adc/adcmodel/` | Circuit-level behavioural model of the hybrid ADC, with closed-form estimates and cost ([docs/adc_model.md](docs/adc_model.md)) |
| `configs/` | Example run configs: `opt125m_uniform.yaml`, `opt125m_hybrid.yaml` |
| `tests/` | `test_adc.py`, `test_config.py` (no simulator needed); `test_adcmodel.py` (circuit model, NumPy only); `test_crosssim.py` (needs PyTorch and CrossSim) |
| `docs/adc_model.md` | Derivations and parameters of the circuit-level ADC model |
| `pyproject.toml` | Package metadata, pinned CrossSim dependency, `gpu`/`dev` extras |

## Circuit-level ADC model

`hybrid_adc.adcmodel` models the hybrid ADC as circuits: coarse comparators, then
per-bucket charge-redistribution SARs with offset capacitors. It includes kT/C,
comparator noise and offset, capacitor mismatch, gain error, wrong-bucket decisions
and clipping, plus closed-form ENOB, DNL/INL, energy, area and latency.
`python -m hybrid_adc.adcmodel.selfcheck --params` compares its Monte Carlo
results with the closed forms. It is not yet wired into the crossbar runs; see
[docs/adc_model.md](docs/adc_model.md).

## Extending

- **New ADC**: a class in `adc.py` with `bits` and `convert(x, lo, hi)`, plus a line in `build_adc`.
- **New task**: a function in `tasks.py` returning a dict of metrics, plus an entry in `TASKS`.
- **New model**: set `model.name`. Layers are chosen with the `model.include` and
  `model.exclude` regexes. Only exact `nn.Linear` layers are converted, so GPT-2
  (which uses `Conv1D`) is not supported yet.

## Next steps

One at a time, each small:

1. Bring up the environment on the server, run the tests and the two example configs, record throughput.
2. Calibrate the ADC range per layer from data (replaces `range_scale`).
3. Calibrate fixed input ranges per layer (replaces per-batch scaling).
4. Add a classification task and GPT-2 support.
5. Sweep over configs, one process per GPU.
6. Turn on analog effects: programming error, read noise, drift, parasitics.
7. SAR non-idealities: bucket-comparator offset, capacitor mismatch.
8. Memory and speed work for models of a few billion parameters.
