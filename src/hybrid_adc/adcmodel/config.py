"""Parameters of the behavioural hybrid-ADC model, and the design derived from them.

Units are SI throughout: V, F, s, J, m, K. Every dataclass field is an
*assumed* input (docs/adc_model.md gives each value and the reason for it).
``derive`` computes the *derived* quantities from them, with the formula
next to each line. This module uses only the standard library, so the
closed-form estimates in ``theory.py`` run without NumPy.

Architecture (docs/adc_model.md, section 1): the input is sampled; a coarse
stage compares it with K-1 thresholds and picks one of K buckets; that
bucket's charge-redistribution SAR converts it over its own range
[lo_k, hi_k], whose start lo_k is set by an offset capacitor; the digital
back end turns (bucket, SAR code) into a value.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, fields

K_BOLTZMANN = 1.380649e-23  # J/K


@dataclass
class Process:
    """Technology and implementation data (generic 28 nm-class CMOS)."""

    temperature: float = 300.0  # K
    vdd: float = 0.9  # supply, V
    a_vt: float = 2.0e-9  # Pelgrom sigma(dV_T) of a transistor pair, V*m (2 mV*um)
    cap_match: float = 0.006  # sigma(dC/C) of one capacitor of size cap_match_ref
    cap_match_ref: float = 1e-15  # F
    cap_density: float = 2e-3  # MOM capacitance per area, F/m^2 (2 fF/um^2)
    layout_overhead: float = 2.0  # capacitor array area / bare capacitor area
    differential: bool = True  # two half-circuits: doubles kT/C power, CDAC area and DAC energy
    switch_resistance: float = 500.0  # CDAC bottom-plate switch plus reference, ohm
    input_resistance: float = 1e3  # input driver plus sampling switch, ohm
    logic_delay: float = 30e-12  # SAR logic per cycle, s
    logic_energy: float = 15e-15  # SAR logic per cycle, J
    logic_area: float = 12e-12  # SAR logic per bit, m^2


@dataclass
class Comparator:
    """Dynamic (StrongARM-type) comparator."""

    load_cap: float = 10e-15  # C_L at each integrating node, F
    overdrive: float = 0.1  # V_ov = 2 I_D / g_m of the input pair, V
    trip_voltage: float = 0.35  # integration ends after a drop of V_trip, V
    gamma: float = 1.0  # channel thermal-noise factor
    pair_area: float = 1e-12  # W*L of each input transistor, m^2
    bias_current: float = 50e-6  # I_D of each input transistor while integrating, A
    latch_tau: float = 10e-12  # regeneration time constant C/g_m of the latch, s
    energy_factor: float = 4.0  # nodes of C_L charged to V_DD per decision
    area: float = 25e-12  # m^2

    def noise_sigma(self, kT: float) -> float:
        """sigma_cmp = sqrt(2 kT gamma V_ov / (C_L V_trip)): integration-phase noise."""
        return math.sqrt(2 * kT * self.gamma * self.overdrive / (self.load_cap * self.trip_voltage))

    def offset_sigma(self, a_vt: float) -> float:
        """sigma_os = A_VT / sqrt(W L) (Pelgrom)."""
        return a_vt / math.sqrt(self.pair_area)

    def integration_time(self) -> float:
        """t_int = C_L V_trip / I_D."""
        return self.load_cap * self.trip_voltage / self.bias_current

    def preamp_gain(self) -> float:
        """G = g_m t_int / C_L = 2 V_trip / V_ov."""
        return 2 * self.trip_voltage / self.overdrive

    def decision_time(self, vdd: float, dv: float) -> float:
        """t_cmp = t_int + tau_L ln(V_DD / (G dv)) to resolve an input of dv."""
        return self.integration_time() + self.latch_tau * math.log(max(vdd / (self.preamp_gain() * dv), 1.0))

    def energy(self, vdd: float) -> float:
        """E_cmp = k_E C_L V_DD^2 per decision."""
        return self.energy_factor * self.load_cap * vdd**2


def _coarse_comparator() -> Comparator:
    return Comparator(load_cap=5e-15, pair_area=0.25e-12, area=15e-12)


@dataclass
class Coarse:
    """The stage that picks the bucket."""

    kind: str = "flash"  # "flash": K-1 comparators, one step; "sar": one comparator, binary search
    thresholds: list | None = None  # V, K-1 ascending values; default: the internal bucket edges
    bits: int | None = 5  # resolution of the threshold reference over the full range; None = exact
    sample_cap: float = 20e-15  # sampling capacitor of each coarse comparator, F
    comparator: Comparator = field(default_factory=_coarse_comparator)


@dataclass
class Effects:
    """Switches for each non-ideality; all False is the ideal ADC."""

    ktc_noise: bool = True
    comparator_noise: bool = True
    cap_mismatch: bool = True
    comparator_offset: bool = True
    reference_error: bool = True
    coarse_noise: bool = True
    coarse_offset: bool = True

    @classmethod
    def ideal(cls) -> "Effects":
        return cls(**{f.name: False for f in fields(cls)})


@dataclass
class ADCModelConfig:
    edges: list = field(default_factory=lambda: [-0.5, -0.0625, 0.0625, 0.5])  # V, K+1 ascending
    bits: int | list = 6  # SAR resolution, one value or one per bucket
    overlap: float | list | None = None  # V per internal edge; None: |mu_j| + overlap_sigmas * sigma_dec
    overlap_sigmas: float = 4.0
    sar_ranges: list | None = None  # explicit [(lo, hi), ...] per bucket; overrides edges + overlap
    unit_cap: float = 1e-15  # C_u, F
    parasitic_ratio: float = 0.1  # top-plate parasitic C_p / C_arr
    reference_sigma: float = 0.002  # sigma of each SAR's relative reference (gain) error
    sar_comparator: Comparator = field(default_factory=Comparator)
    coarse: Coarse = field(default_factory=Coarse)
    process: Process = field(default_factory=Process)
    effects: Effects = field(default_factory=Effects)


@dataclass(frozen=True)
class Bucket:
    index: int
    bits: int
    levels: int  # M = 2**bits
    region: tuple  # nominal input interval [e_k, e_k+1] that the coarse stage routes here
    lo: float  # SAR range start, = n_off * lsb
    hi: float  # SAR range end, = lo + M * lsb
    vref: float  # = hi - lo
    lsb: float
    origin: int  # where the bare CDAC range starts, in LSB: -M/2 (differential, mid-scale) or 0
    n_off: int  # signed size of the offset capacitor, in unit capacitors: lo / LSB - origin
    c_arr: float  # binary array plus dummy, = M C_u
    c_off: float
    c_par: float
    c_sum: float  # every capacitor on the comparator input node
    sigma_u: float  # relative sigma of one unit capacitor
    sigma_ktc: float  # input-referred sampling noise, V
    sigma_cmp: float  # input-referred comparator noise per decision, V
    sigma_os: float  # input-referred comparator offset, V


@dataclass(frozen=True)
class Derived:
    kT: float
    edges: tuple
    buckets: tuple
    thresholds: tuple  # realised nominal coarse thresholds t_j
    threshold_error: tuple  # mu_j = t_j - e_j (threshold-reference quantization)
    coarse_noise: float  # sigma_n,c per decision, V
    coarse_offset: float  # sigma_os,c, V
    overlap: tuple  # per internal edge: (covered distance below, covered distance above), V
    code_offsets: tuple  # first global code of each bucket


def _per_bucket(value, n: int, name: str) -> list:
    values = list(value) if isinstance(value, (list, tuple)) else [value] * n
    if len(values) != n:
        raise ValueError(f"{name} needs {n} entries, got {len(values)}")
    return values


def sar_grid(lo: float, hi: float, bits: int) -> tuple[int, float]:
    """Choose (n_lo, lsb) so that [n_lo lsb, (n_lo + M) lsb] covers [lo, hi].

    The offset capacitor is a whole number of unit capacitors, so the range
    start must lie on the LSB grid. lsb = (hi - lo) / M if lo already does;
    otherwise lsb = (hi - lo) / (M - 1) and n_lo = floor(lo / lsb), which
    costs at most one LSB of span.
    """
    levels = 2**bits
    lsb = (hi - lo) / levels
    n = lo / lsb
    if abs(n - round(n)) < 1e-9:
        return round(n), lsb
    lsb = (hi - lo) / (levels - 1)
    return math.floor(lo / lsb + 1e-12), lsb


def derive(cfg: ADCModelConfig) -> Derived:
    proc = cfg.process
    kT = K_BOLTZMANN * proc.temperature
    n_d = 2 if proc.differential else 1
    edges = tuple(float(e) for e in cfg.edges)
    n_buckets = len(edges) - 1
    if n_buckets < 1 or any(b <= a for a, b in zip(edges, edges[1:])):
        raise ValueError(f"edges must be ascending with at least two entries: {edges}")
    bits = [int(b) for b in _per_bucket(cfg.bits, n_buckets, "bits")]
    if min(bits) < 2:
        raise ValueError("every SAR needs at least 2 bits")
    if cfg.coarse.kind not in ("flash", "sar"):
        raise ValueError(f"coarse.kind must be 'flash' or 'sar', not {cfg.coarse.kind!r}")

    # Coarse thresholds, quantized to the threshold reference: t_j = e_0 + round((t - e_0)/LSB_c) LSB_c.
    targets = list(cfg.coarse.thresholds) if cfg.coarse.thresholds is not None else list(edges[1:-1])
    if len(targets) != n_buckets - 1 or targets != sorted(targets):
        raise ValueError(f"coarse.thresholds needs {n_buckets - 1} ascending values")
    if cfg.coarse.bits:
        lsb_c = (edges[-1] - edges[0]) / 2**cfg.coarse.bits
        thresholds = [edges[0] + round((t - edges[0]) / lsb_c) * lsb_c for t in targets]
    else:
        thresholds = [float(t) for t in targets]
    mu = [t - e for t, e in zip(thresholds, edges[1:-1])]

    # Coarse decision noise and offset: sigma_n,c^2 = n_d kT / C_s + sigma_cmp,c^2; sigma_os,c by Pelgrom.
    comp_c = cfg.coarse.comparator
    coarse_noise = math.sqrt(n_d * kT / cfg.coarse.sample_cap + comp_c.noise_sigma(kT) ** 2)
    coarse_offset = comp_c.offset_sigma(proc.a_vt)
    sigma_dec = math.hypot(coarse_noise, coarse_offset)

    # SAR ranges: bucket edges widened by the overlap m_j = |mu_j| + z sigma_dec at each internal edge.
    if cfg.sar_ranges is not None:
        targets_lohi = [(float(lo), float(hi)) for lo, hi in _per_bucket(cfg.sar_ranges, n_buckets, "sar_ranges")]
    else:
        if cfg.overlap is None:
            margins = [abs(m) + cfg.overlap_sigmas * sigma_dec for m in mu]
        else:
            margins = [float(m) for m in _per_bucket(cfg.overlap, n_buckets - 1, "overlap")]
        margins = [0.0] + margins + [0.0]
        targets_lohi = [(edges[k] - margins[k], edges[k + 1] + margins[k + 1]) for k in range(n_buckets)]

    sigma_u = proc.cap_match * math.sqrt(proc.cap_match_ref / cfg.unit_cap)  # Pelgrom for capacitors
    v_cmp_noise = cfg.sar_comparator.noise_sigma(kT)
    v_cmp_offset = cfg.sar_comparator.offset_sigma(proc.a_vt)
    buckets, code_offsets, first = [], [], 0
    for k, ((lo_t, hi_t), n_bits) in enumerate(zip(targets_lohi, bits)):
        if hi_t <= lo_t:
            raise ValueError(f"bucket {k}: SAR range [{lo_t}, {hi_t}] is empty")
        levels = 2**n_bits
        n_lo, lsb = sar_grid(lo_t, hi_t, n_bits)
        origin = -levels // 2 if proc.differential else 0
        n_off = n_lo - origin
        c_arr = levels * cfg.unit_cap  # binary caps 2^i C_u plus one dummy C_u
        c_off = abs(n_off) * cfg.unit_cap
        c_par = cfg.parasitic_ratio * c_arr
        c_sum = c_arr + c_off + c_par
        attenuation = c_sum / c_arr  # the comparator sees inputs scaled by C_arr / C_sum
        buckets.append(
            Bucket(
                index=k,
                bits=n_bits,
                levels=levels,
                region=(edges[k], edges[k + 1]),
                lo=n_lo * lsb,
                hi=(n_lo + levels) * lsb,
                vref=levels * lsb,
                lsb=lsb,
                origin=origin,
                n_off=n_off,
                c_arr=c_arr,
                c_off=c_off,
                c_par=c_par,
                c_sum=c_sum,
                sigma_u=sigma_u,
                sigma_ktc=math.sqrt(n_d * kT * c_sum) / c_arr,  # sigma^2 = n_d kT C_sum / C_arr^2
                sigma_cmp=v_cmp_noise * attenuation,
                sigma_os=v_cmp_offset * attenuation,
            )
        )
        code_offsets.append(first)
        first += levels

    overlap = tuple(
        (edges[j] - buckets[j].lo, buckets[j - 1].hi - edges[j]) for j in range(1, n_buckets)
    )
    return Derived(
        kT=kT,
        edges=edges,
        buckets=tuple(buckets),
        thresholds=tuple(thresholds),
        threshold_error=tuple(mu),
        coarse_noise=coarse_noise,
        coarse_offset=coarse_offset,
        overlap=overlap,
        code_offsets=tuple(code_offsets),
    )


def describe(cfg: ADCModelConfig) -> list[tuple[str, str, str]]:
    """Rows (quantity, value, formula) of the derived design, for printing."""
    d = derive(cfg)
    proc, cmp_s, cmp_c = cfg.process, cfg.sar_comparator, cfg.coarse.comparator
    mv = lambda v: f"{v * 1e3:.3f} mV"  # noqa: E731
    rows = [
        ("kT", f"{d.kT:.3e} J", "k_B T"),
        ("SAR comparator noise (at comparator)", mv(cmp_s.noise_sigma(d.kT)), "sqrt(2 kT gamma V_ov / (C_L V_trip))"),
        ("SAR comparator offset (at comparator)", mv(cmp_s.offset_sigma(proc.a_vt)), "A_VT / sqrt(W L)"),
        ("coarse decision noise sigma_n,c", mv(d.coarse_noise), "sqrt(n_d kT / C_s + sigma_cmp,c^2)"),
        ("coarse decision offset sigma_os,c", mv(d.coarse_offset), "A_VT / sqrt(W L)"),
        ("coarse thresholds t_j", ", ".join(mv(t) for t in d.thresholds), "e_0 + round((e_j - e_0)/LSB_c) LSB_c"),
        ("threshold error mu_j", ", ".join(mv(m) for m in d.threshold_error), "t_j - e_j"),
        (
            "covered distance below/above each edge",
            ", ".join(f"{mv(a)}/{mv(b)}" for a, b in d.overlap),
            "e_j - lo_j ; hi_(j-1) - e_j",
        ),
        ("unit-cap mismatch sigma_u", f"{d.buckets[0].sigma_u:.4f}", "sigma_ref sqrt(C_ref / C_u)"),
        ("SAR comparator time constant", f"{cmp_s.integration_time() * 1e12:.1f} ps", "t_int = C_L V_trip / I_D"),
    ]
    for b in d.buckets:
        rows += [
            (f"bucket {b.index}: SAR range", f"[{mv(b.lo)}, {mv(b.hi)}]", "[n_lo LSB, (n_lo + M) LSB], see sar_grid"),
            (f"bucket {b.index}: V_ref, LSB", f"{mv(b.vref)}, {mv(b.lsb)}", "V_ref = M LSB"),
            (f"bucket {b.index}: offset cap", f"{b.n_off:+d} C_u", "lo / LSB - origin (origin = -M/2 if differential)"),
            (f"bucket {b.index}: C_arr, C_sum", f"{b.c_arr * 1e15:.1f} fF, {b.c_sum * 1e15:.1f} fF", "M C_u ; C_arr + C_off + C_p"),
            (f"bucket {b.index}: kT/C noise", mv(b.sigma_ktc), "sqrt(n_d kT C_sum) / C_arr"),
            (f"bucket {b.index}: comparator noise, input-referred", mv(b.sigma_cmp), "sigma_cmp C_sum / C_arr"),
            (f"bucket {b.index}: comparator offset, input-referred", mv(b.sigma_os), "sigma_os C_sum / C_arr"),
        ]
    return rows
