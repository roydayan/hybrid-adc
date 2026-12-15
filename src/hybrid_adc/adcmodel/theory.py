"""Closed-form estimates for the hybrid ADC: error power and ENOB per bucket,
DNL/INL spread, wrong-bucket probability, clipping, and cost.

Standard library only. Every estimate is an ensemble average: over the noise
and over the random static errors of the chip (mismatch, offsets), for an
input uniform over the region named. docs/adc_model.md derives each formula.
Effects switched off in ``cfg.effects`` contribute nothing.
"""

from __future__ import annotations

import math

from .config import ADCModelConfig, Derived, derive


def _pdf(a: float) -> float:
    return math.exp(-0.5 * a * a) / math.sqrt(2 * math.pi)


def _cdf(a: float) -> float:
    return 0.5 * math.erfc(-a / math.sqrt(2))


def pos_moment(d: float, s: float, p: int) -> float:
    """E[(d + s Z)_+^p] for Z ~ N(0, 1), p = 0..3 (Gaussian partial moments)."""
    if s <= 0:
        return (1.0 if d > 0 else 0.0) if p == 0 else max(d, 0.0) ** p
    a = d / s
    cdf, pdf = _cdf(a), _pdf(a)
    moment = (cdf, a * cdf + pdf, (a * a + 1) * cdf + a * pdf, (a**3 + 3 * a) * cdf + (a * a + 2) * pdf)[p]
    return s**p * moment


def decision_sigma(cfg: ADCModelConfig, d: Derived | None = None) -> float:
    """sigma_dec: spread of the realised coarse threshold (offset and noise), V."""
    d = d or derive(cfg)
    fx = cfg.effects
    return math.hypot(d.coarse_noise if fx.coarse_noise else 0.0, d.coarse_offset if fx.coarse_offset else 0.0)


# --------------------------------------------------------------------------- static errors


def transition_variance(cfg: ADCModelConfig, k: int, c: int, d: Derived | None = None) -> float:
    """Var(delta_c): spread of transition c of SAR k (between codes c-1 and c), V^2.

    delta_c = (mismatch) + (comparator offset) + eps T_c, with
    Var(mismatch) = sigma_u^2 [c + |n_off| + (n_lo^2 - c^2)/M] LSB^2, n_lo = lo / LSB.
    """
    d = d or derive(cfg)
    b, fx = d.buckets[k], cfg.effects
    n, n_lo, m = abs(b.n_off), round(b.lo / b.lsb), b.levels
    var = 0.0
    if fx.cap_mismatch:
        var += b.sigma_u**2 * (c + n + (n_lo * n_lo - c * c) / m) * b.lsb**2
    if fx.comparator_offset:
        var += b.sigma_os**2
    if fx.reference_error:
        var += cfg.reference_sigma**2 * (b.lo + c * b.lsb) ** 2
    return var


def _mismatch_cov(a: int, b: int, m: int) -> float:
    """Cov(delta_a, delta_b) / (sigma_u LSB)^2 from capacitor mismatch: (a & b) - a b / M."""
    return (a & b) - a * b / m


def _lin_var(terms: list[tuple[int, float]], m: int) -> float:
    return sum(wi * wj * _mismatch_cov(ci, cj, m) for ci, wi in terms for cj, wj in terms)


def dnl_inl_sigma(cfg: ADCModelConfig, k: int, d: Derived | None = None) -> tuple[list, list]:
    """Spread (in LSB) of DNL and INL of SAR k from capacitor mismatch, as a histogram test measures them.

    Returns (sigma_dnl[c] for codes c = 1..M-2, sigma_inl[c] for transitions c = 1..M-1), with
    DNL_c = delta_(c+1) - delta_c - (delta_(M-1) - delta_1)/(M-2) and
    INL_c = delta_c - delta_1 - (c-1)/(M-2) (delta_(M-1) - delta_1).
    """
    d = d or derive(cfg)
    b = d.buckets[k]
    m = b.levels
    s = b.sigma_u if cfg.effects.cap_mismatch else 0.0
    dnl = [
        s * math.sqrt(max(_lin_var([(c + 1, 1), (c, -1), (m - 1, -1 / (m - 2)), (1, 1 / (m - 2))], m), 0.0))
        for c in range(1, m - 1)
    ]
    inl = []
    for c in range(1, m):
        lam = (c - 1) / (m - 2)
        inl.append(s * math.sqrt(max(_lin_var([(c, 1), (1, lam - 1), (m - 1, -lam)], m), 0.0)))
    return dnl, inl


# --------------------------------------------------------------------------- error power per bucket


def _segment(a: float, z: float, y: float) -> float:
    """Integral of (v - y)^2 over [a, z]."""
    return ((z - y) ** 3 - (a - y) ** 3) / 3 if z > a else 0.0


def quantization_power(b, lo_r: float, hi_r: float) -> float:
    """Mean (v - y)^2 of the ideal SAR for v uniform on [lo_r, hi_r], clipping included, V^2."""
    total = _segment(lo_r, min(hi_r, b.lo), b.lo + b.lsb / 2)
    total += _segment(max(lo_r, b.hi), hi_r, b.hi - b.lsb / 2)
    first = max(0, math.floor((lo_r - b.lo) / b.lsb))
    last = min(b.levels - 1, math.floor((hi_r - b.lo) / b.lsb))
    for c in range(first, last + 1):
        a, z = b.lo + c * b.lsb, b.lo + (c + 1) * b.lsb
        total += _segment(max(a, lo_r), min(z, hi_r), (a + z) / 2)
    return total / (hi_r - lo_r)


def _edge_power(cfg: ADCModelConfig, d: Derived, k: int) -> float:
    """Extra error power in bucket k's region from wrong coarse decisions at its edges, V^2 * V."""
    sig = decision_sigma(cfg, d)
    b = d.buckets[k]
    total = 0.0
    sides = []
    if k > 0:  # lower edge e_k: inputs above it sent down to bucket k-1
        j = k - 1
        sides.append((d.threshold_error[j], d.overlap[j][1], d.buckets[k - 1].lsb))
    if k < len(d.buckets) - 1:  # upper edge e_(k+1): inputs below it sent up to bucket k+1
        j = k
        sides.append((-d.threshold_error[j], d.overlap[j][0], d.buckets[k + 1].lsb))
    for mu, covered, lsb_other in sides:
        # Distance u from the edge into the region; P(wrong | u) = P(mu + sig Z > u).
        clip_m1 = pos_moment(mu - covered, sig, 1)
        clip_m2 = pos_moment(mu - covered, sig, 2) / 2
        clip_m3 = pos_moment(mu - covered, sig, 3) / 3
        wrong_all = pos_moment(mu, sig, 1)
        # Clipped: error = (u - covered) + LSB'/2 replaces quantization error of power LSB^2/12.
        total += clip_m3 + lsb_other * clip_m2 + lsb_other**2 / 4 * clip_m1 - b.lsb**2 / 12 * clip_m1
        # Covered but converted by the other SAR: its quantization power instead of ours.
        total += (lsb_other**2 - b.lsb**2) / 12 * (wrong_all - clip_m1)
    return total


def bucket_error(cfg: ADCModelConfig, k: int, d: Derived | None = None) -> dict:
    """Error-power budget (V^2) and ENOB of bucket k for inputs uniform over its region.

    ENOB_k = N_k - 1/2 log2(P_total / (LSB_k^2 / 12)).
    """
    d = d or derive(cfg)
    b, fx = d.buckets[k], cfg.effects
    lo_r, hi_r = b.region
    width = hi_r - lo_r
    static = sum(
        transition_variance(cfg, k, c, d) for c in range(1, b.levels) if lo_r < b.lo + c * b.lsb < hi_r
    ) * b.lsb / width
    terms = {
        "quantization": quantization_power(b, lo_r, hi_r),
        "ktc": b.sigma_ktc**2 if fx.ktc_noise else 0.0,
        "comparator": b.sigma_cmp**2 if fx.comparator_noise else 0.0,
        "static": static,
        "edge": _edge_power(cfg, d, k) / width,
    }
    terms["total"] = sum(terms.values())
    terms["enob"] = b.bits - 0.5 * math.log2(terms["total"] / (b.lsb**2 / 12))
    return terms


# --------------------------------------------------------------------------- coarse decision and clipping


def wrong_bucket(cfg: ADCModelConfig, d: Derived | None = None) -> dict:
    """Wrong-bucket probabilities for an input uniform over [e_0, e_K].

    Near edge j a decision is wrong with P(mu_j + sigma_dec Z > u) at distance u above the edge,
    and P(-mu_j + sigma_dec Z > u) below it. Integrating over u gives the probability mass;
    'uncovered' counts only inputs beyond the other SAR's range, which get clipped.
    """
    d = d or derive(cfg)
    sig = decision_sigma(cfg, d)
    width = d.edges[-1] - d.edges[0]
    wrong = uncovered = 0.0
    per_edge = []
    for mu, (below, above) in zip(d.threshold_error, d.overlap):
        w = pos_moment(mu, sig, 1) + pos_moment(-mu, sig, 1)
        u = pos_moment(mu - above, sig, 1) + pos_moment(-mu - below, sig, 1)
        per_edge.append({"wrong": w / width, "uncovered": u / width})
        wrong, uncovered = wrong + w, uncovered + u
    return {"wrong": wrong / width, "uncovered": uncovered / width, "per_edge": per_edge}


def wrong_probability(cfg: ADCModelConfig, j: int, distance: float, d: Derived | None = None) -> float:
    """P(wrong bucket) for an input at signed distance (v - e_j) from internal edge j (0-based)."""
    d = d or derive(cfg)
    sig = decision_sigma(cfg, d)
    mu = d.threshold_error[j]
    return pos_moment(mu - distance, sig, 0) if distance >= 0 else pos_moment(-mu + distance, sig, 0)


def clipping_power(cfg: ADCModelConfig, sigma_in: float, d: Derived | None = None) -> float:
    """Mean squared error from inputs outside [lo_0, hi_(K-1)] for v ~ N(0, sigma_in^2), V^2.

    Beyond the range the output stays at the end code centre, so the error is (excess + LSB/2).
    """
    d = d or derive(cfg)
    total = 0.0
    for limit, lsb in ((-d.buckets[-1].hi, d.buckets[-1].lsb), (d.buckets[0].lo, d.buckets[0].lsb)):
        m0, m1, m2 = (pos_moment(limit, sigma_in, p) for p in range(3))
        total += m2 + lsb * m1 + lsb**2 / 4 * m0
    return total


# --------------------------------------------------------------------------- cost


def dac_energy(cfg: ADCModelConfig, k: int, d: Derived | None = None) -> float:
    """Mean energy drawn from SAR k's reference per conversion (uniform codes, nominal caps), J.

    Step j draws Q_j = V_ref [C_new,j - C_on,j (D_j - D_(j-1)) / C_sum], where C_new,j is the
    capacitance switched to V_ref at step j, C_on,j all capacitance on V_ref after it, and D_j
    the signed capacitance the DAC applies. Averaging over independent equiprobable bits gives
    the sum below. For C_off = C_p = 0 and a differential array it equals the known
    sum_i 2^(N+1-2i) (2^i - 1) C_u V_ref^2 of conventional switching (Liu et al., JSSC 2010).
    """
    d = d or derive(cfg)
    b = d.buckets[k]
    n_bits, n = b.bits, abs(b.n_off)
    sign = 1 if b.n_off >= 0 else -1
    p_on = n if sign > 0 else 0  # a positive offset cap stays on the reference
    c_sum = b.c_sum / cfg.unit_cap
    q = 0.0 if sign > 0 else float(n)  # a negative offset cap is precharged to V_ref
    msb = 2 ** (n_bits - 1)
    q += (p_on + msb) - (p_on + msb) * (sign * n + msb) / c_sum
    for step in range(1, n_bits):
        i = n_bits - 1 - step
        c, c_prev = 2**i, 2 ** (i + 1)
        mean_x = p_on + 0.5 * sum(2**l for l in range(i + 2, n_bits)) + c
        q += c - (mean_x * (c - c_prev / 2) + c_prev * c / 2) / c_sum
    n_d = 2 if cfg.process.differential else 1
    return n_d * q * cfg.unit_cap * b.vref**2


def cost(cfg: ADCModelConfig, p_bucket: list | None = None, d: Derived | None = None) -> dict:
    """Energy, area and latency per conversion.

    p_bucket: probability that a sample lands in each bucket (default: uniform input over [e_0, e_K]).
    """
    d = d or derive(cfg)
    proc, cmp_s, coarse = cfg.process, cfg.sar_comparator, cfg.coarse
    n_d = 2 if proc.differential else 1
    n_buckets = len(d.buckets)
    width = d.edges[-1] - d.edges[0]
    if p_bucket is None:
        p_bucket = [(b.region[1] - b.region[0]) / width for b in d.buckets]
    flash = coarse.kind == "flash"
    n_coarse_cmp = (n_buckets - 1) if flash else min(1, n_buckets - 1)
    coarse_steps = 1 if flash else math.ceil(math.log2(n_buckets)) if n_buckets > 1 else 0

    # Energy. Sampling: charge C_in v from a driver on V_DD, bounded by v = max |edge|.
    c_in = n_d * sum(b.c_arr for b in d.buckets) + n_d * n_coarse_cmp * coarse.sample_cap
    e_sample = c_in * proc.vdd * max(abs(d.edges[0]), abs(d.edges[-1]))
    e_coarse = coarse_steps * (n_buckets - 1 if flash else 1) * coarse.comparator.energy(proc.vdd)
    e_sar = [
        dac_energy(cfg, b.index, d) + b.bits * (cmp_s.energy(proc.vdd) + proc.logic_energy) for b in d.buckets
    ]
    energy = {
        "sampling": e_sample,
        "coarse": e_coarse,
        "sar_mean": sum(p * e for p, e in zip(p_bucket, e_sar)),
        "sar_per_bucket": e_sar,
    }
    energy["total"] = energy["sampling"] + energy["coarse"] + energy["sar_mean"]

    # Area: unit capacitors / density * overhead, comparators, SAR logic.
    unit_area = cfg.unit_cap / proc.cap_density * proc.layout_overhead
    area = {
        "sar_cdac": n_d * sum(b.levels + abs(b.n_off) for b in d.buckets) * unit_area,
        "coarse_caps": n_d * n_coarse_cmp * coarse.sample_cap / proc.cap_density * proc.layout_overhead,
        "comparators": n_buckets * cmp_s.area + n_coarse_cmp * coarse.comparator.area,
        "logic": sum(b.bits for b in d.buckets) * proc.logic_area,
    }
    area["total"] = sum(area.values())

    # Latency: input settling to LSB_min/2, coarse decision, then N_k SAR cycles.
    lsb_min = min(b.lsb for b in d.buckets)
    t_sample = proc.input_resistance * c_in / n_d * math.log(2 * width / lsb_min)
    sig_dec = max(math.hypot(d.coarse_noise, d.coarse_offset), 1e-6)
    t_coarse_cmp = coarse.comparator.decision_time(proc.vdd, sig_dec)
    if flash:
        t_coarse = t_coarse_cmp if n_buckets > 1 else 0.0
    else:
        tau_c = proc.switch_resistance * coarse.sample_cap
        t_coarse = coarse_steps * (t_coarse_cmp + tau_c * math.log(2 ** ((coarse.bits or 8) + 1)))
    t_cycle = [
        cmp_s.decision_time(proc.vdd, b.lsb / 2)
        + proc.switch_resistance * b.c_sum * math.log(2 ** (b.bits + 1))
        + proc.logic_delay
        for b in d.buckets
    ]
    t_bucket = [t_sample + t_coarse + b.bits * t for b, t in zip(d.buckets, t_cycle)]
    latency = {
        "sampling": t_sample,
        "coarse": t_coarse,
        "sar_cycle": t_cycle,
        "worst": max(t_bucket),
        "mean": sum(p * t for p, t in zip(p_bucket, t_bucket)),
    }
    return {"energy": energy, "area": area, "latency": latency}
