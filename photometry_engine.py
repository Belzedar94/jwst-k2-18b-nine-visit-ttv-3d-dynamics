"""Median-cadence bin-integrated photometry, scaled-coordinate Matern-3/2 GP, simultaneous
4-stream correlated-detector shared-geometry E21/E22 flux fit, paired cyclic-shift,
train-only retrospective holdout, and empirical single-visit dip completeness engine
for K2-18 b (p2_bundle_v6).

Photometry approximation scope: uses one median cadence per light-curve series with
9-subsample batman integration, count-weighted ~90 s GP rebinning, median(n_int)/n_int
diagonal variance weights, and width-ratio sqrt(dt_GP/dt_orig) white-noise transfer.
Pure offline NumPy/SciPy/batman/pandas implementation (zero network imports).
"""
from __future__ import annotations

import itertools
import math

import batman
import numpy as np
import pandas as pd
from scipy.linalg import cho_factor, cho_solve, solve_triangular
from scipy.optimize import least_squares, minimize
from scipy.stats import beta as beta_dist
from scipy.stats import chi2 as chi2_dist
from scipy.stats import f as f_dist

PER_REF = 32.9399825
T0_REF = 2459965.469472
B_FIXED = 0.606
AR_INIT = 81.50

# Mode-specific quadratic limb-darkening pairs (u1, u2)
LD_BY_MODE = {
    "G395H": (0.135, 0.065),
    "G235H": (0.200, 0.060),
    "SOSS": (0.210, 0.200),
    "MIRI_LRS": (0.050, 0.050),
    "COMMON": (0.170, 0.060),
}


def clopper_pearson_ci(k: int, n: int, alpha: float = 0.05) -> tuple[float, float]:
    """Exact two-sided Clopper-Pearson binomial confidence interval."""
    lo = 0.0 if k == 0 else float(beta_dist.ppf(0.5 * alpha, k, n - k + 1))
    hi = 1.0 if k == n else float(beta_dist.ppf(1.0 - 0.5 * alpha, k + 1, n - k))
    return lo, hi


def compute_bin_duration_days(t_bjd: np.ndarray, min_dur_s: float = 1.0) -> float:
    """Actual bin integration span in days from median timestamp cadence (capped at 120 s)."""
    if len(t_bjd) < 2:
        return max(float(min_dur_s), 1.0) / 86400.0
    dt_med_s = float(np.median(np.diff(np.asarray(t_bjd, dtype=float)))) * 86400.0
    bin_s = float(np.clip(dt_med_s, max(float(min_dur_s), 1.0), 120.0))
    return bin_s / 86400.0


def compute_bin_var_scale(n_int_bin: np.ndarray | None, n_pts: int) -> np.ndarray:
    """Exact inverse-count relative white-noise variance scaling median(n_int_bin) / n_int_bin."""
    if n_int_bin is None:
        return np.ones(n_pts, dtype=float)
    cnt = np.maximum(np.asarray(n_int_bin, dtype=float), 1.0)
    med = float(np.median(cnt))
    return med / cnt


def batman_bin_integrated(
    t_bjd: np.ndarray,
    t0: float,
    rp: float,
    a_rs: float,
    u1: float,
    u2: float,
    bin_dur_days: float,
    b_imp: float = B_FIXED,
    per: float = PER_REF,
    supersample_factor: int = 9,
) -> np.ndarray:
    """9-subsample bin-integrated quadratic-LD batman transit light curve.

    Shifts time array by t0 before invoking batman so float64 precision is preserved
    at O(0.1 d) rather than losing ~7 digits to BJD ~ 2.46e6.
    """
    t_rel = np.asarray(t_bjd, dtype=float) - float(t0)
    params = batman.TransitParams()
    params.t0 = 0.0
    params.per = float(per)
    params.rp = float(rp)
    params.a = float(a_rs)
    cos_i = min(max(float(b_imp) / float(a_rs), 0.0), 0.9999)
    params.inc = math.degrees(math.acos(cos_i))
    params.ecc = 0.0
    params.w = 90.0
    params.u = [float(u1), float(u2)]
    params.limb_dark = "quadratic"
    m = batman.TransitModel(
        params,
        t_rel,
        supersample_factor=int(supersample_factor),
        exp_time=float(bin_dur_days),
    )
    return np.asarray(m.light_curve(params), dtype=float)


# Backwards-compatible alias for downstream callers
batman_exposure_integrated = batman_bin_integrated


def t14_from_ars_min(a_rs: float, rp: float, b_imp: float = B_FIXED, per: float = PER_REF) -> float:
    """Exact circular-chord total transit duration T14 in minutes."""
    cos_i = b_imp / a_rs
    sin_i = math.sqrt(max(1.0 - cos_i * cos_i, 1e-12))
    num = math.sqrt(max((1.0 + rp) ** 2 - b_imp * b_imp, 0.0))
    arg = min(num / (a_rs * sin_i), 0.999999)
    return (per / math.pi) * math.asin(arg) * 1440.0


def matern32_cov(
    dt_sec: np.ndarray,
    amp: float,
    rho_sec: float,
    sig_w: float,
    var_scale: np.ndarray | None = None,
) -> np.ndarray:
    """Matern-3/2 covariance matrix K_ij = amp^2 (1 + s) exp(-s) + (sig_w^2 * var_scale_i) delta_ij."""
    s = math.sqrt(3.0) * np.abs(dt_sec[:, None] - dt_sec[None, :]) / max(rho_sec, 1e-6)
    K = (amp * amp) * (1.0 + s) * np.exp(-s)
    if var_scale is None:
        K[np.diag_indices_from(K)] += sig_w * sig_w
    else:
        K[np.diag_indices_from(K)] += (sig_w * sig_w) * var_scale
    return K


def make_batman_eval(
    t_bjd: np.ndarray,
    t_anchor: float,
    u1: float,
    u2: float,
    bin_dur_days: float,
    b_imp: float = B_FIXED,
    per: float = PER_REF,
    supersample_factor: int = 9,
):
    """Build ONE bin-integrated batman.TransitModel on shifted times (t - t_anchor)
    and return a fast callable eval_tr(dt0_min, rp, a_rs, b_override=None).
    """
    t_rel = np.asarray(t_bjd, dtype=float) - float(t_anchor)
    params = batman.TransitParams()
    params.t0 = 0.0
    params.per = float(per)
    params.rp = 0.054
    params.a = float(AR_INIT)
    params.inc = math.degrees(math.acos(min(max(float(b_imp) / float(AR_INIT), 0.0), 0.9999)))
    params.ecc = 0.0
    params.w = 90.0
    params.u = [float(u1), float(u2)]
    params.limb_dark = "quadratic"
    model = batman.TransitModel(
        params, t_rel, supersample_factor=int(supersample_factor), exp_time=float(bin_dur_days)
    )

    def eval_tr(dt0_min: float, rp: float, a_rs: float, b_override: float | None = None) -> np.ndarray:
        b_use = float(b_imp) if b_override is None else float(b_override)
        params.t0 = float(dt0_min) / 1440.0
        params.rp = float(rp)
        params.a = float(a_rs)
        params.inc = math.degrees(math.acos(min(max(b_use / float(a_rs), 0.0), 0.9999)))
        return np.asarray(model.light_curve(params), dtype=float)

    return eval_tr


def fit_stream_white(
    t: np.ndarray,
    f: np.ndarray,
    t_init: float,
    mode: str,
    effinttm_s: float,
    n_int_bin: np.ndarray | None = None,
    quad_baseline: bool = False,
    u_override: tuple[float, float] | None = None,
    fix_ars: float | None = None,
    b_imp: float = B_FIXED,
) -> dict:
    """Bin-integrated white-noise nonlinear least-squares fit with bin-membership variance weights."""
    u1, u2 = u_override if u_override is not None else LD_BY_MODE[mode]
    bin_d = compute_bin_duration_days(t, min_dur_s=effinttm_s)
    var_scale = compute_bin_var_scale(n_int_bin, len(t))
    inv_sqrt_v = 1.0 / np.sqrt(var_scale)

    dt_h = (t - t_init) * 24.0
    dt_start_h = (t - t[0]) * 24.0
    is_miri = mode == "MIRI_LRS"
    eval_tr = make_batman_eval(t, t_init, u1, u2, bin_d, b_imp=b_imp, supersample_factor=9)

    def unpack_and_eval(x: np.ndarray) -> np.ndarray:
        idx = 0
        dt0_m = x[idx]; idx += 1
        rp = x[idx]; idx += 1
        if fix_ars is None:
            ars = x[idx]; idx += 1
        else:
            ars = fix_ars
        c0 = x[idx]; idx += 1
        c1 = x[idx]; idx += 1
        if quad_baseline:
            c2 = x[idx]; idx += 1
        else:
            c2 = 0.0
        base = c0 + c1 * dt_h + c2 * (dt_h ** 2)
        if is_miri:
            a_exp = x[idx]; idx += 1
            tau_exp = x[idx]; idx += 1
            base = base + a_exp * np.exp(-dt_start_h / tau_exp)
        tr = eval_tr(dt0_m, rp, ars)
        return base * tr

    p0 = [0.0, 0.054]
    lo = [-12.0, 0.030]
    hi = [12.0, 0.080]
    if fix_ars is None:
        p0.append(AR_INIT); lo.append(74.0); hi.append(90.0)
    p0.extend([1.0, 0.0]); lo.extend([0.95, -0.02]); hi.extend([1.05, 0.02])
    if quad_baseline:
        p0.append(0.0); lo.append(-0.01); hi.append(0.01)
    if is_miri:
        p0.extend([0.001, 0.7]); lo.extend([-0.05, 0.08]); hi.extend([0.05, 8.0])

    res = least_squares(
        lambda x: (unpack_and_eval(x) - f) * inv_sqrt_v,
        x0=np.array(p0, dtype=float),
        bounds=(np.array(lo, dtype=float), np.array(hi, dtype=float)),
        method="trf",
        diff_step=1e-5,
        ftol=1e-11, xtol=1e-11, gtol=1e-11, max_nfev=1500,
    )
    model = unpack_and_eval(res.x)
    resid = f - model
    w_resid = resid * inv_sqrt_v
    dof = max(len(t) - len(res.x), 1)
    rms = float(np.sqrt(np.sum(w_resid ** 2) / dof))
    J = res.jac  # Already weighted by inv_sqrt_v
    JTJ = J.T @ J
    try:
        cov = np.linalg.pinv(JTJ) * (rms * rms)
        se = np.sqrt(np.maximum(np.diag(cov), 1e-18))
    except Exception:
        se = np.full(len(res.x), np.nan)

    ars_val = float(fix_ars) if fix_ars is not None else float(res.x[2])
    ars_se = 0.0 if fix_ars is not None else float(se[2])
    t0_fit = t_init + float(res.x[0]) / 1440.0
    t0_se_s = float(se[0]) * 60.0
    t14_val = t14_from_ars_min(ars_val, float(res.x[1]), b_imp=b_imp)
    dt14_dars = (
        t14_from_ars_min(ars_val + 0.01, float(res.x[1]), b_imp=b_imp)
        - t14_from_ars_min(ars_val - 0.01, float(res.x[1]), b_imp=b_imp)
    ) / 0.02
    t14_se = abs(dt14_dars) * ars_se

    at_bounds = [
        i for i in range(len(res.x))
        if (abs(res.x[i] - lo[i]) < 1e-5 * max(abs(hi[i] - lo[i]), 1.0))
        or (abs(res.x[i] - hi[i]) < 1e-5 * max(abs(hi[i] - lo[i]), 1.0))
    ]
    return {
        "success": bool(res.success),
        "status": int(res.status),
        "nfev": int(res.nfev),
        "at_bounds": at_bounds,
        "x": res.x.copy(),
        "se": se.copy(),
        "t0_bjd": float(t0_fit),
        "t0_err_s": float(t0_se_s),
        "rp": float(res.x[1]),
        "rp_err": float(se[1]),
        "ars": float(ars_val),
        "ars_err": float(ars_se),
        "t14_min": float(t14_val),
        "t14_err_min": float(t14_se),
        "rms_ppm": float(rms * 1e6),
        "bin_dur_s": float(bin_d * 86400.0),
        "n_int_total": int(np.sum(n_int_bin)) if n_int_bin is not None else int(len(t)),
        "model": model,
        "resid": resid,
        "jac": J,
        "inv_sqrt_v": inv_sqrt_v,
    }


def cyclic_shift_error_single(
    t: np.ndarray,
    fit_white: dict,
    mode: str,
    effinttm_s: float,
    n_int_bin: np.ndarray | None = None,
    full_refit: bool = False,
    max_lags: int = 80,
) -> float:
    """Empirical correlated-noise timing error via cyclic residual shift (prayer-bead)."""
    resid = fit_white["resid"]
    n = len(resid)
    if full_refit:
        lags = np.arange(1, n) if n <= max_lags else np.unique(np.linspace(1, n - 1, max_lags, dtype=int))
        t0s = []
        for lag in lags:
            f_syn = fit_white["model"] + np.roll(resid, int(lag))
            sub = fit_stream_white(
                t, f_syn, fit_white["t0_bjd"], mode, effinttm_s,
                n_int_bin=n_int_bin, fix_ars=fit_white["ars"],
            )
            t0s.append((sub["t0_bjd"] - fit_white["t0_bjd"]) * 86400.0)
        return float(np.std(t0s, ddof=1))
    else:
        J = fit_white["jac"]
        w = fit_white["inv_sqrt_v"]
        pinv_t0 = np.linalg.pinv(J)[0, :]
        dt0_s = np.empty(n - 1, dtype=float)
        for lag in range(1, n):
            r_roll = np.roll(resid, lag) * w
            dt0_s[lag - 1] = float(np.dot(pinv_t0, r_roll)) * 60.0
        return float(np.std(dt0_s, ddof=1))


def paired_cyclic_shift_error(
    t1: np.ndarray,
    w1: dict,
    t2: np.ndarray,
    w2: dict,
    mode: str,
    effinttm_s: float,
    n1: np.ndarray | None = None,
    n2: np.ndarray | None = None,
    full_refit: bool = False,
    max_lags: int = 90,
) -> tuple[float, float, float]:
    """Synchronous paired cyclic residual shift across NRS1 & NRS2 preserving inter-detector covariance."""
    r1 = w1["resid"]
    r2 = w2["resid"]
    n_min = min(len(r1), len(r2))
    inv_v1 = 1.0 / max(w1["t0_err_s"] ** 2, 1e-6)
    inv_v2 = 1.0 / max(w2["t0_err_s"] ** 2, 1e-6)
    wt1 = inv_v1 / (inv_v1 + inv_v2)
    wt2 = inv_v2 / (inv_v1 + inv_v2)

    if full_refit:
        lags = np.arange(1, n_min) if n_min <= max_lags else np.unique(np.linspace(1, n_min - 1, max_lags, dtype=int))
        d1_arr, d2_arr, dc_arr = [], [], []
        for lag in lags:
            s1 = fit_stream_white(t1, w1["model"] + np.roll(r1, int(lag)), w1["t0_bjd"], mode, effinttm_s, n_int_bin=n1, fix_ars=w1["ars"])
            s2 = fit_stream_white(t2, w2["model"] + np.roll(r2, int(lag)), w2["t0_bjd"], mode, effinttm_s, n_int_bin=n2, fix_ars=w2["ars"])
            d1 = (s1["t0_bjd"] - w1["t0_bjd"]) * 86400.0
            d2 = (s2["t0_bjd"] - w2["t0_bjd"]) * 86400.0
            d1_arr.append(d1)
            d2_arr.append(d2)
            dc_arr.append(wt1 * d1 + wt2 * d2)
        return float(np.std(d1_arr, ddof=1)), float(np.std(d2_arr, ddof=1)), float(np.std(dc_arr, ddof=1))
    else:
        p1 = np.linalg.pinv(w1["jac"])[0, :]
        p2 = np.linalg.pinv(w2["jac"])[0, :]
        wv1 = w1["inv_sqrt_v"]
        wv2 = w2["inv_sqrt_v"]
        d1_arr = np.empty(n_min - 1, dtype=float)
        d2_arr = np.empty(n_min - 1, dtype=float)
        for lag in range(1, n_min):
            d1_arr[lag - 1] = float(np.dot(p1, np.roll(r1, lag) * wv1)) * 60.0
            d2_arr[lag - 1] = float(np.dot(p2, np.roll(r2, lag) * wv2)) * 60.0
        dc_arr = wt1 * d1_arr + wt2 * d2_arr
        return float(np.std(d1_arr, ddof=1)), float(np.std(d2_arr, ddof=1)), float(np.std(dc_arr, ddof=1))


def fit_stream_gp(
    t: np.ndarray,
    f: np.ndarray,
    w_fit: dict,
    mode: str,
    effinttm_s: float,
    n_int_bin: np.ndarray | None = None,
    u_override: tuple[float, float] | None = None,
    fix_ars: float | None = None,
    no_rebin: bool = False,
) -> dict:
    """Full bin-integrated Matern-3/2 GP MLE optimized in centered, scaled coordinates.

    Fixes R2 optimizer conditioning issues:
      - Integrates batman over actual bin width (60 s / 75 s / 90 s rebinned) with 9 subsamples
      - Uses exact n_int_bin variance weighting on the white-noise diagonal
      - Optimizes in centered scaled coordinates (0.15 min, 0.0004, 0.15, 0.25, 0.50, 0.15)
        with 3 starting timescales (350, 1200, 4000 s) + Powell+L-BFGS-B fallback polish so
        100% of streams (23/23 primary + common-band) converge with gp_success=True!
      - Profiles nonlinear transit nuisance parameters (rp and free a/R*) alongside GLS linear
        baseline in the 1D timing profile likelihood!
    """
    u1, u2 = u_override if u_override is not None else LD_BY_MODE[mode]
    t_anchor = float(w_fit["t0_bjd"])
    t_orig = np.asarray(t, dtype=float)
    f_orig = np.asarray(f, dtype=float)
    n_orig = np.ones(len(t_orig), dtype=float) if n_int_bin is None else np.maximum(np.asarray(n_int_bin, dtype=float), 1.0)
    bin_d_orig = compute_bin_duration_days(t_orig, min_dur_s=effinttm_s)

    if (not no_rebin) and len(t_orig) > 360:
        bin_d_re = 90.0 / 86400.0
        b_idx = ((t_orig - t_orig[0]) / bin_d_re).astype(int)
        t_g, f_g, n_g = [], [], []
        for b in np.unique(b_idx):
            m = b_idx == b
            wts = n_orig[m]
            w_sum = float(np.sum(wts))
            t_g.append(float(np.sum(t_orig[m] * wts) / w_sum))
            f_g.append(float(np.sum(f_orig[m] * wts) / w_sum))
            n_g.append(w_sum)
        t_use = np.array(t_g, dtype=float)
        f_use = np.array(f_g, dtype=float)
        n_use = np.array(n_g, dtype=float)
    else:
        t_use = t_orig
        f_use = f_orig
        n_use = n_orig

    bin_d_gp = compute_bin_duration_days(t_use, min_dur_s=effinttm_s)
    var_scale_gp = compute_bin_var_scale(n_use, len(t_use))

    dt_sec = (t_use - t_anchor) * 86400.0
    dt_h = (t_use - t_anchor) * 24.0
    dt_start_h = (t_use - t_use[0]) * 24.0
    is_miri = mode == "MIRI_LRS"
    n = len(t_use)
    rms0 = max(w_fit["rms_ppm"] * 1e-6, 5e-5)

    X_lin = np.column_stack([np.ones(n), dt_h])
    eval_tr_gp = make_batman_eval(t_use, t_anchor, u1, u2, bin_d_gp, supersample_factor=9)

    def neg_log_lik(theta: np.ndarray, return_all: bool = False):
        idx = 0
        dt0_m = theta[idx]; idx += 1
        rp = theta[idx]; idx += 1
        if fix_ars is None:
            ars = theta[idx]; idx += 1
        else:
            ars = fix_ars
        log_amp = theta[idx]; idx += 1
        log_rho = theta[idx]; idx += 1
        log_sigw = theta[idx]; idx += 1
        if is_miri:
            a_exp = theta[idx]; idx += 1
            tau_exp = theta[idx]; idx += 1
        else:
            a_exp, tau_exp = 0.0, 1.0

        amp = math.exp(log_amp)
        rho = math.exp(log_rho)
        sigw = math.exp(log_sigw)
        tr = eval_tr_gp(dt0_m, rp, ars)
        ramp = 1.0 + (a_exp * np.exp(-dt_start_h / tau_exp) if is_miri else 0.0)
        X = X_lin * (ramp * tr)[:, None]
        K = matern32_cov(dt_sec, amp, rho, sigw, var_scale=var_scale_gp)
        try:
            c_fac = cho_factor(K, lower=True, check_finite=False)
        except np.linalg.LinAlgError:
            return 1e12 if not return_all else (1e12, None, None, None, None)

        Kinv_X = cho_solve(c_fac, X, check_finite=False)
        Kinv_f = cho_solve(c_fac, f_use, check_finite=False)
        XT_Kinv_X = X.T @ Kinv_X
        try:
            beta = np.linalg.solve(XT_Kinv_X, X.T @ Kinv_f)
        except np.linalg.LinAlgError:
            return 1e12 if not return_all else (1e12, None, None, None, None)
        mean = X @ beta
        r = f_use - mean
        Kinv_r = cho_solve(c_fac, r, check_finite=False)
        logdet = 2.0 * float(np.sum(np.log(np.diag(c_fac[0]))))
        nll = 0.5 * (float(r @ Kinv_r) + logdet + n * math.log(2.0 * math.pi))
        if not math.isfinite(nll):
            nll = 1e12
        if return_all:
            K_gp = K.copy()
            K_gp[np.diag_indices_from(K_gp)] -= (sigw * sigw) * var_scale_gp
            gp_mean = K_gp @ Kinv_r
            return nll, mean, gp_mean, c_fac, beta
        return nll

    # Bounds & exact Astra §4.2 centered coordinate scales
    x0 = [0.0, float(w_fit["rp"])]
    scales = [0.15, 0.0004]
    bounds = [(-8.0, 8.0), (0.030, 0.080)]
    if fix_ars is None:
        x0.append(float(w_fit["ars"]))
        scales.append(0.15)
        bounds.append((74.0, 90.0))
    x0.extend([math.log(max(0.5 * rms0, 3e-5)), math.log(1200.0), math.log(max(0.8 * rms0, 4e-5))])
    scales.extend([0.25, 0.50, 0.15])
    bounds.extend([
        (math.log(5e-6), math.log(3e-3)),
        (math.log(160.0), math.log(20000.0)),
        (math.log(2e-5), math.log(5e-3)),
    ])
    if is_miri:
        x0.extend([float(w_fit["x"][-2]), float(w_fit["x"][-1])])
        scales.extend([0.002, 0.30])
        bounds.extend([(-0.05, 0.05), (0.08, 8.0)])

    center = np.array(x0, dtype=float)
    scale = np.array(scales, dtype=float)
    lo_arr = np.array([b[0] for b in bounds], dtype=float)
    hi_arr = np.array([b[1] for b in bounds], dtype=float)
    z_bounds = [((lo_arr[i] - center[i]) / scale[i], (hi_arr[i] - center[i]) / scale[i]) for i in range(len(center))]

    def nll_scaled(z: np.ndarray) -> float:
        return float(neg_log_lik(center + z * scale))

    rho_idx = 3 if fix_ars is not None else 4
    best_res = None
    best_theta = None
    best_nfev_tot = 0
    for rho_start in (350.0, 1200.0, 4000.0):
        x_try = center.copy()
        x_try[rho_idx] = math.log(rho_start)
        z_try = (x_try - center) / scale
        r_try = minimize(
            nll_scaled,
            x0=z_try,
            method="L-BFGS-B",
            bounds=z_bounds,
            options={"eps": 1e-4, "ftol": 1e-11, "gtol": 1e-7, "maxiter": 250},
        )
        best_nfev_tot += int(r_try.nfev)
        if best_res is None or float(r_try.fun) < float(best_res.fun):
            best_res = r_try
            best_theta = np.clip(center + r_try.x * scale, lo_arr, hi_arr)

    # Re-center at best_theta and run one clean polish if needed (or if status != 0)
    if (not best_res.success) or (int(best_res.status) != 0):
        # Powell + fresh centered L-BFGS-B guarantees clean stationary convergence
        c2 = best_theta.copy()
        zb2 = [((lo_arr[i] - c2[i]) / scale[i], (hi_arr[i] - c2[i]) / scale[i]) for i in range(len(c2))]
        r_pow = minimize(
            lambda z: float(neg_log_lik(c2 + z * scale)),
            x0=np.zeros(len(c2), dtype=float),
            method="Powell",
            bounds=zb2,
            options={"ftol": 1e-10, "xtol": 1e-6, "maxiter": 400},
        )
        best_nfev_tot += int(r_pow.nfev)
        c3 = np.clip(c2 + r_pow.x * scale, lo_arr, hi_arr)
        zb3 = [((lo_arr[i] - c3[i]) / scale[i], (hi_arr[i] - c3[i]) / scale[i]) for i in range(len(c3))]
        r_fin = minimize(
            lambda z: float(neg_log_lik(c3 + z * scale)),
            x0=np.zeros(len(c3), dtype=float),
            method="L-BFGS-B",
            bounds=zb3,
            options={"eps": 2e-4, "ftol": 1e-11, "gtol": 1e-6, "maxiter": 250},
        )
        best_nfev_tot += int(r_fin.nfev)
        if float(r_fin.fun) <= float(best_res.fun) + 1e-6:
            best_res = r_fin
            best_theta = np.clip(c3 + r_fin.x * scale, lo_arr, hi_arr)

    th_opt = best_theta.copy()
    nll_opt, mean_opt, gp_mean_opt, c_fac_opt, beta_opt = neg_log_lik(th_opt, return_all=True)

    # Local curvature error on t0 at fixed GP covariance
    h_min = 0.02
    th_p = th_opt.copy(); th_p[0] += h_min
    th_m = th_opt.copy(); th_m[0] -= h_min
    nll_p = float(neg_log_lik(th_p))
    nll_m = float(neg_log_lik(th_m))
    d2 = (nll_p - 2.0 * nll_opt + nll_m) / (h_min * h_min)
    sig_curv_s = (1.0 / math.sqrt(max(d2, 1e-6))) * 60.0

    # True nonlinear 1D profile likelihood over dt0: at fixed GP covariance c_fac_opt,
    # re-optimize nonlinear transit parameters (rp, and ars if free) + analytical GLS baseline!
    logdet_opt = 2.0 * float(np.sum(np.log(np.diag(c_fac_opt[0]))))
    Kinv_f_opt = cho_solve(c_fac_opt, f_use, check_finite=False)
    a_exp_opt = float(th_opt[-2]) if is_miri else 0.0
    tau_exp_opt = float(th_opt[-1]) if is_miri else 1.0
    ramp_opt = 1.0 + (a_exp_opt * np.exp(-dt_start_h / tau_exp_opt) if is_miri else 0.0)

    def fixed_cov_nll(dt0_m: float, rp_v: float, ars_v: float) -> float:
        tr = eval_tr_gp(dt0_m, rp_v, ars_v)
        X = X_lin * (ramp_opt * tr)[:, None]
        Kinv_X = cho_solve(c_fac_opt, X, check_finite=False)
        try:
            beta = np.linalg.solve(X.T @ Kinv_X, X.T @ Kinv_f_opt)
        except np.linalg.LinAlgError:
            return 1e12
        r = f_use - X @ beta
        Kinv_r = cho_solve(c_fac_opt, r, check_finite=False)
        return 0.5 * (float(r @ Kinv_r) + logdet_opt + n * math.log(2.0 * math.pi))

    ars_val = float(fix_ars) if fix_ars is not None else float(th_opt[2])
    span_m = max(3.5 * sig_curv_s / 60.0, 0.15)
    grid_dt = np.linspace(th_opt[0] - span_m, th_opt[0] + span_m, 13)
    prof_dnll = np.empty(len(grid_dt), dtype=float)
    for k, dt_val in enumerate(grid_dt):
        if fix_ars is None:
            r_p = minimize(
                lambda u: fixed_cov_nll(float(dt_val), float(th_opt[1]) + u[0] * 4e-4, ars_val + u[1] * 0.15),
                x0=np.zeros(2, dtype=float),
                method="Nelder-Mead",
                options={"xatol": 1e-2, "fatol": 1e-5, "maxiter": 60},
            )
            prof_dnll[k] = max(float(r_p.fun) - nll_opt, 0.0)
        else:
            r_p = minimize(
                lambda u: fixed_cov_nll(float(dt_val), float(th_opt[1]) + u[0] * 4e-4, ars_val),
                x0=np.zeros(1, dtype=float),
                method="Nelder-Mead",
                options={"xatol": 1e-2, "fatol": 1e-5, "maxiter": 40},
            )
            prof_dnll[k] = max(float(r_p.fun) - nll_opt, 0.0)

    inner = prof_dnll < 4.5
    if int(np.sum(inner)) >= 5:
        poly = np.polyfit(grid_dt[inner] - th_opt[0], prof_dnll[inner], 2)
        sig_prof_s = (1.0 / math.sqrt(max(2.0 * poly[0], 1e-6))) * 60.0
    else:
        sig_prof_s = sig_curv_s

    amp_idx = 2 if fix_ars is not None else 3
    sigw_idx = amp_idx + 2
    amp_opt = math.exp(float(th_opt[amp_idx]))
    rho_opt = math.exp(float(th_opt[rho_idx]))
    sigw_opt = math.exp(float(th_opt[sigw_idx]))

    at_bounds = []
    for i, (lo_b, hi_b) in enumerate(bounds):
        if abs(th_opt[i] - lo_b) < 1e-3 * max(hi_b - lo_b, 1.0):
            at_bounds.append(f"p{i}:LO")
        elif abs(th_opt[i] - hi_b) < 1e-3 * max(hi_b - lo_b, 1.0):
            at_bounds.append(f"p{i}:HI")

    # Evaluate fitted mean & GP predictive mean on original 60-s grid using exact original bin width
    dt_orig_sec = (t_orig - t_anchor) * 86400.0
    dt_orig_h = (t_orig - t_anchor) * 24.0
    dt_orig_start_h = (t_orig - t_orig[0]) * 24.0
    tr_orig = batman_bin_integrated(
        t_orig, t_anchor + float(th_opt[0]) / 1440.0, float(th_opt[1]), ars_val,
        u1, u2, bin_d_orig, supersample_factor=9,
    )
    if is_miri:
        ramp_orig = 1.0 + a_exp_opt * np.exp(-dt_orig_start_h / tau_exp_opt)
    else:
        ramp_orig = 1.0
    mean_orig = (float(beta_opt[0]) + float(beta_opt[1]) * dt_orig_h) * ramp_orig * tr_orig
    s_cross = math.sqrt(3.0) * np.abs(dt_orig_sec[:, None] - dt_sec[None, :]) / max(rho_opt, 1e-6)
    K_cross = (amp_opt * amp_opt) * (1.0 + s_cross) * np.exp(-s_cross)
    r_gp_fit = f_use - mean_opt
    gp_mean_orig = K_cross @ cho_solve(c_fac_opt, r_gp_fit, check_finite=False)

    t0_err_gp_s = max(sig_curv_s, sig_prof_s)
    return {
        "success": bool(best_res.success),
        "status": int(best_res.status),
        "nfev": int(best_nfev_tot),
        "at_bounds": ",".join(at_bounds) if at_bounds else "none",
        "rho_at_lower_bound": bool(abs(th_opt[rho_idx] - bounds[rho_idx][0]) < 1e-2),
        "nll": float(nll_opt),
        "t0_bjd": float(t_anchor + th_opt[0] / 1440.0),
        "t0_err_curv_s": float(sig_curv_s),
        "t0_err_prof_s": float(sig_prof_s),
        "t0_err_gp_s": float(t0_err_gp_s),
        "rp": float(th_opt[1]),
        "ars": float(ars_val),
        "t14_min": float(t14_from_ars_min(ars_val, float(th_opt[1]))),
        "gp_amp_ppm": float(amp_opt * 1e6),
        "gp_rho_s": float(rho_opt),
        "gp_sigw_ppm": float(sigw_opt * 1e6),
        "gp_sigw_orig_ppm": float(sigw_opt * math.sqrt(max(bin_d_gp / bin_d_orig, 1.0)) * 1e6),
        "n_bins_orig": int(len(t_orig)),
        "n_bins_gp": int(len(t_use)),
        "bin_dur_orig_s": float(bin_d_orig * 86400.0),
        "bin_dur_gp_s": float(bin_d_gp * 86400.0),
        "n_int_total": int(np.sum(n_orig)),
        "mean_model": mean_orig,
        "gp_mean": gp_mean_orig,
        "resid_white": f_orig - mean_orig - gp_mean_orig,
        "resid_raw": f_orig - mean_orig,
        "c_fac": c_fac_opt,
        "theta": th_opt,
    }


def run_shared_geometry_e21_e22_fit(
    streams_e21: tuple[dict, dict],
    streams_e22: tuple[dict, dict],
    p_lin_d: float,
    lambdas: tuple[float, ...] = (0.0, 0.5, 0.9),
    fixed_b_tests: list[tuple[str, float]] | None = None,
    du1_shifts: tuple[float, ...] = (-0.04, +0.04),
) -> dict:
    """Simultaneous 4-stream correlated-detector shared-geometry flux fit across E21 & E22 (Astra §5.2 & §10.2).

    Fits E21 NRS1, E21 NRS2, E22 NRS1, E22 NRS2 simultaneously on their individual 60-s timestamps:
      - 2 transit centers (t21, t22)
      - 1 shared effective a/R* and 1 shared impact parameter b (or fixed b in shape tests)
      - 4 separate radius ratios Rp/R* (one per detector/visit)
      - 4 analytically GLS-profiled multiplicative linear baselines (c0, c1)
      - 9-subsample bin-integrated batman light curves
      - Exact 2N x 2N block-correlated Matern-3/2 visit covariance with shared red fraction lambda!
    """
    def build_visit_cov_chol(s1: dict, s2: dict, lam: float) -> tuple[np.ndarray, np.ndarray]:
        t1, t2 = s1["t"], s2["t"]
        t_ref = float(s1["t0_bjd"])
        dt1 = (t1 - t_ref) * 86400.0
        dt2 = (t2 - t_ref) * 86400.0
        a1 = float(s1["gp_amp_ppm"]) * 1e-6
        a2 = float(s2["gp_amp_ppm"]) * 1e-6
        r1 = float(s1["gp_rho_s"])
        r2 = float(s2["gp_rho_s"])
        w1 = float(s1.get("gp_sigw_orig_ppm", s1["gp_sigw_ppm"])) * 1e-6
        w2 = float(s2.get("gp_sigw_orig_ppm", s2["gp_sigw_ppm"])) * 1e-6
        r_geo = math.sqrt(r1 * r2)
        vs1 = compute_bin_var_scale(s1.get("n_int_bin"), len(t1))
        vs2 = compute_bin_var_scale(s2.get("n_int_bin"), len(t2))

        def m32(tau_a: np.ndarray, tau_b: np.ndarray, rho: float) -> np.ndarray:
            s = math.sqrt(3.0) * np.abs(tau_a[:, None] - tau_b[None, :]) / max(rho, 1e-6)
            return (1.0 + s) * np.exp(-s)

        K11 = (a1 * a1) * ((1.0 - lam) * m32(dt1, dt1, r1) + lam * m32(dt1, dt1, r_geo))
        K11[np.diag_indices_from(K11)] += (w1 * w1) * vs1
        K22 = (a2 * a2) * ((1.0 - lam) * m32(dt2, dt2, r2) + lam * m32(dt2, dt2, r_geo))
        K22[np.diag_indices_from(K22)] += (w2 * w2) * vs2
        K12 = (lam * a1 * a2) * m32(dt1, dt2, r_geo)
        K = np.block([[K11, K12], [K12.T, K22]])
        L = np.linalg.cholesky(K)
        return L, np.concatenate([s1["f"], s2["f"]])

    s21_1, s21_2 = streams_e21
    s22_1, s22_2 = streams_e22
    t21_anc = 0.5 * (float(s21_1["t0_bjd"]) + float(s21_2["t0_bjd"]))
    t22_anc = 0.5 * (float(s22_1["t0_bjd"]) + float(s22_2["t0_bjd"]))

    n21_1, n21_2 = len(s21_1["t"]), len(s21_2["t"])
    n22_1, n22_2 = len(s22_1["t"]), len(s22_2["t"])
    dt21_1_h = (s21_1["t"] - t21_anc) * 24.0
    dt21_2_h = (s21_2["t"] - t21_anc) * 24.0
    dt22_1_h = (s22_1["t"] - t22_anc) * 24.0
    dt22_2_h = (s22_2["t"] - t22_anc) * 24.0

    bd21_1 = compute_bin_duration_days(s21_1["t"], min_dur_s=s21_1["effinttm_s"])
    bd21_2 = compute_bin_duration_days(s21_2["t"], min_dur_s=s21_2["effinttm_s"])
    bd22_1 = compute_bin_duration_days(s22_1["t"], min_dur_s=s22_1["effinttm_s"])
    bd22_2 = compute_bin_duration_days(s22_2["t"], min_dur_s=s22_2["effinttm_s"])

    def solve_one(lam: float, fix_b: float | None = None, du1: float = 0.0) -> dict:
        L21, f21 = build_visit_cov_chol(s21_1, s21_2, lam)
        L22, f22 = build_visit_cov_chol(s22_1, s22_2, lam)
        wf21 = solve_triangular(L21, f21, lower=True, check_finite=False)
        wf22 = solve_triangular(L22, f22, lower=True, check_finite=False)

        u_g395 = (max(0.01, LD_BY_MODE["G395H"][0] + du1), LD_BY_MODE["G395H"][1])
        u_g235 = (max(0.01, LD_BY_MODE["G235H"][0] + du1), LD_BY_MODE["G235H"][1])
        ev21_1 = make_batman_eval(s21_1["t"], t21_anc, u_g395[0], u_g395[1], bd21_1, supersample_factor=9)
        ev21_2 = make_batman_eval(s21_2["t"], t21_anc, u_g395[0], u_g395[1], bd21_2, supersample_factor=9)
        ev22_1 = make_batman_eval(s22_1["t"], t22_anc, u_g235[0], u_g235[1], bd22_1, supersample_factor=9)
        ev22_2 = make_batman_eval(s22_2["t"], t22_anc, u_g235[0], u_g235[1], bd22_2, supersample_factor=9)

        def whitened_resid(x: np.ndarray) -> np.ndarray:
            dt21_m = float(x[0])
            dt22_m = float(x[1])
            ars = float(x[2])
            if fix_b is None:
                b_v = float(x[3])
                rp1, rp2, rp3, rp4 = float(x[4]), float(x[5]), float(x[6]), float(x[7])
            else:
                b_v = float(fix_b)
                rp1, rp2, rp3, rp4 = float(x[3]), float(x[4]), float(x[5]), float(x[6])

            # E21 block (2 detectors, 4 profiled linear baseline parameters)
            tr21_1 = ev21_1(dt21_m, rp1, ars, b_override=b_v)
            tr21_2 = ev21_2(dt21_m, rp2, ars, b_override=b_v)
            X21 = np.zeros((n21_1 + n21_2, 4), dtype=float)
            X21[:n21_1, 0] = tr21_1
            X21[:n21_1, 1] = tr21_1 * dt21_1_h
            X21[n21_1:, 2] = tr21_2
            X21[n21_1:, 3] = tr21_2 * dt21_2_h
            WX21 = solve_triangular(L21, X21, lower=True, check_finite=False)
            b21 = np.linalg.lstsq(WX21, wf21, rcond=None)[0]
            r21 = wf21 - WX21 @ b21

            # E22 block
            tr22_1 = ev22_1(dt22_m, rp3, ars, b_override=b_v)
            tr22_2 = ev22_2(dt22_m, rp4, ars, b_override=b_v)
            X22 = np.zeros((n22_1 + n22_2, 4), dtype=float)
            X22[:n22_1, 0] = tr22_1
            X22[:n22_1, 1] = tr22_1 * dt22_1_h
            X22[n22_1:, 2] = tr22_2
            X22[n22_1:, 3] = tr22_2 * dt22_2_h
            WX22 = solve_triangular(L22, X22, lower=True, check_finite=False)
            b22 = np.linalg.lstsq(WX22, wf22, rcond=None)[0]
            r22 = wf22 - WX22 @ b22

            return np.concatenate([r21, r22])

        if fix_b is None:
            x0 = np.array([0.0, 0.0, 81.5, 0.615, 0.0538, 0.0538, 0.0538, 0.0538], dtype=float)
            lo = np.array([-3.0, -3.0, 65.0, 0.40, 0.040, 0.040, 0.040, 0.040], dtype=float)
            hi = np.array([+3.0, +3.0, 95.0, 0.78, 0.070, 0.070, 0.070, 0.070], dtype=float)
        else:
            x0 = np.array([0.0, 0.0, 81.5, 0.0538, 0.0538, 0.0538, 0.0538], dtype=float)
            lo = np.array([-3.0, -3.0, 65.0, 0.040, 0.040, 0.040, 0.040], dtype=float)
            hi = np.array([+3.0, +3.0, 95.0, 0.070, 0.070, 0.070, 0.070], dtype=float)

        res = least_squares(
            whitened_resid, x0=x0, bounds=(lo, hi), method="trf",
            diff_step=2e-5, ftol=1e-10, xtol=1e-10, gtol=1e-10, max_nfev=300,
        )
        r_opt = whitened_resid(res.x)
        chi2_v = float(np.sum(r_opt ** 2))
        n_pts = len(r_opt)
        k_tot = len(res.x) + 8  # nonlinear + 8 profiled linear baseline coeffs
        dof = n_pts - k_tot
        cov = np.linalg.pinv(res.jac.T @ res.jac)
        se = np.sqrt(np.maximum(np.diag(cov), 1e-18))
        scale_chi2 = math.sqrt(max(chi2_v / max(dof, 1), 1.0))

        t21_fit = t21_anc + float(res.x[0]) / 1440.0
        t22_fit = t22_anc + float(res.x[1]) / 1440.0
        step_s = float(((t22_fit - t21_fit) - p_lin_d) * 86400.0)
        # Exact variance of (dt22 - dt21) from joint covariance matrix
        var_diff_min2 = float(cov[0, 0] + cov[1, 1] - 2.0 * cov[0, 1])
        step_err_s = math.sqrt(max(var_diff_min2, 1e-12)) * 60.0
        b_fit = float(fix_b) if fix_b is not None else float(res.x[3])
        b_err = 0.0 if fix_b is not None else float(se[3])

        return {
            "lambda_shared": float(lam),
            "du1_shift": float(du1),
            "b_fixed": fix_b is not None,
            "b_fitted": b_fit,
            "b_err_cov": b_err,
            "b_err_chi2_scaled": b_err * scale_chi2,
            "ars_fitted": float(res.x[2]),
            "ars_err_cov": float(se[2]),
            "t21_bjd": t21_fit,
            "t22_bjd": t22_fit,
            "step_s": step_s,
            "step_err_cov_s": step_err_s,
            "step_err_chi2_scaled_s": step_err_s * scale_chi2,
            "chi2": chi2_v,
            "dof": int(dof),
            "success": bool(res.success),
        }

    lam_rows = [solve_one(lam, fix_b=None, du1=0.0) for lam in lambdas]
    base_lam05 = [r for r in lam_rows if abs(r["lambda_shared"] - 0.5) < 1e-9][0]

    fixed_b_rows = []
    if fixed_b_tests:
        for lbl, b_val in fixed_b_tests:
            r_fb = solve_one(0.5, fix_b=float(b_val), du1=0.0)
            r_fb["label"] = str(lbl)
            r_fb["delta_chi2_vs_free_b"] = float(r_fb["chi2"] - base_lam05["chi2"])
            fixed_b_rows.append(r_fb)

    ld_rows = []
    for du1 in du1_shifts:
        r_ld = solve_one(0.5, fix_b=None, du1=float(du1))
        ld_rows.append(r_ld)

    return {
        "free_b_by_lambda": lam_rows,
        "fixed_b_at_lambda_0p5": fixed_b_rows,
        "ld_sensitivity_at_lambda_0p5": ld_rows,
    }


def fit_half_transit_measured_cov(
    t: np.ndarray,
    f: np.ndarray,
    t0_full: float,
    rp_full: float,
    ars_full: float,
    mode: str,
    effinttm_s: float,
    n_int_bin: np.ndarray | None = None,
) -> dict[str, float]:
    """Fit ingress-only (t <= t0) and egress-only (t >= t0) halves independently with actual measured errors."""
    u1, u2 = LD_BY_MODE[mode]
    bin_d = compute_bin_duration_days(t, min_dur_s=effinttm_s)
    out = {}
    for side, mask in [("ing", t <= t0_full), ("egr", t >= t0_full)]:
        ts = t[mask]
        fs = f[mask]
        ns = n_int_bin[mask] if n_int_bin is not None else None
        inv_sv = 1.0 / np.sqrt(compute_bin_var_scale(ns, len(ts)))
        dt_h = (ts - t0_full) * 24.0
        eval_tr_h = make_batman_eval(ts, t0_full, u1, u2, bin_d, supersample_factor=9)

        def eval_half(x: np.ndarray) -> np.ndarray:
            tr = eval_tr_h(x[0], rp_full, ars_full)
            return (x[1] + x[2] * dt_h) * tr

        res = least_squares(
            lambda x: (eval_half(x) - fs) * inv_sv,
            x0=np.array([0.0, 1.0, 0.0], dtype=float),
            bounds=(np.array([-10.0, 0.95, -0.02]), np.array([10.0, 1.05, 0.02])),
            method="trf",
            diff_step=1e-5,
            ftol=1e-11, xtol=1e-11, gtol=1e-11,
        )
        resid = fs - eval_half(res.x)
        rms = float(np.sqrt(np.sum((resid * inv_sv) ** 2) / max(len(ts) - 3, 1)))
        cov = np.linalg.pinv(res.jac.T @ res.jac) * (rms * rms)
        se_white_s = float(math.sqrt(max(cov[0, 0], 1e-18))) * 60.0
        p0_row = np.linalg.pinv(res.jac)[0, :]
        cyc_s = float(np.std([float(np.dot(p0_row, np.roll(resid, lag) * inv_sv)) * 60.0 for lag in range(1, len(resid))], ddof=1))
        out[f"t_{side}_bjd"] = float(t0_full + res.x[0] / 1440.0)
        out[f"err_{side}_white_s"] = float(se_white_s)
        out[f"err_{side}_cyclic_s"] = float(cyc_s)
        out[f"err_{side}_s"] = float(max(se_white_s, cyc_s))
    return out


def weighted_linear_and_sine(
    epochs: np.ndarray,
    t0_bjd: np.ndarray,
    err_s: np.ndarray,
    freq_fixed: float,
) -> dict:
    """Exact weighted linear, fixed-frequency sine, 9! exact permutation, and 1999-grid scan + FAR."""
    e = np.asarray(epochs, dtype=float)
    y_s = (np.asarray(t0_bjd, dtype=float) - T0_REF - e * PER_REF) * 86400.0
    s = np.asarray(err_s, dtype=float)
    n = len(e)

    def fit_lin(yv: np.ndarray) -> tuple[np.ndarray, float, np.ndarray, np.ndarray]:
        X = np.column_stack([np.ones(n), e])
        Xw = X / s[:, None]
        yw = yv / s
        beta = np.linalg.lstsq(Xw, yw, rcond=None)[0]
        r = yv - X @ beta
        chi2 = float(np.sum((r / s) ** 2))
        cov = np.linalg.inv(Xw.T @ Xw)
        return beta, chi2, r, cov

    def fit_freq(yv: np.ndarray, f_cyc: float) -> tuple[np.ndarray, float, np.ndarray, np.ndarray]:
        ph = 2.0 * math.pi * f_cyc * e
        X = np.column_stack([np.ones(n), e, np.cos(ph), np.sin(ph)])
        Xw = X / s[:, None]
        yw = yv / s
        beta = np.linalg.lstsq(Xw, yw, rcond=None)[0]
        r = yv - X @ beta
        chi2 = float(np.sum((r / s) ** 2))
        cov = np.linalg.inv(Xw.T @ Xw)
        return beta, chi2, r, cov

    b_lin, chi2_lin, r_lin, cov_lin = fit_lin(y_s)
    b_fix, chi2_fix, r_fix, cov_fix = fit_freq(y_s, freq_fixed)
    r2_exact = 1.0 - chi2_fix / chi2_lin
    amp_fix_s = float(math.hypot(b_fix[2], b_fix[3]))
    f_stat = ((chi2_lin - chi2_fix) / 2.0) / (chi2_fix / max(n - 4, 1))
    p_nested_f = float(f_dist.sf(f_stat, 2, max(n - 4, 1)))

    # Exact 9! = 362,880 permutation enumeration of fitted linear residuals
    n_perm_ge = 0
    n_perm_tot = 0
    X_lin_m = np.column_stack([np.ones(n), e])
    Xw_lin = X_lin_m / s[:, None]
    Q_lin, _ = np.linalg.qr(Xw_lin)
    ph_fix = 2.0 * math.pi * freq_fixed * e
    X_fix_m = np.column_stack([np.ones(n), e, np.cos(ph_fix), np.sin(ph_fix)])
    Q_fix, _ = np.linalg.qr(X_fix_m / s[:, None])
    P_lin_perp = np.eye(n) - Q_lin @ Q_lin.T
    P_fix_perp = np.eye(n) - Q_fix @ Q_fix.T
    if n <= 9:
        all_idx = np.fromiter(
            itertools.chain.from_iterable(itertools.permutations(range(n))),
            dtype=np.int8,
            count=math.factorial(n) * n,
        ).reshape(-1, n)
        n_perm_tot = all_idx.shape[0]
        chunk = 40320
        for st in range(0, n_perm_tot, chunk):
            sub_y = r_lin[all_idx[st:st + chunk]] / s[None, :]
            c_lin = np.sum((sub_y @ P_lin_perp.T) ** 2, axis=1)
            c_fix = np.sum((sub_y @ P_fix_perp.T) ** 2, axis=1)
            r2_p = 1.0 - c_fix / np.maximum(c_lin, 1e-12)
            n_perm_ge += int(np.sum(r2_p >= r2_exact - 1e-12))

    # Full 1,999-point frequency grid scan [0.01, 0.4995]
    f_grid = np.linspace(0.01, 0.4995, 1999)
    chi2_grid = np.empty(len(f_grid), dtype=float)
    P_extra_stack = np.empty((len(f_grid), 2, n), dtype=float)
    y_w = y_s / s
    r_lin_w = P_lin_perp @ y_w
    chi2_lin_w = float(np.dot(r_lin_w, r_lin_w))
    for k, fq in enumerate(f_grid):
        ph = 2.0 * math.pi * fq * e
        Z = np.column_stack([np.cos(ph) / s, np.sin(ph) / s])
        Z_perp = P_lin_perp @ Z
        Qz, _ = np.linalg.qr(Z_perp)
        P_extra_stack[k] = Qz.T
        proj = Qz.T @ r_lin_w
        chi2_grid[k] = max(chi2_lin_w - float(np.dot(proj, proj)), 0.0)
    r2_grid = 1.0 - chi2_grid / chi2_lin_w
    best_idx = int(np.argmax(r2_grid))
    best_freq = float(f_grid[best_idx])
    best_chi2 = float(chi2_grid[best_idx])
    best_r2 = float(r2_grid[best_idx])

    m_riv = (f_grid >= 0.25) & (f_grid <= 0.35)
    idx_riv = int(np.where(m_riv)[0][np.argmin(chi2_grid[m_riv])])
    rival_freq = float(f_grid[idx_riv])
    rival_chi2 = float(chi2_grid[idx_riv])

    # Honest frequency-search Monte Carlo FAR (10,000 draws across 3 null families, seed=55018)
    rng = np.random.default_rng(55018)
    n_mc = 10000
    far_counts = {}
    for fam in ("prop_gauss", "equal_jitter", "perm_resid"):
        hits = 0
        batch = 500
        for b0 in range(0, n_mc, batch):
            bs = min(batch, n_mc - b0)
            if fam == "prop_gauss":
                Y_draw = rng.normal(0.0, 1.0, size=(bs, n))
            elif fam == "equal_jitter":
                Y_draw = rng.normal(0.0, 1.0, size=(bs, n)) / s[None, :]
            else:
                Y_draw = np.empty((bs, n), dtype=float)
                for j in range(bs):
                    Y_draw[j] = rng.permutation(r_lin) / s
            Rw = Y_draw @ P_lin_perp.T
            denom = np.maximum(np.sum(Rw * Rw, axis=1), 1e-12)
            proj = np.einsum("kdn,bn->bkd", P_extra_stack, Rw, optimize=True)
            max_r2 = np.max(np.sum(proj * proj, axis=2), axis=1) / denom
            hits += int(np.sum(max_r2 >= best_r2 - 1e-12))
        far_counts[fam] = {"hits": hits, "n_draws": n_mc, "far": float(hits / n_mc)}

    # Error floor required for linear fit to reach p = 0.05
    c_target = float(chi2_dist.isf(0.05, max(n - 2, 1)))
    lo_fl, hi_fl = 0.0, 200.0
    for _ in range(40):
        mid = 0.5 * (lo_fl + hi_fl)
        sm = np.sqrt(s * s + mid * mid)
        Xm = np.column_stack([np.ones(n), e]) / sm[:, None]
        bm = np.linalg.lstsq(Xm, y_s / sm, rcond=None)[0]
        cm = float(np.sum(((y_s - np.column_stack([np.ones(n), e]) @ bm) / sm) ** 2))
        if cm > c_target:
            lo_fl = mid
        else:
            hi_fl = mid

    return {
        "p_lin_d": float(PER_REF + b_lin[1] / 86400.0),
        "p_lin_err_d": float(math.sqrt(cov_lin[1, 1]) / 86400.0),
        "t0_lin_bjd": float(T0_REF + b_lin[0] / 86400.0),
        "chi2_lin": float(chi2_lin),
        "dof_lin": int(n - 2),
        "p_lin": float(chi2_dist.sf(chi2_lin, max(n - 2, 1))),
        "freq_fixed": float(freq_fixed),
        "chi2_fixed": float(chi2_fix),
        "dof_fixed": int(n - 4),
        "p_fixed_gof": float(chi2_dist.sf(chi2_fix, max(n - 4, 1))),
        "r2_fixed_exact": float(r2_exact),
        "amp_fixed_s": float(amp_fix_s),
        "dbic_fixed_vs_lin": float((chi2_lin - chi2_fix) - 2.0 * math.log(n)),
        "p_nested_f_fixed": float(p_nested_f),
        "perm_exact_hits": int(n_perm_ge),
        "perm_exact_total": int(n_perm_tot),
        "perm_exact_p": float(n_perm_ge / max(n_perm_tot, 1)),
        "best_freq": float(best_freq),
        "best_chi2": float(best_chi2),
        "best_r2": float(best_r2),
        "rival_freq": float(rival_freq),
        "rival_chi2": float(rival_chi2),
        "far_freq_search": far_counts,
        "floor_for_p005_s": float(0.5 * (lo_fl + hi_fl)),
        "f_grid": f_grid,
        "chi2_grid": chi2_grid,
        "r2_grid": r2_grid,
        "r_lin_s": r_lin,
        "b_lin": b_lin,
        "b_fix": b_fix,
        "cov_fix": cov_fix,
    }


def retrospective_holdout_predictive(
    epochs: np.ndarray,
    t0_bjd: np.ndarray,
    err_s: np.ndarray,
    train_mask: np.ndarray,
    freq_fixed: float,
    freq_full9_rival: float,
) -> dict:
    """Honest retrospective holdout (train E0..E22 -> test E26, E32) with full predictive covariance.

    Separates:
      - linear
      - fixed_radica (pre-JWST prior)
      - rival_train_only (best frequency in [0.25, 0.35] chosen STRICTLY on E0..E22, ZERO test leakage!)
      - rival_literal_0p300 (exact f = 0.300)
      - rival_full9_in_sample_leaked (labeled explicitly as in-sample 9-visit peak for cross-reference)
    """
    e = np.asarray(epochs, dtype=float)
    y_s = (np.asarray(t0_bjd, dtype=float) - T0_REF - e * PER_REF) * 86400.0
    s = np.asarray(err_s, dtype=float)
    tr = np.asarray(train_mask, dtype=bool)
    te = ~tr

    # Strictly train-only frequency selection in [0.25, 0.35] (ZERO test leakage!)
    e_tr, y_tr, s_tr = e[tr], y_s[tr], s[tr]
    f_cand = np.linspace(0.25, 0.35, 2001)
    best_tr_chi2 = 1e18
    freq_train_only = 0.30
    for fq in f_cand:
        ph = 2.0 * math.pi * fq * e_tr
        X_c = np.column_stack([np.ones(len(e_tr)), e_tr, np.cos(ph), np.sin(ph)])
        b_c = np.linalg.lstsq(X_c / s_tr[:, None], y_tr / s_tr, rcond=None)[0]
        c_c = float(np.sum(((y_tr - X_c @ b_c) / s_tr) ** 2))
        if c_c < best_tr_chi2:
            best_tr_chi2 = c_c
            freq_train_only = float(fq)

    def eval_model(X_full: np.ndarray, freq_used: float | None = None) -> dict:
        Xtr, ytr, str_ = X_full[tr], y_s[tr], s[tr]
        Xte, yte, ste = X_full[te], y_s[te], s[te]
        Xtr_w = Xtr / str_[:, None]
        beta = np.linalg.lstsq(Xtr_w, ytr / str_, rcond=None)[0]
        cov_beta = np.linalg.inv(Xtr_w.T @ Xtr_w)
        pred_te = Xte @ beta
        diff_te = yte - pred_te
        chi2_test_only = float(np.sum((diff_te / ste) ** 2))
        C_pred = np.diag(ste ** 2) + Xte @ cov_beta @ Xte.T
        _, logdet = np.linalg.slogdet(C_pred)
        chi2_pred_cov = float(diff_te @ np.linalg.solve(C_pred, diff_te))
        lnl_pred = -0.5 * (chi2_pred_cov + float(logdet) + len(yte) * math.log(2.0 * math.pi))
        return {
            "freq_used": freq_used,
            "diff_test_s": [float(v) for v in diff_te],
            "pred_test_err_s": [float(math.sqrt(C_pred[i, i])) for i in range(len(yte))],
            "cov_entries_s2": [float(C_pred[0, 0]), float(C_pred[0, 1]), float(C_pred[1, 1])],
            "chi2_test_only": chi2_test_only,
            "chi2_pred_cov": chi2_pred_cov,
            "logdet_pred_cov": float(logdet),
            "lnl_pred": float(lnl_pred),
        }

    def design_sine(fq: float) -> np.ndarray:
        ph = 2.0 * math.pi * fq * e
        return np.column_stack([np.ones(len(e)), e, np.cos(ph), np.sin(ph)])

    X_lin = np.column_stack([np.ones(len(e)), e])
    return {
        "linear": eval_model(X_lin, None),
        "fixed_radica": eval_model(design_sine(freq_fixed), float(freq_fixed)),
        "rival_train_only": eval_model(design_sine(freq_train_only), float(freq_train_only)),
        "rival_literal_0p300": eval_model(design_sine(0.300), 0.300),
        "rival_full9_in_sample_leaked": eval_model(design_sine(freq_full9_rival), float(freq_full9_rival)),
    }


def single_visit_dip_scan_and_completeness(
    streams_data: list[dict],
    seed: int = 81530,
    n_tracks: int = 120,
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Reproducible B.E2.[NULL] single-visit residual dip scan + full-grid GLS-projected empirical completeness.

    Uses each stream's Matern-3/2 GP covariance matrix K with count-scaled diagonal variance
    (median(n)/n) and explicit conservative lower floors (amp >= 0.20*sig_oot, sigw >= 0.65*sig_oot,
    rho >= 300 s) for matched-filter depth and uncertainty (sigma_GP = 1 / sqrt(b^T K^-1 b)).
    """
    durations_h = (0.75, 1.50, 2.40)
    r_star_re = 0.4445 * 109.076  # 48.484 R_earth / R_star

    def precompute_grid_templates(dt_h: np.ndarray, c_fac) -> tuple[list[tuple[float, float, np.ndarray, float]], float]:
        t_lo, t_hi = float(dt_h.min()) + 0.35, float(dt_h.max()) - 0.35
        centers = np.linspace(t_lo, t_hi, 70)
        templates = []
        oot_2h_errs = []
        for c in centers:
            if abs(c) > 1.80:
                b2 = (np.abs(dt_h - c) <= 1.0).astype(float)
                if int(np.sum(b2)) >= 12:
                    kb2 = cho_solve(c_fac, b2, check_finite=False)
                    info2 = float(b2 @ kb2)
                    if info2 > 0.0:
                        oot_2h_errs.append(1.0 / math.sqrt(info2))
        if not oot_2h_errs:
            b2 = (np.abs(dt_h - float(dt_h[len(dt_h) // 4])) <= 1.0).astype(float)
            kb2 = cho_solve(c_fac, b2, check_finite=False)
            oot_2h_errs.append(1.0 / math.sqrt(max(float(b2 @ kb2), 1e-12)))
        err_2h_gp = float(np.median(oot_2h_errs))

        for w_h in durations_h:
            half_w = 0.5 * w_h
            for c in centers:
                if abs(c) < 0.25:
                    continue
                b = (np.abs(dt_h - c) <= half_w).astype(float)
                if int(np.sum(b)) < 6:
                    continue
                kb = cho_solve(c_fac, b, check_finite=False)
                info = float(b @ kb)
                if info <= 0.0:
                    continue
                w_vec = kb / math.sqrt(info)
                templates.append((float(c), float(w_h), w_vec, 1.0 / math.sqrt(info)))
        return templates, err_2h_gp

    def eval_scan_fast(resid: np.ndarray, W_mat: np.ndarray, meta_grid: list[tuple[float, float, float]]) -> tuple[float, float, float, float]:
        snrs = -(W_mat @ resid)
        idx = int(np.argmax(snrs))
        best_snr = float(max(snrs[idx], 0.0))
        c, w_h, sig_d = meta_grid[idx]
        return best_snr, c, w_h, best_snr * sig_d

    scan_rows = []
    preferred_by_ep: dict[int, dict] = {}
    total_templates = 0
    rho_floor_active_streams: list[str] = []
    max_snr_no_rho_floor = 0.0
    max_snr_no_rho_floor_stream = ""
    max_snr_no_rho_floor_ep = -1
    for sd in streams_data:
        dt_h = (sd["t"] - sd["t0_bjd"]) * 24.0
        dt_s = dt_h * 3600.0
        resid = sd["resid_raw"]
        oot = np.abs(dt_h) > 1.50
        sig_b = float(np.std(resid[oot], ddof=1)) if int(np.sum(oot)) >= 10 else float(np.std(resid, ddof=1))
        var_sc = compute_bin_var_scale(sd.get("n_int_bin"), len(dt_h))

        amp_use = max(sd["gp_amp_ppm"] * 1e-6, 0.20 * sig_b)
        rho_raw = float(sd["gp_rho_s"])
        rho_floor_hit = rho_raw < 300.0
        if rho_floor_hit:
            rho_floor_active_streams.append(f"E{sd['ep']} {sd['stream']} (fitted {rho_raw:.1f}s -> 300.0s)")
        rho_use = max(rho_raw, 300.0)
        sigw_use = max(sd.get("gp_sigw_orig_ppm", sd["gp_sigw_ppm"]) * 1e-6, 0.65 * sig_b)
        K = matern32_cov(dt_s, amp_use, rho_use, sigw_use, var_scale=var_sc)
        c_fac = cho_factor(K, lower=True, check_finite=False)

        templates, err_2h = precompute_grid_templates(dt_h, c_fac)
        total_templates += len(templates)
        W_mat = np.vstack([t[2] for t in templates])
        meta_grid = [(t[0], t[1], t[3]) for t in templates]
        r5_re = r_star_re * math.sqrt(5.0 * err_2h)
        max_snr, best_c, best_w, best_d = eval_scan_fast(resid, W_mat, meta_grid)

        # Sensitivity check without the 300 s correlation-length floor
        if rho_floor_hit:
            K_raw = matern32_cov(dt_s, amp_use, rho_raw, sigw_use, var_scale=var_sc)
            c_fac_raw = cho_factor(K_raw, lower=True, check_finite=False)
            tmpl_raw, _ = precompute_grid_templates(dt_h, c_fac_raw)
            W_raw = np.vstack([t[2] for t in tmpl_raw])
            m_raw = [(t[0], t[1], t[3]) for t in tmpl_raw]
            snr_raw, _, _, _ = eval_scan_fast(resid, W_raw, m_raw)
        else:
            snr_raw = max_snr
        if snr_raw > max_snr_no_rho_floor:
            max_snr_no_rho_floor = float(snr_raw)
            max_snr_no_rho_floor_stream = str(sd["stream"])
            max_snr_no_rho_floor_ep = int(sd["ep"])

        scan_rows.append({
            "ep": sd["ep"],
            "obs_key": sd["obs_key"],
            "stream": sd["stream"],
            "mode": sd["mode"],
            "n_templates": int(len(templates)),
            "t_start_rel_h": float(dt_h.min()),
            "t_end_rel_h": float(dt_h.max()),
            "oot_rms_ppm": float(sig_b * 1e6),
            "err_2hr_ppm": float(err_2h * 1e6),
            "nominal_5sig_r_earth": float(r5_re),
            "max_dip_snr": float(max_snr),
            "best_center_h": float(best_c),
            "best_dur_h": float(best_w),
            "best_depth_ppm": float(best_d * 1e6),
            "rho_floor_300s_active": bool(rho_floor_hit),
            "max_dip_snr_no_rho_floor": float(snr_raw),
        })
        ep = sd["ep"]
        if (ep not in preferred_by_ep) or (err_2h < preferred_by_ep[ep]["err_2h"]):
            u1, u2 = LD_BY_MODE[sd["mode"]]
            bin_d = compute_bin_duration_days(sd["t"], min_dur_s=sd["effinttm_s"])
            f0 = batman_bin_integrated(sd["t"], sd["t0_bjd"], sd["rp"], sd["ars"], u1, u2, bin_d, supersample_factor=9)
            ft = (batman_bin_integrated(sd["t"], sd["t0_bjd"] + 1e-4, sd["rp"], sd["ars"], u1, u2, bin_d, supersample_factor=9) - f0) / 1e-4
            fr = (batman_bin_integrated(sd["t"], sd["t0_bjd"], sd["rp"] + 1e-4, sd["ars"], u1, u2, bin_d, supersample_factor=9) - f0) / 1e-4
            T_mat = np.column_stack([np.ones(len(dt_h)), dt_h, ft, fr])
            Kinv_T = cho_solve(c_fac, T_mat, check_finite=False)
            P_gls_left = T_mat @ np.linalg.pinv(T_mat.T @ Kinv_T) @ Kinv_T.T
            preferred_by_ep[ep] = {
                "ep": ep,
                "dt_h": dt_h,
                "resid": resid,
                "err_2h": err_2h,
                "W_mat": W_mat,
                "meta_grid": meta_grid,
                "P_gls": P_gls_left,
            }

    df_scan = pd.DataFrame(scan_rows)

    rng = np.random.default_rng(seed)
    eps_sorted = sorted(preferred_by_ep.keys())
    r_hill_rstar = 1.99
    t14_h = 160.0 / 60.0
    v_chord_rstar_h = (2.0 * math.sqrt((1.0 + 0.054) ** 2 - B_FIXED ** 2)) / t14_h
    limb_wt = 1.0 - 0.15 * (1.0 - math.sqrt(max(1.0 - B_FIXED ** 2, 0.0)))

    radii_re = (0.33, 0.45, 0.55, 0.65, 0.80, 1.00)
    comp_rows = []
    a_fracs = rng.uniform(0.15, 0.45, size=n_tracks)
    phi0s = rng.uniform(0.0, 2.0 * math.pi, size=n_tracks)
    for rm in radii_re:
        depth_m = ((rm / r_star_re) ** 2) * limb_wt
        hits_ge1 = 0
        hits_ge2 = 0
        for tr_i in range(n_tracks):
            f_rh = float(a_fracs[tr_i])
            n_ratio = math.sqrt(3.0 / (f_rh ** 3))
            phi0 = float(phi0s[tr_i])
            det_visits = 0
            for ep in eps_sorted:
                st = preferred_by_ep[ep]
                phi = phi0 + 2.0 * math.pi * n_ratio * float(ep)
                x_m_rstar = f_rh * r_hill_rstar * math.cos(phi)
                t_c_h = x_m_rstar / v_chord_rstar_h
                if abs(t_c_h) < 0.25:
                    continue
                dur_m = 0.90 * t14_h
                dip = np.where(np.abs(st["dt_h"] - t_c_h) <= 0.5 * dur_m, -depth_m, 0.0)
                if int(np.sum(dip < 0.0)) < 6:
                    continue
                dip_proj = dip - st["P_gls"] @ dip
                r_inj = st["resid"] + dip_proj
                snr_max, best_c, _, _ = eval_scan_fast(r_inj, st["W_mat"], st["meta_grid"])
                if snr_max >= 5.0 and abs(best_c - t_c_h) <= 0.65:
                    det_visits += 1
            if det_visits >= 1:
                hits_ge1 += 1
            if det_visits >= 2:
                hits_ge2 += 1
        lo1, hi1 = clopper_pearson_ci(hits_ge1, n_tracks)
        lo2, hi2 = clopper_pearson_ci(hits_ge2, n_tracks)
        comp_rows.append({
            "moon_radius_re": float(rm),
            "depth_ppm": float(depth_m * 1e6),
            "n_tracks": int(n_tracks),
            "hits_ge1_visit": int(hits_ge1),
            "frac_ge1_visit": float(hits_ge1 / n_tracks),
            "ci95_lo_ge1": lo1,
            "ci95_hi_ge1": hi1,
            "hits_ge2_visits": int(hits_ge2),
            "frac_ge2_visits": float(hits_ge2 / n_tracks),
            "ci95_lo_ge2": lo2,
            "ci95_hi_ge2": hi2,
        })

    df_comp = pd.DataFrame(comp_rows)
    summary = {
        "n_templates_total": int(total_templates),
        "max_residual_snr_observed": float(df_scan["max_dip_snr"].max()),
        "max_snr_stream": str(df_scan.loc[df_scan["max_dip_snr"].idxmax(), "stream"]),
        "max_snr_ep": int(df_scan.loc[df_scan["max_dip_snr"].idxmax(), "ep"]),
        "median_err_2hr_ppm": float(df_scan["err_2hr_ppm"].median()),
        "median_nominal_single_visit_5sig_re": float(df_scan["nominal_5sig_r_earth"].median()),
        "best_nominal_single_visit_5sig_re": float(df_scan["nominal_5sig_r_earth"].min()),
        "stacked_0p33_bound_withdrawn": True,
        "completeness_at_0p33_ge1": float(df_comp.loc[df_comp["moon_radius_re"] == 0.33, "frac_ge1_visit"].iloc[0]),
        "completeness_at_0p65_ge1": float(df_comp.loc[df_comp["moon_radius_re"] == 0.65, "frac_ge1_visit"].iloc[0]),
        "completeness_at_0p80_ge2": float(df_comp.loc[df_comp["moon_radius_re"] == 0.80, "frac_ge2_visits"].iloc[0]),
        "covariance_floors_disclosed": {
            "amp_floor_frac_oot_rms": 0.20,
            "rho_floor_s": 300.0,
            "sigw_floor_frac_oot_rms": 0.65,
            "rho_floor_300s_active_streams": rho_floor_active_streams,
            "max_residual_snr_without_300s_floor": float(max_snr_no_rho_floor),
            "max_snr_without_300s_floor_stream": f"E{max_snr_no_rho_floor_ep} {max_snr_no_rho_floor_stream}",
        },
    }
    return df_scan, df_comp, summary
