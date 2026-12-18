"""Controlled synthetic timing/drift/activity injection suite and conditional
3x3 (E44, E48, E55) frozen 2027-2028 prospective forecast & scoring protocol
for K2-18 b (p2_bundle_v6).

Pure offline NumPy/SciPy/Astropy/batman implementation (zero network imports).
"""
from __future__ import annotations

import math

import astropy.coordinates as coord
import astropy.units as u
import numpy as np
import pandas as pd
from astropy.time import Time

from nbody3d_solver import (
    P_B_NOM,
    T0_ANCHOR_REF,
    compute_rank_split_rhat_ess,
    evaluate_3body_state,
)
from photometry_engine import (
    B_FIXED,
    LD_BY_MODE,
    PER_REF,
    T0_REF,
    batman_bin_integrated,
    clopper_pearson_ci,
    compute_bin_duration_days,
    compute_bin_var_scale,
    fit_stream_white,
    matern32_cov,
)

K218_COORD = coord.SkyCoord(172.560141 * u.deg, 7.5878315 * u.deg, frame="icrs")
H_PLANCK = 6.62607015e-34
C_LIGHT = 299792458.0
K_BOLTZ = 1.380649e-23


def planck_spot_contrast(wl_um: float, t_star: float = 3457.0, t_spot: float = 2950.0) -> float:
    """Blackbody contrast 1 - B_lambda(T_spot) / B_lambda(T_star) at wavelength wl_um."""
    lam = wl_um * 1e-6
    x_s = (H_PLANCK * C_LIGHT) / (lam * K_BOLTZ * t_star)
    x_p = (H_PLANCK * C_LIGHT) / (lam * K_BOLTZ * t_spot)
    ratio = (math.exp(x_s) - 1.0) / (math.exp(x_p) - 1.0)
    return float(max(0.0, min(1.0, 1.0 - ratio)))


def chord_spot_crossing_bump(
    dt_h: np.ndarray,
    t_center_h: float,
    spot_radius_rstar: float,
    rp_rs: float,
    wl_um: float,
    t14_h: float = 160.0 / 60.0,
) -> np.ndarray:
    """Physically bounded circular-overlap occulted starspot brightening strictly inside transit [t1, t4]."""
    half_dur = 0.5 * t14_h
    v_h = (2.0 * math.sqrt(max((1.0 + rp_rs) ** 2 - B_FIXED ** 2, 1e-4))) / t14_h
    t_c = float(np.clip(t_center_h, -0.82 * half_dur, +0.82 * half_dur))
    sep = np.abs(dt_h - t_c) * v_h
    r1 = rp_rs
    r2 = spot_radius_rstar
    area = np.zeros_like(sep)
    full = sep <= abs(r1 - r2)
    area[full] = math.pi * (min(r1, r2) ** 2)
    part = (sep > abs(r1 - r2)) & (sep < (r1 + r2))
    if np.any(part):
        d = sep[part]
        c1 = np.clip((d * d + r1 * r1 - r2 * r2) / (2.0 * d * r1), -1.0, 1.0)
        c2 = np.clip((d * d + r2 * r2 - r1 * r1) / (2.0 * d * r2), -1.0, 1.0)
        term = np.maximum((-d + r1 + r2) * (d + r1 - r2) * (d - r1 + r2) * (d + r1 + r2), 0.0)
        area[part] = r1 * r1 * np.arccos(c1) + r2 * r2 * np.arccos(c2) - 0.5 * np.sqrt(term)
    in_tr = np.abs(dt_h) <= half_dur
    contrast = planck_spot_contrast(wl_um)
    return np.where(in_tr, (area / math.pi) * contrast * 0.88, 0.0)


def run_matched_rule_injections(
    visit_templates: list[dict],
    ttv_signal_s: np.ndarray,
    freq_radica: float,
    ttv_pop_key: str = "TTV_3D_H5b_bestBIC",
    ttv_model_name: str = "H5b_c_9p21d_b_circular",
    n_trials: int = 24,
    seed: int = 202612,
) -> dict:
    """Controlled synthetic fixed-Radica blind gate applied identically to FOUR 9-visit populations:
      1) ttv_pop_key:    true N=178 BIC-winning 3D TTV + fitted per-visit 60-s GP correlated noise
      2) GP_NULL:        zero TTV + fitted per-visit 60-s GP correlated noise
      3) DRIFT_RAMP:     zero TTV + GP noise + unmodeled exponential/quadratic instrumental drifts
      4) SPOT_REALISTIC: zero TTV + GP noise + physically bounded chord-occulted starspots

    Scope qualification: uses 1 preferred stream/visit, median-cadence bin-integrated white refits
    at fixed a/R*, nominal errors, two proxy colors, and fixed Radica frequency R^2 cut. This is a
    restricted synthetic benchmark and does NOT calibrate an end-to-end dual-detector GP replay.
    """
    rng = np.random.default_rng(seed)
    n_vis = len(visit_templates)
    eps = np.array([v["ep"] for v in visit_templates], dtype=float)
    is_g395 = np.array([v["mode"] == "G395H" for v in visit_templates], dtype=bool)
    err_nom_s = np.array([v["err_s"] for v in visit_templates], dtype=float)

    chol_by_v = []
    for v in visit_templates:
        dt_s = (v["t"] - v["t0_bjd"]) * 86400.0
        var_sc = compute_bin_var_scale(v.get("n_int_bin"), len(dt_s))
        sigw_orig = float(v.get("gp_sigw_orig_ppm", v["gp_sigw_ppm"])) * 1e-6
        K = matern32_cov(dt_s, v["gp_amp_ppm"] * 1e-6, v["gp_rho_s"], sigw_orig, var_scale=var_sc)
        L = np.linalg.cholesky(K + 1e-14 * np.eye(len(dt_s)))
        chol_by_v.append(L)

    def blind_decision_gate(t_meas_bjd: np.ndarray, color_chi2_red: float) -> tuple[bool, dict]:
        y_s = (t_meas_bjd - T0_REF - eps * PER_REF) * 86400.0
        X_all = np.column_stack([np.ones(n_vis), eps])
        b_all = np.linalg.lstsq(X_all / err_nom_s[:, None], y_s / err_nom_s, rcond=None)[0]
        chi2_all = float(np.sum(((y_s - X_all @ b_all) / err_nom_s) ** 2))
        chi2_red_all = chi2_all / max(n_vis - 2, 1)

        min_loo = 1e9
        for drop in range(n_vis):
            m = np.arange(n_vis) != drop
            Xm = X_all[m] / err_nom_s[m, None]
            bm = np.linalg.lstsq(Xm, y_s[m] / err_nom_s[m], rcond=None)[0]
            cm = float(np.sum(((y_s[m] - X_all[m] @ bm) / err_nom_s[m]) ** 2)) / max(n_vis - 3, 1)
            min_loo = min(min_loo, cm)

        Xg = X_all[is_g395]
        sg = err_nom_s[is_g395]
        yg = y_s[is_g395]
        bg = np.linalg.lstsq(Xg / sg[:, None], yg / sg, rcond=None)[0]
        chi2_red_g395 = float(np.sum(((yg - Xg @ bg) / sg) ** 2)) / max(int(np.sum(is_g395)) - 2, 1)

        ph = 2.0 * math.pi * freq_radica * eps
        Xf = np.column_stack([np.ones(n_vis), eps, np.cos(ph), np.sin(ph)])
        bf = np.linalg.lstsq(Xf / err_nom_s[:, None], y_s / err_nom_s, rcond=None)[0]
        chi2_fix = float(np.sum(((y_s - Xf @ bf) / err_nom_s) ** 2))
        r2_radica = 1.0 - chi2_fix / max(chi2_all, 1e-9)

        passed = (
            (chi2_red_all >= 10.0)
            and (min_loo >= 5.0)
            and (chi2_red_g395 >= 8.0)
            and (r2_radica >= 0.70)
            and (color_chi2_red <= 3.0)
        )
        return passed, {
            "chi2_red_all": chi2_red_all,
            "min_loo_chi2_red": min_loo,
            "chi2_red_g395": chi2_red_g395,
            "r2_radica": r2_radica,
            "color_chi2_red": color_chi2_red,
        }

    pop_summary = {}
    for pop_name in (ttv_pop_key, "GP_NULL", "DRIFT_RAMP", "SPOT_REALISTIC"):
        n_pass = 0
        metrics_list = []
        for _ in range(n_trials):
            t_fit_all = np.empty(n_vis, dtype=float)
            color_chi2_sum = 0.0
            color_dof = 0
            for vi, v in enumerate(visit_templates):
                t = v["t"]
                nb = v.get("n_int_bin")
                mode = v["mode"]
                u1, u2 = LD_BY_MODE[mode]
                bin_d = compute_bin_duration_days(t, min_dur_s=v["effinttm_s"])
                t_true = T0_REF + v["ep"] * PER_REF
                if pop_name == ttv_pop_key:
                    t_true += float(ttv_signal_s[vi]) / 86400.0

                noise_white_lc = chol_by_v[vi] @ rng.normal(0.0, 1.0, size=len(t))
                tr_clean = batman_bin_integrated(t, t_true, v["rp"], v["ars"], u1, u2, bin_d, supersample_factor=9)
                f_sim = tr_clean + noise_white_lc

                drift_sig = 0.0
                if pop_name == "DRIFT_RAMP":
                    dt_st_h = (t - t[0]) * 24.0
                    dt_c_h = (t - t_true) * 24.0
                    amp_exp = float(rng.choice([-1.0, 1.0]) * rng.uniform(1.5e-4, 4.5e-4))
                    tau_exp = float(rng.uniform(0.45, 1.80))
                    quad_c = float(rng.uniform(-2.5e-5, 2.5e-5))
                    drift_sig = amp_exp * np.exp(-dt_st_h / tau_exp) + quad_c * (dt_c_h ** 2)
                    f_sim = f_sim + drift_sig

                has_spot = (pop_name == "SPOT_REALISTIC") and (rng.uniform() < 0.65)
                if has_spot:
                    t_sc_h = float(rng.uniform(-1.05, 1.05))
                    r_spot = float(rng.uniform(0.06, 0.16))
                    dt_h = (t - t_true) * 24.0
                    f_sim = f_sim + chord_spot_crossing_bump(dt_h, t_sc_h, r_spot, v["rp"], v["wl_med_um"])

                wfit = fit_stream_white(t, f_sim, T0_REF + v["ep"] * PER_REF, mode, v["effinttm_s"], n_int_bin=nb, fix_ars=v["ars"])
                t_fit_all[vi] = wfit["t0_bjd"]

                if mode in ("G395H", "G235H"):
                    wl_b, wl_r = (2.95, 4.75) if mode == "G395H" else (1.80, 2.85)
                    sig_band = float(v.get("gp_sigw_orig_ppm", v["gp_sigw_ppm"])) * 1e-6 * 1.414
                    fb = tr_clean + 0.6 * noise_white_lc + drift_sig + rng.normal(0.0, sig_band, size=len(t))
                    fr = tr_clean + 0.6 * noise_white_lc + drift_sig + rng.normal(0.0, sig_band, size=len(t))
                    if has_spot:
                        dt_h = (t - t_true) * 24.0
                        fb = fb + chord_spot_crossing_bump(dt_h, t_sc_h, r_spot, v["rp"], wl_b)
                        fr = fr + chord_spot_crossing_bump(dt_h, t_sc_h, r_spot, v["rp"], wl_r)
                    wb = fit_stream_white(t, fb, wfit["t0_bjd"], mode, v["effinttm_s"], n_int_bin=nb, fix_ars=v["ars"])
                    wr = fit_stream_white(t, fr, wfit["t0_bjd"], mode, v["effinttm_s"], n_int_bin=nb, fix_ars=v["ars"])
                    diff_br_s = (wb["t0_bjd"] - wr["t0_bjd"]) * 86400.0
                    err_br_s = math.hypot(max(wb["t0_err_s"], 6.0), max(wr["t0_err_s"], 6.0))
                    color_chi2_sum += (diff_br_s / err_br_s) ** 2
                    color_dof += 1

            color_chi2_red = color_chi2_sum / max(color_dof, 1)
            ok, met = blind_decision_gate(t_fit_all, color_chi2_red)
            if ok:
                n_pass += 1
            metrics_list.append(met)

        ci_lo, ci_hi = clopper_pearson_ci(n_pass, n_trials)
        pop_summary[pop_name] = {
            "passed": int(n_pass),
            "n_trials": int(n_trials),
            "pass_rate": float(n_pass / n_trials),
            "clopper_pearson_95ci": [ci_lo, ci_hi],
            "median_chi2_red_all": float(np.median([m["chi2_red_all"] for m in metrics_list])),
            "median_chi2_red_g395": float(np.median([m["chi2_red_g395"] for m in metrics_list])),
            "median_r2_radica": float(np.median([m["r2_radica"] for m in metrics_list])),
            "median_color_chi2_red": float(np.median([m["color_chi2_red"] for m in metrics_list])),
        }

    return {
        "injected_ttv_population_key": ttv_pop_key,
        "injected_ttv_model_name": ttv_model_name,
        "scope_qualification": (
            "Restricted controlled synthetic fixed-Radica blind gate (1 preferred stream/visit, "
            "median-cadence bin-integrated white refits at fixed a/R*, nominal errors, two proxy colors); "
            "NOT an end-to-end dual-detector GP replay and cannot calibrate that fuller pipeline."
        ),
        "decision_gate": {
            "chi2_red_all_min": 10.0,
            "min_loo_chi2_red_min": 5.0,
            "chi2_red_g395_min": 8.0,
            "r2_radica_min": 0.70,
            "intra_grating_color_chi2_red_max": 3.0,
        },
        "populations": pop_summary,
    }


def bjd_tdb_to_geocentric_utc_and_elong(t_bjd_tdb: float) -> tuple[str, float, float]:
    """Invert barycentric light-travel time & compute geocentric solar elongation in pure offline ICRS."""
    ra = math.radians(172.560141)
    dec = math.radians(7.5878315)
    u_star = np.array([math.cos(dec) * math.cos(ra), math.cos(dec) * math.sin(ra), math.sin(dec)], dtype=float)
    au_to_light_s = 149597870700.0 / 299792458.0

    tm_bary = Time(float(t_bjd_tdb), format="jd", scale="tdb")
    tm_obs = tm_bary
    ltt_s = 0.0
    for _ in range(3):
        r_earth_au = coord.get_body_barycentric("earth", tm_obs).xyz.to_value(u.au)
        ltt_s = float(np.dot(r_earth_au, u_star) * au_to_light_s)
        tm_obs = Time(float(t_bjd_tdb) - ltt_s / 86400.0, format="jd", scale="tdb")

    r_earth_au = coord.get_body_barycentric("earth", tm_obs).xyz.to_value(u.au)
    r_sun_au = coord.get_body_barycentric("sun", tm_obs).xyz.to_value(u.au)
    vec_sun = r_sun_au - r_earth_au
    u_sun = vec_sun / float(np.linalg.norm(vec_sun))
    elong_deg = float(math.degrees(math.acos(max(-1.0, min(1.0, float(np.dot(u_sun, u_star)))))))
    utc_iso = tm_obs.utc.isot[:19] + "Z"
    return utc_iso, ltt_s, elong_deg


def _pack_3ep_dist(mu_3: np.ndarray, C_3: np.ndarray) -> dict:
    """Pack exact primary (E44, E48) + backup (E44, E55) & (E48, E55) + bit-symmetric 3x3 covariance."""
    C_raw = np.asarray(C_3, dtype=float)
    assert C_raw.shape == (3, 3) and np.all(np.isfinite(C_raw)), "Non-finite 3x3 covariance input"
    asym = float(np.max(np.abs(C_raw - C_raw.T)))
    norm_c = max(1.0, float(np.linalg.norm(C_raw, 2)))
    assert asym <= 1e-10 * norm_c, f"Input 3x3 covariance asymmetry exceeds relative guard: {asym}"
    C_3 = 0.5 * (C_raw + C_raw.T)
    s0 = math.sqrt(max(float(C_3[0, 0]), 1e-12))
    s1 = math.sqrt(max(float(C_3[1, 1]), 1e-12))
    s2 = math.sqrt(max(float(C_3[2, 2]), 1e-12))
    corr_01 = float(C_3[0, 1] / (s0 * s1))
    corr_02 = float(C_3[0, 2] / (s0 * s2))
    corr_12 = float(C_3[1, 2] / (s1 * s2))
    return {
        "epochs_3": [44, 48, 55],
        "mu_bjd_tdb": [float(mu_3[0]), float(mu_3[1])],
        "sigma_s": [s0, s1],
        "cov_s2_C11_C12_C22": [float(C_3[0, 0]), float(C_3[0, 1]), float(C_3[1, 1])],
        "corr_E44_E48": corr_01,
        "mu_E44_E48_E55_bjd_tdb": [float(mu_3[0]), float(mu_3[1]), float(mu_3[2])],
        "sigma_E44_E48_E55_s": [s0, s1, s2],
        "cov_3x3_E44_E48_E55_s2": [[float(C_3[i, j]) for j in range(3)] for i in range(3)],
        "backup_pair_E44_E55": {
            "epochs": [44, 55],
            "mu_bjd_tdb": [float(mu_3[0]), float(mu_3[2])],
            "sigma_s": [s0, s2],
            "cov_s2_C11_C12_C22": [float(C_3[0, 0]), float(C_3[0, 2]), float(C_3[2, 2])],
            "corr_E44_E55": corr_02,
        },
        "backup_pair_E48_E55": {
            "epochs": [48, 55],
            "mu_bjd_tdb": [float(mu_3[1]), float(mu_3[2])],
            "sigma_s": [s1, s2],
            "cov_s2_C11_C12_C22": [float(C_3[1, 1]), float(C_3[1, 2]), float(C_3[2, 2])],
            "corr_E48_E55": corr_12,
        },
    }


def build_frozen_2027_2028_forecasts(
    df_mcmc: pd.DataFrame,
    saved_3d: dict,
    freq_res: dict,
    rv_times_bjd: np.ndarray,
    df_horizons_fut: pd.DataFrame,
    h6_sigma_ttv_s: float,
    h5b_flux_dchi2: float | None = None,
    epochs_future: np.ndarray | None = None,
) -> tuple[pd.DataFrame, dict, dict]:
    """Build conditional 3x3 (E44, E48, E55) frozen forecasts & scoring protocol (p2_bundle_v6).

    Key R4/R5/R6 continuity:
      - Preserves ALL frozen 2027-2028 comparator distributions, 3x3 covariances, scoring rules,
        and synthetic unit-test values unchanged from p2_bundle_v5_frozen_2026-12-18.
      - Exact fitted-jitter H6 ephemeris & predictive covariance:
          V = diag(sigma_i^2 + j^2), B = (X^T V^-1 X)^-1, beta = B X^T V^-1 y,
          mu* = T0_REF + E* PER_REF + X* beta / 86400, C* = X* B X*^T + j^2 I.
      - Full 3x3 (E44, E48, E55) predictive covariance matrices for ALL 11 comparators
        (adding recovered H5b_b_circ_3D alongside the 10 R3 comparators) AND all 3 mixture
        components (H1_opt, H1_alt, H1b), fully freezing BOTH backup pairs (E44, E55) & (E48, E55).
      - Explicitly specifies pooled sample covariance (denom N-1=719) vs exact Gaussian mixture
        moment covariance, and honestly labels the 3-mode mixture as a conditional finite-sample
        sensitivity forecast over the three shape-compatible eccentric-b modes.
      - Computes exact alias & Radica separations dynamically (zero stale hard-coded ranges).
      - Defines complete pre-unblinding usability, clock, shared-calibration, blinding, backup-pair
        replacement, and candid unscheduled/unassigned operational status.
    """
    if epochs_future is None:
        epochs_future = np.arange(42, 57, dtype=float)
    best_by_model = saved_3d["best_by_model"]
    h2_gn = saved_3d["h2_fixed_8p997_gn_forecast_cov"]
    h5b_gn = saved_3d["h5b_b_circ_gn_forecast_cov"]
    hz_map = {int(r.ep): r for r in df_horizons_fut.itertuples()}

    p_lin = freq_res["p_lin_d"]
    t0_lin = freq_res["t0_lin_bjd"]
    b_fix = freq_res["b_fix"]
    cov_fix = freq_res["cov_fix"]
    f_rad = freq_res["freq_fixed"]
    f_riv_peak = freq_res["rival_freq"]
    f_riv_lit = 0.300

    e_obs = np.array([0, 4, 11, 14, 15, 21, 22, 26, 32], dtype=float)
    t_obs = freq_res["t0_obs_bjd"]
    s_obs = freq_res["err_obs_s"]
    y_obs_s = (t_obs - T0_REF - e_obs * PER_REF) * 86400.0

    def fit_sine_cov(fq: float) -> tuple[np.ndarray, np.ndarray]:
        ph = 2.0 * math.pi * fq * e_obs
        X = np.column_stack([np.ones(len(e_obs)), e_obs, np.cos(ph), np.sin(ph)])
        Xw = X / s_obs[:, None]
        beta = np.linalg.lstsq(Xw, y_obs_s / s_obs, rcond=None)[0]
        cov = np.linalg.inv(Xw.T @ Xw)
        return beta, cov

    b_riv_peak, cov_riv_peak = fit_sine_cov(f_riv_peak)
    b_riv_lit, cov_riv_lit = fit_sine_cov(f_riv_lit)
    X_lin_o = np.column_stack([np.ones(len(e_obs)), e_obs])
    cov_lin = np.linalg.inv((X_lin_o / s_obs[:, None]).T @ (X_lin_o / s_obs[:, None]))

    # Exact fitted-jitter H6 design-matrix ephemeris & predictive covariance (Astra R3 §7.2!)
    sv_h6 = np.sqrt(s_obs ** 2 + h6_sigma_ttv_s ** 2)
    Xw_h6 = X_lin_o / sv_h6[:, None]
    B_h6 = np.linalg.inv(Xw_h6.T @ Xw_h6)
    beta_h6 = B_h6 @ (Xw_h6.T @ (y_obs_s / sv_h6))

    # Propagate ALL 720 conditional multi-mode draws (H1_opt, H1_alt, H1b) to E42..E56 via VODE rtol=1e-10
    modes_list = ["H1_opt_c_9p21d", "H1_alt_c_9p21d", "H1b_c_9p21d_free3Dnode"]
    draws_by_mode: dict[str, np.ndarray] = {}
    chain_ids_by_mode: dict[str, np.ndarray] = {}
    for mn in modes_list:
        sub = df_mcmc[df_mcmc["mode"] == mn]
        arr_m = []
        cids_m = []
        for row in sub.itertuples():
            p = {
                "P_p": float(row.P_p), "M_p_me": float(row.M_p_me),
                "P_b": float(row.P_b), "dt0_s": float(row.dt0_s),
                "e_b": float(row.e_b), "w_b": float(row.w_b),
                "e_p": float(row.e_p), "w_p": float(row.w_p),
                "M_p": float(row.M_p), "tilt_b_deg": float(row.tilt_b_deg),
                "tilt_p_deg": float(row.tilt_p_deg), "node_p_deg": float(row.node_p_deg),
            }
            ev = evaluate_3body_state(p, epochs_future, np.array([], dtype=float), rtol=1e-10, atol=1e-12, check_p_transits=False, method="VODE")
            if ev.ok:
                arr_m.append(ev.t_trans_bjd)
                cids_m.append(int(row.chain_id))
        draws_by_mode[mn] = np.vstack(arr_m)
        chain_ids_by_mode[mn] = np.array(cids_m, dtype=int)

    mix_arr = np.vstack([draws_by_mode[mn] for mn in modes_list])

    # Vehtari+2021 rank-normalized split-Rhat and exact Geyer IMS bulk ESS on derived (E44, E48, E55) times
    ep_to_idx = {int(ep): k for k, ep in enumerate(epochs_future)}
    derived_time_diag = {}
    for mn in modes_list:
        d_m = {}
        for ep_t in (44, 48, 55):
            ki = ep_to_idx[ep_t]
            vals_s = (draws_by_mode[mn][:, ki] - (t0_lin + ep_t * p_lin)) * 86400.0
            chs = [vals_s[chain_ids_by_mode[mn] == c] for c in range(4)]
            d_m[f"E{ep_t}"] = compute_rank_split_rhat_ess(chs)
        derived_time_diag[mn] = d_m

    # Exact DOP853 (rtol=1e-11) point forecasts for all key 3D models (including recovered H5b!)
    model_fut = {}
    for mkey in (
        "H5b_c_9p21d_b_circular", "H1_opt_c_9p21d", "H1_alt_c_9p21d",
        "H1b_c_9p21d_free3Dnode", "H2_c_8p997d_fixed", "H3_c_8p962d_fixed",
    ):
        if mkey in best_by_model and best_by_model[mkey].get("params"):
            ev = evaluate_3body_state(
                best_by_model[mkey]["params"], e_obs, np.array([], dtype=float),
                future_epochs=epochs_future, rtol=1e-11, atol=1e-13, check_p_transits=False,
            )
            assert ev.ok and ev.t_trans_future_bjd is not None, f"Exact DOP853 forecast failed for {mkey}"
            model_fut[mkey] = ev.t_trans_future_bjd

    # Build epoch-by-epoch forecast table
    rows = []
    for k, ep in enumerate(epochs_future):
        ep_i = int(ep)
        t_lin_bjd = t0_lin + ep * p_lin
        x_l = np.array([1.0, ep])
        sig_lin_s = math.sqrt(float(x_l @ cov_lin @ x_l))

        # Exact H6 fitted-jitter mean and predictive SD at epoch ep
        t_h6_bjd = T0_REF + ep * PER_REF + float(x_l @ beta_h6) / 86400.0
        sig_h6_s = math.sqrt(float(x_l @ B_h6 @ x_l) + h6_sigma_ttv_s ** 2)

        x_f = np.array([1.0, ep, math.cos(2.0 * math.pi * f_rad * ep), math.sin(2.0 * math.pi * f_rad * ep)])
        t_fix_bjd = T0_REF + ep * PER_REF + float(x_f @ b_fix) / 86400.0
        sig_fix_s = math.sqrt(float(x_f @ cov_fix @ x_f))

        x_rp = np.array([1.0, ep, math.cos(2.0 * math.pi * f_riv_peak * ep), math.sin(2.0 * math.pi * f_riv_peak * ep)])
        t_rp_bjd = T0_REF + ep * PER_REF + float(x_rp @ b_riv_peak) / 86400.0
        sig_rp_s = math.sqrt(float(x_rp @ cov_riv_peak @ x_rp))

        x_rl = np.array([1.0, ep, math.cos(2.0 * math.pi * f_riv_lit * ep), math.sin(2.0 * math.pi * f_riv_lit * ep)])
        t_rl_bjd = T0_REF + ep * PER_REF + float(x_rl @ b_riv_lit) / 86400.0
        sig_rl_s = math.sqrt(float(x_rl @ cov_riv_lit @ x_rl))

        # Conditional 3-mode eccentric-b mixture (H1_opt + H1_alt + H1b)
        d_mix = mix_arr[:, k]
        mix_mean_bjd = float(np.mean(d_mix))
        mix_std_s = float(np.std(d_mix, ddof=1) * 86400.0)
        mix_q05_min = float((np.percentile(d_mix, 5) - t_lin_bjd) * 1440.0)
        mix_q50_min = float((np.percentile(d_mix, 50) - t_lin_bjd) * 1440.0)
        mix_q95_min = float((np.percentile(d_mix, 95) - t_lin_bjd) * 1440.0)

        d_opt = draws_by_mode["H1_opt_c_9p21d"][:, k]
        d_alt = draws_by_mode["H1_alt_c_9p21d"][:, k]
        d_h1b = draws_by_mode["H1b_c_9p21d_free3Dnode"][:, k]

        utc_geo, ltt_geo_s, elong_geo = bjd_tdb_to_geocentric_utc_and_elong(mix_mean_bjd)
        hz = hz_map[ep_i]
        elong_jwst = float(hz.elong_jwst_horizons_deg)
        in_for_jwst = bool(hz.jwst_for_observable_horizons)
        ltt_diff_s = float(hz.ltt_jwst_minus_earth_s)

        t_h2_bjd = float(model_fut["H2_c_8p997d_fixed"][k])
        sig_h2_s = float(h2_gn["sigma_s"][k])
        t_h5b_bjd = float(model_fut["H5b_c_9p21d_b_circular"][k])
        sig_h5b_s = float(h5b_gn["sigma_s"][k])

        rows.append({
            "ep": ep_i,
            "is_past_context_at_freeze": bool(ep_i < 44),
            "obs_utc_approx_geo": utc_geo,
            "bary_ltt_geo_s": float(ltt_geo_s),
            "ltt_jwst_minus_earth_s": ltt_diff_s,
            "solar_elong_geo_deg": float(elong_geo),
            "solar_elong_jwst_horizons_deg": elong_jwst,
            "jwst_for_observable": in_for_jwst,
            "t_linear_bjd_tdb": float(t_lin_bjd),
            "err_linear_s": float(sig_lin_s),
            "t_h6_jitter_null_bjd_tdb": float(t_h6_bjd),
            "err_h6_jitter_null_s": float(sig_h6_s),
            "t_h1_multimode_mean_bjd_tdb": mix_mean_bjd,
            "err_h1_multimode_s": mix_std_s,
            "oc_h1_multimode_mean_min": float((mix_mean_bjd - t_lin_bjd) * 1440.0),
            "oc_h1_multimode_q05_min": mix_q05_min,
            "oc_h1_multimode_q50_min": mix_q50_min,
            "oc_h1_multimode_q95_min": mix_q95_min,
            "t_h5b_b_circ_bjd_tdb": t_h5b_bjd,
            "err_h5b_b_circ_gn_s": sig_h5b_s,
            "oc_h5b_b_circ_min": float((t_h5b_bjd - t_lin_bjd) * 1440.0),
            "t_h1_opt_map_bjd_tdb": float(model_fut["H1_opt_c_9p21d"][k]),
            "t_h1_opt_mean_bjd_tdb": float(np.mean(d_opt)),
            "err_h1_opt_local_s": float(np.std(d_opt, ddof=1) * 86400.0),
            "t_h1_alt_map_bjd_tdb": float(model_fut["H1_alt_c_9p21d"][k]),
            "t_h1_alt_mean_bjd_tdb": float(np.mean(d_alt)),
            "err_h1_alt_local_s": float(np.std(d_alt, ddof=1) * 86400.0),
            "t_h1b_mean_bjd_tdb": float(np.mean(d_h1b)),
            "err_h1b_local_s": float(np.std(d_h1b, ddof=1) * 86400.0),
            "t_radica_sine_bjd_tdb": float(t_fix_bjd),
            "err_radica_sine_s": float(sig_fix_s),
            "oc_radica_sine_min": float((t_fix_bjd - t_lin_bjd) * 1440.0),
            "t_rival_data_peak_bjd_tdb": float(t_rp_bjd),
            "err_rival_data_peak_s": float(sig_rp_s),
            "oc_rival_data_peak_min": float((t_rp_bjd - t_lin_bjd) * 1440.0),
            "t_rival_literal_0p300_bjd_tdb": float(t_rl_bjd),
            "err_rival_literal_0p300_s": float(sig_rl_s),
            "oc_rival_literal_0p300_min": float((t_rl_bjd - t_lin_bjd) * 1440.0),
            "t_h2_8p997d_bjd_tdb": t_h2_bjd,
            "err_h2_8p997d_gn_s": sig_h2_s,
            "oc_h2_8p997d_min": float((t_h2_bjd - t_lin_bjd) * 1440.0),
            "h1_mix_minus_rival_peak_min": float((mix_mean_bjd - t_rp_bjd) * 1440.0),
            "h1_mix_minus_rival_0p300_min": float((mix_mean_bjd - t_rl_bjd) * 1440.0),
            "h1_mix_minus_radica_s": float((mix_mean_bjd - t_fix_bjd) * 86400.0),
            "h5b_minus_h1_mix_s": float((t_h5b_bjd - mix_mean_bjd) * 86400.0),
        })

    df_pred = pd.DataFrame(rows)

    # Full 3x3 (E44, E48, E55) predictive means & covariances for ALL 11 comparators & 3 mixture components!
    idx3 = [ep_to_idx[44], ep_to_idx[48], ep_to_idx[55]]
    e_tri = np.array([44.0, 48.0, 55.0])

    def sine_tri_dist(fq: float, beta: np.ndarray, cov_b: np.ndarray) -> dict:
        Xt = np.column_stack([np.ones(3), e_tri, np.cos(2 * math.pi * fq * e_tri), np.sin(2 * math.pi * fq * e_tri)])
        mu_3 = T0_REF + e_tri * PER_REF + (Xt @ beta) / 86400.0
        C_3 = Xt @ cov_b @ Xt.T
        return _pack_3ep_dist(mu_3, C_3)

    def draws_tri_dist(arr: np.ndarray) -> tuple[dict, np.ndarray, np.ndarray]:
        tri_bjd = arr[:, idx3]
        mu_3 = np.mean(tri_bjd, axis=0)
        d_s = (tri_bjd - mu_3[None, :]) * 86400.0
        C_3 = np.cov(d_s, rowvar=False, ddof=1)
        return _pack_3ep_dist(mu_3, C_3), mu_3, C_3

    X_lt = np.column_stack([np.ones(3), e_tri])
    mu_lin_3 = t0_lin + e_tri * p_lin
    C_lin_3 = X_lt @ cov_lin @ X_lt.T

    mu_h6_3 = T0_REF + e_tri * PER_REF + (X_lt @ beta_h6) / 86400.0
    C_h6_3 = X_lt @ B_h6 @ X_lt.T + (h6_sigma_ttv_s ** 2) * np.eye(3)

    C_h2_3 = np.array(h2_gn["cov_fut_s2"], dtype=float)[np.ix_(idx3, idx3)]
    mu_h2_3 = np.array([float(model_fut["H2_c_8p997d_fixed"][i]) for i in idx3], dtype=float)

    C_h5b_3 = np.array(h5b_gn["cov_fut_s2"], dtype=float)[np.ix_(idx3, idx3)]
    mu_h5b_3 = np.array([float(model_fut["H5b_c_9p21d_b_circular"][i]) for i in idx3], dtype=float)

    mix_packed, mu_mix_3, _ = draws_tri_dist(mix_arr)
    comp_list = []
    comp_mus = []
    comp_covs = []
    for mn in modes_list:
        pk_m, mu_m, C_m = draws_tri_dist(draws_by_mode[mn])
        comp_list.append({"mode": mn, "weight": 1.0 / 3.0, **pk_m})
        comp_mus.append(mu_m)
        comp_covs.append(C_m)

    # Exact Gaussian mixture moment covariance: sum_m w_m * (C_m + (mu_m - mu)(mu_m - mu)^T)
    C_exact_mix_3 = np.zeros((3, 3), dtype=float)
    for mu_m, C_m in zip(comp_mus, comp_covs):
        dm_s = (mu_m - mu_mix_3) * 86400.0
        C_exact_mix_3 += (1.0 / 3.0) * (C_m + np.outer(dm_s, dm_s))
    C_exact_mix_3 = 0.5 * (C_exact_mix_3 + C_exact_mix_3.T)

    h5b_bic_val = float(best_by_model["H5b_c_9p21d_b_circular"]["bic_free_jit"])
    h5b_row_id = int(best_by_model["H5b_c_9p21d_b_circular"]["ledger_row_id"])
    h5b_flux_note = (
        f"opposing E21/E22 shared-geometry flux Delta chi2={h5b_flux_dchi2:+.2f}"
        if (h5b_flux_dchi2 is not None and math.isfinite(h5b_flux_dchi2))
        else "opposing E21/E22 shared-geometry flux penalty logged in shared_geometry_e21_e22.json"
    )
    biv_comparators = {
        "H1_multimode_3D_mixture": {
            **mix_packed,
            "gaussian_approx_cov_convention": "pooled_sample_cov_denom_N_minus_1_719",
            "exact_gaussian_mixture_moment_cov_3x3_s2": [[float(C_exact_mix_3[i, j]) for j in range(3)] for i in range(3)],
            "exact_gaussian_mixture_moment_E44_E48_C11_C12_C22": [float(C_exact_mix_3[0, 0]), float(C_exact_mix_3[0, 1]), float(C_exact_mix_3[1, 1])],
            "description": (
                "Conditional equal-weight 3-mode finite-sample sensitivity forecast over shape-compatible "
                "eccentric-b modes H1_opt, H1_alt, H1b (720 fixed-jitter MCMC draws; NOT converged posterior probabilities "
                "and NOT claiming mode completeness; circular-b BIC leader H5b is tracked separately as H5b_b_circ_3D)"
            ),
            "mixture_components": comp_list,
        },
        "H5b_b_circ_3D": {
            **_pack_3ep_dist(mu_h5b_3, C_h5b_3),
            "chi2_red_scale": float(h5b_gn["chi2_red_scale"]),
            "diag_reg_formula": str(h5b_gn.get("diag_reg_formula", "1e-5 / eps_i^2")),
            "description": (
                f"Recovered Stage-2 polished 3D circular-b state (ledger row {h5b_row_id}, N=178 BIC leader "
                f"{h5b_bic_val:.2f}, e_b=0, {h5b_flux_note}) with conditional regularized Gauss-Newton covariance"
            ),
        },
        "H1_opt_3D_local": {**comp_list[0], "description": "Conditional fixed-jitter 4-chain finite-sample forecast around H1_opt (shared node, high e_b)"},
        "H1_alt_3D_local": {**comp_list[1], "description": "Conditional fixed-jitter 4-chain finite-sample forecast around H1_alt (shared node, low e_b)"},
        "H1b_3D_free_node_local": {**comp_list[2], "description": "Conditional fixed-jitter 4-chain finite-sample forecast around H1b (free 3D node)"},
        "Linear_ephemeris": {
            **_pack_3ep_dist(mu_lin_3, C_lin_3),
            "description": "Weighted linear ephemeris on 9 JWST GP mid-times (no excess timing jitter)",
        },
        "Timing_Jitter_Null_H6": {
            **_pack_3ep_dist(mu_h6_3, C_h6_3),
            "sigma_ttv_s": float(h6_sigma_ttv_s),
            "fitted_ephemeris_beta_s_and_s_per_orb": [float(beta_h6[0]), float(beta_h6[1])],
            "description": (
                "Fitted-jitter linear ephemeris plug-in predictive distribution using V = diag(sigma_i^2 + j^2) "
                "in BOTH training and prediction: mu* = T0_ref + E* P_ref + X* (X^T V^-1 X)^-1 X^T V^-1 y / 86400 "
                "and C* = X* (X^T V^-1 X)^-1 X*^T + j^2 I (exact at fixed MLE j; marginalizing over j is separate)"
            ),
        },
        "Fixed_Radica_sine": {**sine_tri_dist(f_rad, b_fix, cov_fix), "freq_cyc_orb": float(f_rad), "description": "Empirical sine at exact pre-JWST Radica+2022 synodic frequency (conditioned on fixed f)"},
        "Rival_data_peak_sine": {**sine_tri_dist(f_riv_peak, b_riv_peak, cov_riv_peak), "freq_cyc_orb": float(f_riv_peak), "description": f"In-sample secondary grid peak f={f_riv_peak:.6f} cyc/orb (conditioned on fixed f)"},
        "Rival_literal_0p300_sine": {**sine_tri_dist(f_riv_lit, b_riv_lit, cov_riv_lit), "freq_cyc_orb": float(f_riv_lit), "description": "Literal f=0.300000 cyc/orb secondary alias (conditioned on fixed f)"},
        "H2_fixed_8p997d_3D": {
            **_pack_3ep_dist(mu_h2_3, C_h2_3),
            "chi2_red_scale": float(h2_gn["chi2_red_scale"]),
            "diag_reg_formula": str(h2_gn.get("diag_reg_formula", "1e-5 / eps_i^2")),
            "description": "3D Cloutier+2019 exact 8.997 d perturber (capped TRF endpoint) with conditional chi2-scaled regularized Gauss-Newton covariance",
        },
    }

    # Dynamically compute exact comparator separations for scientific_interpretation_rule (ZERO stale numbers!)
    r44 = df_pred[df_pred["ep"] == 44].iloc[0]
    r48 = df_pred[df_pred["ep"] == 48].iloc[0]
    r55 = df_pred[df_pred["ep"] == 55].iloc[0]
    sep_pk_44_min = float(r44["h1_mix_minus_rival_peak_min"])
    sep_pk_48_min = float(r48["h1_mix_minus_rival_peak_min"])
    sep_lit_44_min = float(r44["h1_mix_minus_rival_0p300_min"])
    sep_lit_48_min = float(r48["h1_mix_minus_rival_0p300_min"])
    sep_rad_44_s = float(r44["h1_mix_minus_radica_s"])
    sep_rad_48_s = float(r48["h1_mix_minus_radica_s"])
    sep_h5b_44_s = float(r44["h5b_minus_h1_mix_s"])
    sep_h5b_48_s = float(r48["h5b_minus_h1_mix_s"])
    sep_h5b_55_s = float(r55["h5b_minus_h1_mix_s"])

    key_eps = [44, 48]
    key_rows = {int(r["ep"]): r for r in rows if int(r["ep"]) in (44, 48, 50, 55)}
    protocol = {
        "protocol_version": "p2_bundle_v6_frozen_2026-12-18",
        "prior_versions_preserved": [
            "p2_bundle_v2",
            "p2_bundle_v3_frozen_2026-12-18",
            "p2_bundle_v4_frozen_2026-12-18",
            "p2_bundle_v5_frozen_2026-12-18",
        ],
        "forecast_continuity_note": (
            "All frozen 2027-2028 forecast epochs, comparator means, bit-symmetric 3x3 covariances, "
            "scoring equations, and synthetic unit-test values are preserved identically from "
            "p2_bundle_v5_frozen_2026-12-18; p2_bundle_v6 updates only the pre-seal Gate V0++ receipt, "
            "predicate checks, GFM table formatting, and conditional self-audit report renderer."
        ),
        "registration_status": (
            "Local SHA-256 sealed pre-access specification only (no third-party public timestamp "
            "registration exists yet; both primary test dates E44=2027-01-09 and E48=2027-05-21 and "
            "backup E55=2028-01-06 are future dates relative to 2026-12-18)."
        ),
        "scheduling_and_reducer_status": (
            "No JWST observing program is currently scheduled or assigned for E44, E48, or E55, "
            "and no independent reduction team has been contracted or assigned yet. This protocol "
            "defines an open, pre-access test rule for future public or coordinated observations."
        ),
        "primary_test_epochs": key_eps,
        "backup_epoch_if_one_missed": 55,
        "excluded_unobservable_example": {
            "ep": 50,
            "reason": "July 2027 Horizons -170 JWST solar elongation ~48.2 deg (geocentric ~47.9 deg) is strictly outside JWST Field of Regard (85-135 deg).",
        },
        "visit_usability_criteria": (
            "A new JWST transit visit is declared usable BEFORE unblinding iff: (1) uninterrupted coverage spans "
            "full ingress through full egress with >= 45 min clean baseline on each side, (2) no guide-star loss, "
            "high-gain-antenna move, or major flare overlaps ingress or egress (brief STScI-flagged out-of-transit "
            "interruptions or single-integration cosmic-ray hits strictly outside ingress/egress that leave >= 45 min "
            "clean baseline on both sides may be masked prior to unblinding with the exact masked-integration indices "
            "committed in the pre-comparison SHA-256 receipt), (3) correlated-noise GP optimization converges cleanly "
            "(gp_success=True), and (4) for dual-detector NIRSpec visits, detector mid-times agree within 3 sigma or "
            "are modeled jointly with correlated-detector shared geometry; single-detector modes (NIRISS SOSS, MIRI LRS, "
            "or one surviving NIRSpec detector when the companion detector is explicitly excluded by STScI data-quality "
            "flags before reduction) are eligible under criteria (1)-(3)."
        ),
        "time_standard_and_shared_calibration": (
            "Use refreshed JPL Horizons -170 ephemerides and current leap seconds to verify detector-specific "
            "BJD_TDB (EXTRACT1D.TDB-MID + 2400000.5; never apply a second barycentric correction to an already "
            "barycentric timestamp). Any documented common-mode spacecraft clock calibration error sigma_cal shared "
            "across visits enters the joint observational covariance as C_obs = diag(sigma_obs_1^2, sigma_obs_2^2) + "
            "sigma_cal^2 * ones(2,2) and enters every single-epoch marginal and survivor variance on the diagonal as "
            "sigma_obs_i^2 + sigma_cal^2 (default sigma_cal = 0 s unless documented by STScI prior to unblinding)."
        ),
        "blinding_and_reporting_order": (
            "Independent reduction, usability determination, masked-integration commitment (if any), and BJD_TDB "
            "mid-time + error extraction MUST be completed and SHA-256 hashed prior to comparing with "
            "predictions_2027_2028_frozen.csv. Upon unblinding, report in fixed order: (1) exact shared-mode "
            "3-component mixture LPD and pooled-Gaussian LPD for H1_multimode_3D_mixture, (2) all remaining 10 frozen "
            "comparators (including H5b_b_circ_3D and corrected Timing_Jitter_Null_H6), (3) exact-mixture marginal "
            "composite and pooled-Gaussian marginal composite (both using S_ii = C_M,ii + sigma_obs,i^2 + sigma_cal^2), "
            "and (4) individual 1D epoch marginals, without post-hoc pruning."
        ),
        "primary_scoring_rule_bivariate": (
            "For observed vector y = (T_obs(E_1), T_obs(E_2)) in BJD_TDB with residual r = 86400*(y - mu_M) in s "
            "and total covariance S = C_M + diag(sigma_obs_1^2, sigma_obs_2^2) + sigma_cal^2 * ones(2,2) in s^2, "
            "evaluate coherent bivariate Gaussian LPD = -0.5 * [ r^T S^-1 r + log det S + 2*log(2*pi) ]. "
            "For H1_multimode_3D_mixture, evaluate BOTH the exact shared-mode 3-component mixture LPD = "
            "logsumexp_m( log(1/3) + LPD_biv(m) ) (keeping one shared mode across both epochs) AND the pooled-sample "
            "Gaussian approximation (denom N-1=719; exact mixture moment covariance also archived). Note that "
            "Linear_ephemeris has exact rank-2 model covariance over all 3 epochs (44, 48, 55), while every 2-epoch "
            "pair covariance and every total observed covariance S is strictly positive definite."
        ),
        "secondary_scoring_rule_marginal": (
            "Marginalizing the joint density removes the off-diagonal sigma_cal^2 while retaining sigma_cal^2 on each "
            "diagonal: for every single-epoch marginal and survivor calculation use S_ii = C_M,ii + sigma_obs,i^2 + "
            "sigma_cal^2. For Gaussian comparators (and pooled H1_multimode_3D_mixture separately), the marginal "
            "composite is sum_{i in pair} log N(T_obs(i) | mu_M(i), C_M,ii + sigma_obs,i^2 + sigma_cal^2). "
            "For the exact 3-component mixture marginal composite, compute at each epoch i the 1D mixture density "
            "LPD_1D_mix(i) = logsumexp_m( log(1/3) + log N(T_obs(i) | mu_m(i), C_m,ii + sigma_obs,i^2 + sigma_cal^2) ) "
            "and sum LPD_1D_mix(i) across the two epochs (keeping pooled and mixture marginals separate)."
        ),
        "missing_visit_fallback_rule": (
            "If exactly one of E44 or E48 is obtained and passes usability criteria, immediately score the surviving "
            "epoch's 1D marginal LPD using S_ii = C_M,ii + sigma_obs,i^2 + sigma_cal^2 (including the 1D 3-component "
            "mixture marginal; any documented common calibration uncertainty sigma_cal applies to the surviving "
            "measurement) strictly as an INTERIM diagnostic (never double-counted). Once designated backup E55 "
            "(2028-01-06, JWST elong 114.97 deg) is observed and passes usability criteria, the pre-frozen bivariate "
            "pair (survivor, E55) - using the exact 2x2 submatrix archived in backup_pair_E44_E55 or backup_pair_E48_E55 "
            "of each comparator and mixture component - REPLACES (E44, E48) as the primary bivariate test statistic. "
            "If NEITHER E44 nor E48 is obtained or passes usability criteria, explicitly record that no pre-specified "
            "two-epoch prospective test exists within this freeze (if E55 alone is later obtained and usable, score it "
            "strictly as a single-epoch 1D marginal diagnostic only)."
        ),
        "scientific_interpretation_rule": (
            "Assess three distinct questions separately: (1) rejection of constant-period Linear_ephemeris and fitted-jitter "
            "Timing_Jitter_Null_H6, (2) discrimination of the secondary ~0.30 alias (where H1_multimode_3D_mixture separates "
            f"from Rival_data_peak_sine by {sep_pk_44_min:+.2f} min at E44 and {sep_pk_48_min:+.2f} min at E48, and from "
            f"Rival_literal_0p300_sine by {sep_lit_44_min:+.2f} min at E44 and {sep_lit_48_min:+.2f} min at E48; no >10 sigma "
            "overclaim), and (3) causal gravitational phase-locking vs uncoupled Fixed_Radica_sine (which differ by only "
            f"{sep_rad_44_s:+.2f} s at E44 and {sep_rad_48_s:+.2f} s at E48) and circular-b H5b_b_circ_3D (which sits "
            f"{sep_h5b_44_s:+.2f} s, {sep_h5b_48_s:+.2f} s, and {sep_h5b_55_s:+.2f} s relative to H1_multimode at E44, E48, "
            "and E55), requiring multi-epoch phase drift or independent dynamical/shape tests to separate."
        ),
        "dynamic_separation_summary": {
            "h1_mix_minus_rival_peak_E44_min": sep_pk_44_min,
            "h1_mix_minus_rival_peak_E48_min": sep_pk_48_min,
            "h1_mix_minus_rival_literal_E44_min": sep_lit_44_min,
            "h1_mix_minus_rival_literal_E48_min": sep_lit_48_min,
            "h1_mix_minus_radica_E44_s": sep_rad_44_s,
            "h1_mix_minus_radica_E48_s": sep_rad_48_s,
            "h5b_minus_h1_mix_E44_s": sep_h5b_44_s,
            "h5b_minus_h1_mix_E48_s": sep_h5b_48_s,
            "h5b_minus_h1_mix_E55_s": sep_h5b_55_s,
        },
        "bivariate_E44_E48_comparators": biv_comparators,
        "key_epoch_forecasts": key_rows,
    }
    return df_pred, protocol, derived_time_diag


def run_protocol_scoring_unit_tests(protocol: dict) -> dict:
    """Synthetic unit tests (zero future data!) exercising primary bivariate, exact-mixture,
    pooled-marginal, exact-mixture-marginal, and 1D survivor rules across ALL 3 epoch pairs
    (E44,E48), (E44,E55), (E48,E55) at BOTH sigma_cal=0 s and sigma_cal=5 s."""
    comps = protocol["bivariate_E44_E48_comparators"]
    mix_entry = comps["H1_multimode_3D_mixture"]
    mix_components = mix_entry["mixture_components"]
    ep_idx = {44: 0, 48: 1, 55: 2}

    def lpd_biv(y_bjd: np.ndarray, mu_bjd: np.ndarray, C_m: np.ndarray, sig_obs: np.ndarray, sig_cal: float) -> float:
        r = (y_bjd - mu_bjd) * 86400.0
        S = C_m + np.diag(sig_obs ** 2) + (sig_cal ** 2) * np.ones((2, 2), dtype=float)
        sign, logdet = np.linalg.slogdet(S)
        assert sign > 0.0, "Non-PD total bivariate covariance S"
        return float(-0.5 * (float(r @ np.linalg.solve(S, r)) + float(logdet) + 2.0 * math.log(2.0 * math.pi)))

    def lpd_1d(y_bjd: float, mu_bjd: float, var_m: float, sig_obs: float, sig_cal: float) -> float:
        r = (y_bjd - mu_bjd) * 86400.0
        s_ii = float(var_m) + float(sig_obs) ** 2 + float(sig_cal) ** 2
        assert s_ii > 0.0
        return float(-0.5 * ((r * r) / s_ii + math.log(2.0 * math.pi * s_ii)))

    def lse(vals: list[float]) -> float:
        m = max(vals)
        return float(m + math.log(sum(math.exp(v - m) for v in vals)))

    def extract_pair(entry: dict, e1: int, e2: int) -> tuple[np.ndarray, np.ndarray]:
        i1, i2 = ep_idx[e1], ep_idx[e2]
        mu3 = np.array(entry["mu_E44_E48_E55_bjd_tdb"], dtype=float)
        C3 = np.array(entry["cov_3x3_E44_E48_E55_s2"], dtype=float)
        return np.array([mu3[i1], mu3[i2]], dtype=float), C3[np.ix_([i1, i2], [i1, i2])]

    mu_pool_3 = np.array(mix_entry["mu_E44_E48_E55_bjd_tdb"], dtype=float)
    sig_obs_pair = np.array([8.0, 10.0], dtype=float)
    shift_pair_s = np.array([+10.0, -10.0], dtype=float)

    results: dict = {
        "unit_test_note": "Artificial observations at pooled mean + (+10, -10) s with sigma_obs=(8, 10) s; zero future data used.",
        "pairs": {},
        "all_scores_finite": True,
        "marginal_diagonal_matches_joint_diag": True,
    }
    for e1, e2 in ((44, 48), (44, 55), (48, 55)):
        pkey = f"E{e1}_E{e2}"
        y_pair = np.array([mu_pool_3[ep_idx[e1]], mu_pool_3[ep_idx[e2]]], dtype=float) + shift_pair_s / 86400.0
        pair_out = {}
        for sig_cal in (0.0, 5.0):
            ckey = f"sigma_cal_{int(sig_cal)}s"
            all_biv = {}
            all_marg = {}
            for cname, centry in comps.items():
                mu_p, C_p = extract_pair(centry, e1, e2)
                S_joint = C_p + np.diag(sig_obs_pair ** 2) + (sig_cal ** 2) * np.ones((2, 2), dtype=float)
                s_ii_0 = C_p[0, 0] + sig_obs_pair[0] ** 2 + sig_cal ** 2
                s_ii_1 = C_p[1, 1] + sig_obs_pair[1] ** 2 + sig_cal ** 2
                if abs(S_joint[0, 0] - s_ii_0) > 1e-12 or abs(S_joint[1, 1] - s_ii_1) > 1e-12:
                    results["marginal_diagonal_matches_joint_diag"] = False
                lb = lpd_biv(y_pair, mu_p, C_p, sig_obs_pair, sig_cal)
                lm = lpd_1d(float(y_pair[0]), float(mu_p[0]), float(C_p[0, 0]), float(sig_obs_pair[0]), sig_cal) + \
                     lpd_1d(float(y_pair[1]), float(mu_p[1]), float(C_p[1, 1]), float(sig_obs_pair[1]), sig_cal)
                if not (math.isfinite(lb) and math.isfinite(lm)):
                    results["all_scores_finite"] = False
                all_biv[cname] = lb
                all_marg[cname] = lm

            # Exact shared-mode 3-component joint mixture LPD & exact 1D-mixture marginal composite
            mix_joint_terms = []
            mix_1d_e1_terms = []
            mix_1d_e2_terms = []
            for comp in mix_components:
                mu_c, C_c = extract_pair(comp, e1, e2)
                lw = math.log(float(comp["weight"]))
                mix_joint_terms.append(lw + lpd_biv(y_pair, mu_c, C_c, sig_obs_pair, sig_cal))
                mix_1d_e1_terms.append(lw + lpd_1d(float(y_pair[0]), float(mu_c[0]), float(C_c[0, 0]), float(sig_obs_pair[0]), sig_cal))
                mix_1d_e2_terms.append(lw + lpd_1d(float(y_pair[1]), float(mu_c[1]), float(C_c[1, 1]), float(sig_obs_pair[1]), sig_cal))
            lpd_mix_joint = lse(mix_joint_terms)
            lpd_mix_1d_e1 = lse(mix_1d_e1_terms)
            lpd_mix_1d_e2 = lse(mix_1d_e2_terms)
            lpd_mix_marg = lpd_mix_1d_e1 + lpd_mix_1d_e2
            if not (math.isfinite(lpd_mix_joint) and math.isfinite(lpd_mix_marg)):
                results["all_scores_finite"] = False

            mu_pool_p, C_pool_p = extract_pair(mix_entry, e1, e2)
            lpd_pool_1d_e1 = lpd_1d(float(y_pair[0]), float(mu_pool_p[0]), float(C_pool_p[0, 0]), float(sig_obs_pair[0]), sig_cal)
            pair_out[ckey] = {
                "exact_mixture_joint_lpd": lpd_mix_joint,
                "pooled_gaussian_joint_lpd": all_biv["H1_multimode_3D_mixture"],
                "h6_joint_lpd": all_biv["Timing_Jitter_Null_H6"],
                "linear_joint_lpd": all_biv["Linear_ephemeris"],
                "h5b_joint_lpd": all_biv["H5b_b_circ_3D"],
                "exact_mixture_marginal_sum_lpd": lpd_mix_marg,
                "pooled_gaussian_marginal_sum_lpd": all_marg["H1_multimode_3D_mixture"],
                "survivor_first_epoch_1d_mixture_lpd": lpd_mix_1d_e1,
                "survivor_first_epoch_1d_pooled_lpd": lpd_pool_1d_e1,
            }
        results["pairs"][pkey] = pair_out
    assert results["all_scores_finite"] and results["marginal_diagonal_matches_joint_diag"]
    return results
