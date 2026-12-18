"""Master offline reproduction script for K2-18 b Round 6 (p2_bundle_v6).

Reproduces strictly offline (zero direct network imports, PYTHONHASHSEED=0, 0 B stderr):
  1. All 23 median-cadence bin-integrated 9-subsample scaled-coordinate Matern-3/2 GP
     streams (16 primary + 7 common-wavelength 2.89-3.06 um), asserting 23/23 gp_success=True,
     plus un-rebinned 60-s grid GP verification across all 7 common-wavelength visits.
  2. Simultaneous 4-stream correlated-detector shared-geometry E21/E22 flux fit
     (lambda=0, 0.5, 0.9; fixed-b ingress tests including recovered Row 91 H5b, H1_opt,
     H1_alt, H1b; du1 +/-0.04 LD).
  3. 7-visit 4-band color consistency (28 streams), measured half-transit co-motion,
     exact 9! permutation & 10k 3-family search FAR, and conditional train-only holdout.
  4. Exact DOP853 (rtol=1e-11, atol=1e-13) verification of ALL 17 3-body/4-body dynamical
     families (including recovered Row 91 H5b and N=185 consistent-objective H7) with 100%
     ledger-to-JSON reconciliation, ALL 5 independent-phase controls (C1..C5), H6 timing-jitter
     null, and separate 7-visit HST tension check.
  5. Conditional 3x3 (E44, E48, E55) frozen 2027-2028 prospective forecasts & protocol across
     ALL 11 comparators + 3 mixture components (scale-aware rank-2 PSD Linear_ephemeris check,
     13/14 full-rank PD, 42/42 pairwise PD, 14/14 observed-total PD, tightened 1e-11 s^2 H6
     design-matrix guard, and sigma_cal={0, 5 s} scoring unit tests across all 3 pairs).
  6. 4-population restricted synthetic fixed-Radica blind gate (injected with N=178 BIC winner).
  7. Single-visit GP-covariance residual dip scan (B.E2.[NULL], with 300 s rho floor disclosed)
     & empirical completeness.
  8. All four 300-dpi publication figures (figures_v6.py) AND programmatic REPORT.md +
     RED_TEAM_AUDIT.md (generate_reports.py) with traceable conditional self-audit assertions.
"""
from __future__ import annotations

import json
import math
import os
import re
import sys
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

BUNDLE_DIR = Path(__file__).resolve().parent
DATA_DIR = BUNDLE_DIR / "data"
LC_DIR = DATA_DIR / "clean_lcs"
OUT_DIR = BUNDLE_DIR / "outputs"
FIG_DIR = BUNDLE_DIR / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)
FIG_DIR.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(BUNDLE_DIR))

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import chi2 as chi2_dist
from scipy.stats import pearsonr

from figures_v6 import make_fig1, make_fig2, make_fig3, make_fig4
from generate_reports import render_all_reports
from injections_and_forecasts import (
    build_frozen_2027_2028_forecasts,
    run_matched_rule_injections,
    run_protocol_scoring_unit_tests,
)
from nbody3d_solver import (
    P_B_NOM,
    P_ROT,
    T0_ANCHOR_REF,
    evaluate_3body_state,
    evaluate_4body_state,
    fit_independent_phase_controls,
    score_rv_residuals,
    verify_stability,
)
from photometry_engine import (
    LD_BY_MODE,
    PER_REF,
    T0_REF,
    cyclic_shift_error_single,
    fit_half_transit_measured_cov,
    fit_stream_gp,
    fit_stream_white,
    paired_cyclic_shift_error,
    retrospective_holdout_predictive,
    run_shared_geometry_e21_e22_fit,
    single_visit_dip_scan_and_completeness,
    weighted_linear_and_sine,
)

P_C_RADICA = 9.2072
F_RADICA = 1.0 - ((PER_REF / P_C_RADICA) % 1.0)


def sanitize_json(obj):
    if isinstance(obj, dict):
        return {str(k): sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [sanitize_json(v) for v in obj]
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        val = float(obj)
        return None if not math.isfinite(val) else val
    if isinstance(obj, np.ndarray):
        return sanitize_json(obj.tolist())
    return obj


def load_rv_data() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    harps = []
    for line in (DATA_DIR / "harps_cloutier2019.tsv").read_text(encoding="utf-8").splitlines():
        if not line or line.startswith("#"):
            continue
        parts = line.split("\t")
        if len(parts) >= 3:
            try:
                bjd = float(parts[0])
                if bjd < 2400000.0:
                    bjd += 2450000.0
                harps.append((bjd, float(parts[1]), float(parts[2]), 0))
            except ValueError:
                continue
    df_c = pd.read_csv(DATA_DIR / "carmenes_sarkis2018.csv")
    carm = [(float(r.bjd), float(r.rv), float(r.e_rv), 1) for r in df_c.itertuples()]
    arr = np.array(harps + carm, dtype=float)
    return arr[:, 0], arr[:, 1], arr[:, 2], arr[:, 3].astype(int)


def run_rv_periodogram(rv_t: np.ndarray, rv_y: np.ndarray, rv_e: np.ndarray, rv_inst: np.ndarray) -> dict:
    dt = rv_t - T0_ANCHOR_REF
    sig = np.sqrt(rv_e ** 2 + np.where(rv_inst == 0, 3.0, 3.5) ** 2)
    is_h = (rv_inst == 0).astype(float)
    is_c = (rv_inst == 1).astype(float)
    ph_b = 2.0 * math.pi * dt / PER_REF
    ph_r = 2.0 * math.pi * dt / P_ROT
    X0 = np.column_stack([is_h, is_c, np.cos(ph_b), np.sin(ph_b), np.cos(ph_r), np.sin(ph_r)])
    b0 = np.linalg.lstsq(X0 / sig[:, None], rv_y / sig, rcond=None)[0]
    chi2_0 = float(np.sum(((rv_y - X0 @ b0) / sig) ** 2))

    p_grid = np.round(np.arange(8.850, 9.3505, 0.001), 4)
    dchi2 = np.empty(len(p_grid), dtype=float)
    for k, pc in enumerate(p_grid):
        ph_c = 2.0 * math.pi * dt / pc
        X = np.column_stack([X0, np.cos(ph_c), np.sin(ph_c)])
        b = np.linalg.lstsq(X / sig[:, None], rv_y / sig, rcond=None)[0]
        chi2_k = float(np.sum(((rv_y - X @ b) / sig) ** 2))
        dchi2[k] = chi2_0 - chi2_k

    idx_9208 = int(np.argmin(np.abs(p_grid - 9.208)))
    idx_8998 = int(np.argmin(np.abs(p_grid - 8.998)))
    idx_8962 = int(np.argmin(np.abs(p_grid - 8.962)))
    return {
        "no_c_chi2_rv": chi2_0,
        "p_grid": p_grid,
        "dchi2_grid": dchi2,
        "dchi2_at_9p208": float(dchi2[idx_9208]),
        "dchi2_at_8p998": float(dchi2[idx_8998]),
        "dchi2_at_8p962": float(dchi2[idx_8962]),
        "pref_9p208_vs_8p998": float(dchi2[idx_9208] - dchi2[idx_8998]),
    }


def main() -> None:
    print("[1/9] Fitting all 16 primary JWST detector/order streams (bin-integrated, scaled GP)...", flush=True)
    df_rec = pd.read_csv(DATA_DIR / "jwst_raw_receipts_and_clocks.csv")
    df_band_meta = pd.read_csv(DATA_DIR / "jwst_band_metadata.csv")
    df_ext = pd.read_csv(DATA_DIR / "k218_external_published_jwst.csv")
    df_cmp = pd.read_csv(DATA_DIR / "k218_external_comparisons.csv")
    df_arch = pd.read_csv(DATA_DIR / "k218_archival_transits.csv")
    df_hz_fut = pd.read_csv(DATA_DIR / "horizons_jwst_2027_2028_check.csv")

    ext_map = {int(r.ep_jwst): (float(r.t0_bjd), float(r.err_min)) for r in df_ext.itertuples()}

    visit_rows = []
    diag_rows = []
    half_rows = []
    streams_for_dips = []
    visit_templates = []
    e21_e22_lcs = {}
    e21_s_pair, e22_s_pair = [], []
    activity_mask_shifts = {}
    stream_cache = {}

    for r in df_rec.itertuples():
        ep = int(r.ep)
        obs_key = str(r.obs_key)
        mode = str(r.mode)
        eff_s = float(r.effinttm_s)
        t_pred = T0_REF + ep * PER_REF
        s_names = ["NRS1", "NRS2"] if mode in ("G395H", "G235H") else (["SOSS_ORD1"] if mode == "SOSS" else ["MIRI"])

        w_list, g_list, t_list, f_list, n_list, act_list = [], [], [], [], [], []
        for sn in s_names:
            lc = pd.read_csv(LC_DIR / f"ep{ep:02d}_{sn}.csv")
            t = lc["time_bjd_tdb"].to_numpy(dtype=float)
            f = lc["flux"].to_numpy(dtype=float)
            nb = lc["n_int_bin"].to_numpy(dtype=float)
            act = lc["activity_frac"].to_numpy(dtype=float)
            wf = fit_stream_white(t, f, t_pred, mode, eff_s, n_int_bin=nb)
            gf = fit_stream_gp(t, f, wf, mode, eff_s, n_int_bin=nb)
            w_list.append(wf); g_list.append(gf); t_list.append(t); f_list.append(f); n_list.append(nb); act_list.append(act)
            stream_cache[(ep, sn)] = (t, f, nb, act, wf, gf, mode, eff_s)
            if ep == 21:
                e21_s_pair.append({"t": t, "f": f, "n_int_bin": nb, "t0_bjd": gf["t0_bjd"], "effinttm_s": eff_s,
                                   "gp_amp_ppm": gf["gp_amp_ppm"], "gp_rho_s": gf["gp_rho_s"],
                                   "gp_sigw_ppm": gf["gp_sigw_ppm"], "gp_sigw_orig_ppm": gf["gp_sigw_orig_ppm"]})
            if ep == 22:
                e22_s_pair.append({"t": t, "f": f, "n_int_bin": nb, "t0_bjd": gf["t0_bjd"], "effinttm_s": eff_s,
                                   "gp_amp_ppm": gf["gp_amp_ppm"], "gp_rho_s": gf["gp_rho_s"],
                                   "gp_sigw_ppm": gf["gp_sigw_ppm"], "gp_sigw_orig_ppm": gf["gp_sigw_orig_ppm"]})

        if len(s_names) == 2:
            c1, c2, c_comb = paired_cyclic_shift_error(
                t_list[0], w_list[0], t_list[1], w_list[1], mode, eff_s,
                n1=n_list[0], n2=n_list[1], full_refit=(ep in (21, 22)), max_lags=90,
            )
            cyc_errs = [c1, c2]
            iv1 = 1.0 / (g_list[0]["t0_err_gp_s"] ** 2)
            iv2 = 1.0 / (g_list[1]["t0_err_gp_s"] ** 2)
            t0_gp = (iv1 * g_list[0]["t0_bjd"] + iv2 * g_list[1]["t0_bjd"]) / (iv1 + iv2)
            err_gp_s = max(1.0 / math.sqrt(iv1 + iv2), min(g_list[0]["t0_err_gp_s"], g_list[1]["t0_err_gp_s"]))
            iw1 = 1.0 / (w_list[0]["t0_err_s"] ** 2)
            iw2 = 1.0 / (w_list[1]["t0_err_s"] ** 2)
            t0_white = (iw1 * w_list[0]["t0_bjd"] + iw2 * w_list[1]["t0_bjd"]) / (iw1 + iw2)
            err_white_cyc_s = max(c_comb, 1.0 / math.sqrt(iw1 + iw2))
            n1_minus_n2_s = (g_list[0]["t0_bjd"] - g_list[1]["t0_bjd"]) * 86400.0
            n1_minus_n2_err_s = math.hypot(g_list[0]["t0_err_gp_s"], g_list[1]["t0_err_gp_s"])
            t14_val = 0.5 * (w_list[0]["t14_min"] + w_list[1]["t14_min"])
            t14_err = 0.5 * math.hypot(w_list[0]["t14_err_min"], w_list[1]["t14_err_min"])
            rp_val = 0.5 * (g_list[0]["rp"] + g_list[1]["rp"])
            t0_adopt, err_adopt_s = t0_gp, err_gp_s
            pref_idx = 0 if g_list[0]["t0_err_gp_s"] <= g_list[1]["t0_err_gp_s"] else 1
        else:
            c1 = cyclic_shift_error_single(t_list[0], w_list[0], mode, eff_s, n_int_bin=n_list[0], full_refit=True, max_lags=70)
            cyc_errs = [c1]
            t0_gp = g_list[0]["t0_bjd"]
            err_gp_s = max(g_list[0]["t0_err_gp_s"], c1)
            t0_white = w_list[0]["t0_bjd"]
            err_white_cyc_s = max(c1, w_list[0]["t0_err_s"])
            n1_minus_n2_s = float("nan")
            n1_minus_n2_err_s = float("nan")
            t14_val = w_list[0]["t14_min"]
            t14_err = w_list[0]["t14_err_min"]
            rp_val = g_list[0]["rp"]
            t0_adopt, err_adopt_s = t0_gp, err_gp_s
            pref_idx = 0

        for k, sn in enumerate(s_names):
            wf, gf = w_list[k], g_list[k]
            diag_rows.append({
                "stream_group": "primary", "ep": ep, "obs_key": obs_key, "mode": mode, "stream": sn,
                "n_bins_orig": gf["n_bins_orig"], "n_bins_gp": gf["n_bins_gp"],
                "bin_dur_orig_s": gf["bin_dur_orig_s"], "bin_dur_gp_s": gf["bin_dur_gp_s"],
                "n_int_total": gf["n_int_total"],
                "white_success": wf["success"], "white_status": wf["status"], "white_nfev": wf["nfev"],
                "gp_success": gf["success"], "gp_status": gf["status"], "gp_nfev": gf["nfev"],
                "gp_at_bounds": gf["at_bounds"], "gp_rho_at_lower_bound": gf["rho_at_lower_bound"],
                "gp_nll": gf["nll"],
                "t0_white_bjd": wf["t0_bjd"], "err_white_s": wf["t0_err_s"], "err_cyclic_s": cyc_errs[k],
                "t0_gp_bjd": gf["t0_bjd"], "err_gp_curv_s": gf["t0_err_curv_s"],
                "err_gp_prof_s": gf["t0_err_prof_s"], "err_gp_adopted_s": gf["t0_err_gp_s"],
                "gp_amp_ppm": gf["gp_amp_ppm"], "gp_rho_s": gf["gp_rho_s"],
                "gp_sigw_ppm": gf["gp_sigw_ppm"], "gp_sigw_orig_ppm": gf["gp_sigw_orig_ppm"],
                "rms_white_ppm": wf["rms_ppm"], "t14_min": wf["t14_min"], "t14_err_min": wf["t14_err_min"],
            })
            streams_for_dips.append({
                "ep": ep, "obs_key": obs_key, "mode": mode, "stream": sn,
                "t": t_list[k], "n_int_bin": n_list[k], "t0_bjd": gf["t0_bjd"],
                "resid_white": gf["resid_white"], "resid_raw": gf["resid_raw"],
                "gp_amp_ppm": gf["gp_amp_ppm"], "gp_rho_s": gf["gp_rho_s"],
                "gp_sigw_ppm": gf["gp_sigw_ppm"], "gp_sigw_orig_ppm": gf["gp_sigw_orig_ppm"],
                "rp": gf["rp"], "ars": gf["ars"], "effinttm_s": eff_s,
            })

        if ep in (4, 11):
            shifts = {}
            for k, sn in enumerate(s_names):
                m_clean = act_list[k] <= 0.0
                wf_m = fit_stream_white(t_list[k][m_clean], f_list[k][m_clean], t_pred, mode, eff_s, n_int_bin=n_list[k][m_clean], fix_ars=w_list[k]["ars"])
                shifts[sn] = float((wf_m["t0_bjd"] - w_list[k]["t0_bjd"]) * 86400.0)
            activity_mask_shifts[f"E{ep:02d}"] = shifts

        hp = fit_half_transit_measured_cov(
            t_list[pref_idx], f_list[pref_idx] - g_list[pref_idx]["gp_mean"],
            t0_adopt, g_list[pref_idx]["rp"], g_list[pref_idx]["ars"], mode, eff_s, n_int_bin=n_list[pref_idx],
        )
        half_rows.append({
            "ep": ep, "obs_key": obs_key, "mode": mode, "stream": s_names[pref_idx],
            "t_ing_bjd": hp["t_ing_bjd"], "err_ing_s": hp["err_ing_s"],
            "t_egr_bjd": hp["t_egr_bjd"], "err_egr_s": hp["err_egr_s"],
        })

        wl_med_map = {"G395H": 3.85, "G235H": 2.35, "SOSS": 1.80, "MIRI_LRS": 8.00}
        visit_templates.append({
            "ep": ep, "mode": mode, "t": t_list[pref_idx], "n_int_bin": n_list[pref_idx],
            "t0_bjd": t0_adopt, "err_s": err_adopt_s, "rp": g_list[pref_idx]["rp"],
            "ars": g_list[pref_idx]["ars"], "effinttm_s": eff_s,
            "gp_amp_ppm": g_list[pref_idx]["gp_amp_ppm"], "gp_rho_s": g_list[pref_idx]["gp_rho_s"],
            "gp_sigw_ppm": g_list[pref_idx]["gp_sigw_ppm"], "gp_sigw_orig_ppm": g_list[pref_idx]["gp_sigw_orig_ppm"],
            "wl_med_um": wl_med_map[mode],
        })

        diff_pub_s = (t0_adopt - ext_map[ep][0]) * 86400.0 if ep in ext_map else float("nan")
        visit_rows.append({
            "ep": ep, "obs_key": obs_key, "mode": mode,
            "t0_bjd": t0_adopt, "err_s": err_adopt_s, "err_min": err_adopt_s / 60.0,
            "t0_white_bjd": t0_white, "err_white_cyc_s": err_white_cyc_s,
            "nrs1_minus_nrs2_s": n1_minus_n2_s, "nrs1_minus_nrs2_err_s": n1_minus_n2_err_s,
            "t14_min": t14_val, "t14_err_min": t14_err, "rp_rs": rp_val,
            "diff_vs_pub_s": diff_pub_s,
        })

        if ep in (21, 22):
            for k, sn in enumerate(s_names):
                e21_e22_lcs[f"E{ep}_{sn}"] = {
                    "t": t_list[k], "f_corr": f_list[k] - g_list[k]["gp_mean"], "model": g_list[k]["mean_model"],
                }

    df_visits = pd.DataFrame(visit_rows)
    df_half = pd.DataFrame(half_rows)

    print("[2/9] Running frequency analysis, 9! perm, FAR, common-wavelength (7 streams) & 23/23 check...", flush=True)
    epochs_arr = df_visits["ep"].to_numpy(dtype=float)
    t0_arr = df_visits["t0_bjd"].to_numpy(dtype=float)
    err_arr = df_visits["err_s"].to_numpy(dtype=float)
    freq_res = weighted_linear_and_sine(epochs_arr, t0_arr, err_arr, F_RADICA)
    freq_res["t0_obs_bjd"] = t0_arr
    freq_res["err_obs_s"] = err_arr

    p_lin = freq_res["p_lin_d"]
    t0_lin = freq_res["t0_lin_bjd"]
    df_visits["ttv_min"] = (df_visits["t0_bjd"] - (t0_lin + df_visits["ep"] * p_lin)) * 1440.0
    df_visits["ttv_sigma"] = (df_visits["ttv_min"] * 60.0) / df_visits["err_s"]
    df_half["oc_ing_min"] = (df_half["t_ing_bjd"] - (t0_lin + df_half["ep"] * p_lin)) * 1440.0
    df_half["oc_egr_min"] = (df_half["t_egr_bjd"] - (t0_lin + df_half["ep"] * p_lin)) * 1440.0

    freq_white = weighted_linear_and_sine(
        epochs_arr, df_visits["t0_white_bjd"].to_numpy(dtype=float),
        df_visits["err_white_cyc_s"].to_numpy(dtype=float), F_RADICA,
    )

    m_g395 = (df_visits["mode"] == "G395H").to_numpy()
    eg, tg, sg_err = epochs_arr[m_g395], t0_arr[m_g395], err_arr[m_g395]
    yg = (tg - T0_REF - eg * PER_REF) * 86400.0
    Xg = np.column_stack([np.ones(len(eg)), eg])
    bg = np.linalg.lstsq(Xg / sg_err[:, None], yg / sg_err, rcond=None)[0]
    chi2_g395 = float(np.sum(((yg - Xg @ bg) / sg_err) ** 2))

    modes_u = ["G395H", "G235H", "SOSS", "MIRI_LRS"]
    y_all = (t0_arr - T0_REF - epochs_arr * PER_REF) * 86400.0
    X4 = np.column_stack([(df_visits["mode"] == m).to_numpy(dtype=float) for m in modes_u] + [epochs_arr])
    b4 = np.linalg.lstsq(X4 / err_arr[:, None], y_all / err_arr, rcond=None)[0]
    chi2_4mode = float(np.sum(((y_all - X4 @ b4) / err_arr) ** 2))

    m_clean6 = ~df_visits["ep"].isin([0, 4, 11]).to_numpy()
    ec6, yc6, sc6 = epochs_arr[m_clean6], y_all[m_clean6], err_arr[m_clean6]
    X6 = np.column_stack([np.ones(len(ec6)), ec6])
    b6 = np.linalg.lstsq(X6 / sc6[:, None], yc6 / sc6, rcond=None)[0]
    chi2_drop0411 = float(np.sum(((yc6 - X6 @ b6) / sc6) ** 2))

    loo_reds = []
    for di in range(len(epochs_arr)):
        m = np.arange(len(epochs_arr)) != di
        Xm = np.column_stack([np.ones(np.sum(m)), epochs_arr[m]])
        bm = np.linalg.lstsq(Xm / err_arr[m, None], y_all[m] / err_arr[m], rcond=None)[0]
        loo_reds.append(float(np.sum(((y_all[m] - Xm @ bm) / err_arr[m]) ** 2)) / (len(epochs_arr) - 3))
    min_loo_chi2_red = float(min(loo_reds))

    e_ext = df_ext["ep_jwst"].to_numpy(dtype=float)
    y_ext = (df_ext["t0_bjd"].to_numpy(dtype=float) - T0_REF - e_ext * PER_REF) * 86400.0
    s_ext = df_ext["err_min"].to_numpy(dtype=float) * 60.0
    X_ext = np.column_stack([np.ones(len(e_ext)), e_ext])
    b_ext = np.linalg.lstsq(X_ext / s_ext[:, None], y_ext / s_ext, rcond=None)[0]
    chi2_ext7 = float(np.sum(((y_ext - X_ext @ b_ext) / s_ext) ** 2))
    hu21 = df_ext[df_ext["ep_jwst"] == 21].iloc[0]
    hu22 = df_ext[df_ext["ep_jwst"] == 22].iloc[0]
    hu_step_s = float(((hu22["t0_bjd"] - hu21["t0_bjd"]) - p_lin) * 86400.0)
    hu_step_err_s = float(math.hypot(hu21["err_min"] * 60.0, hu22["err_min"] * 60.0))

    # Common-wavelength 2.89-3.06 um across ALL 7 NIRSpec visits (logged directly in df_diag!)
    cw_rows = []
    cw_cache = {}
    for bm in df_band_meta[df_band_meta["kind"] == "common_2p89_3p06"].itertuples():
        ep = int(bm.ep)
        mode = str(bm.mode)
        eff_s = float(df_rec.loc[df_rec["ep"] == ep, "effinttm_s"].iloc[0])
        lc = pd.read_csv(LC_DIR / bm.filename)
        t = lc["time_bjd_tdb"].to_numpy(dtype=float)
        f = lc["flux"].to_numpy(dtype=float)
        nb = lc["n_int_bin"].to_numpy(dtype=float)
        wf = fit_stream_white(t, f, T0_REF + ep * PER_REF, mode, eff_s, n_int_bin=nb, u_override=LD_BY_MODE["COMMON"])
        c_err = cyclic_shift_error_single(t, wf, mode, eff_s, n_int_bin=nb, full_refit=(ep in (21, 22)), max_lags=80)
        gf = fit_stream_gp(t, f, wf, mode, eff_s, n_int_bin=nb, u_override=LD_BY_MODE["COMMON"], fix_ars=wf["ars"])
        cw_cache[ep] = (t, f, nb, wf, gf, mode, eff_s)
        diag_rows.append({
            "stream_group": "common_2p89_3p06", "ep": ep, "obs_key": bm.obs_key, "mode": mode, "stream": f"CW_{bm.band}",
            "n_bins_orig": gf["n_bins_orig"], "n_bins_gp": gf["n_bins_gp"],
            "bin_dur_orig_s": gf["bin_dur_orig_s"], "bin_dur_gp_s": gf["bin_dur_gp_s"],
            "n_int_total": gf["n_int_total"],
            "white_success": wf["success"], "white_status": wf["status"], "white_nfev": wf["nfev"],
            "gp_success": gf["success"], "gp_status": gf["status"], "gp_nfev": gf["nfev"],
            "gp_at_bounds": gf["at_bounds"], "gp_rho_at_lower_bound": gf["rho_at_lower_bound"],
            "gp_nll": gf["nll"],
            "t0_white_bjd": wf["t0_bjd"], "err_white_s": wf["t0_err_s"], "err_cyclic_s": c_err,
            "t0_gp_bjd": gf["t0_bjd"], "err_gp_curv_s": gf["t0_err_curv_s"],
            "err_gp_prof_s": gf["t0_err_prof_s"], "err_gp_adopted_s": gf["t0_err_gp_s"],
            "gp_amp_ppm": gf["gp_amp_ppm"], "gp_rho_s": gf["gp_rho_s"],
            "gp_sigw_ppm": gf["gp_sigw_ppm"], "gp_sigw_orig_ppm": gf["gp_sigw_orig_ppm"],
            "rms_white_ppm": wf["rms_ppm"], "t14_min": wf["t14_min"], "t14_err_min": wf["t14_err_min"],
        })
        cw_rows.append({
            "ep": ep, "obs_key": bm.obs_key, "mode": mode, "band": bm.band,
            "wl_min_um": bm.wl_min_um, "wl_max_um": bm.wl_max_um, "n_cols_good": bm.n_cols_good,
            "gp_success": gf["success"], "gp_status": gf["status"],
            "t0_white_bjd": wf["t0_bjd"], "err_white_cyc_s": max(c_err, wf["t0_err_s"]),
            "t0_gp_bjd": gf["t0_bjd"], "err_gp_s": gf["t0_err_gp_s"],
        })
        if ep in (21, 22):
            e21_e22_lcs[f"E{ep}_CW"] = {"t": t, "f_corr": f - gf["gp_mean"], "model": gf["mean_model"]}

    df_diag = pd.DataFrame(diag_rows)
    assert int(df_diag["gp_success"].sum()) == len(df_diag), f"GP convergence failed: {int(df_diag['gp_success'].sum())}/{len(df_diag)}"
    df_cw = pd.DataFrame(cw_rows)

    cw21 = df_cw[df_cw["ep"] == 21].iloc[0]
    cw22 = df_cw[df_cw["ep"] == 22].iloc[0]
    cw_jump_gp_s = float(((cw22["t0_gp_bjd"] - cw21["t0_gp_bjd"]) - p_lin) * 86400.0)
    cw_jump_gp_err_s = float(math.hypot(cw21["err_gp_s"], cw22["err_gp_s"]))
    cw_jump_w_s = float(((cw22["t0_white_bjd"] - cw21["t0_white_bjd"]) - p_lin) * 86400.0)
    cw_jump_w_err_s = float(math.hypot(cw21["err_white_cyc_s"], cw22["err_white_cyc_s"]))

    e_cw = df_cw["ep"].to_numpy(dtype=float)
    y_cw = (df_cw["t0_gp_bjd"].to_numpy(dtype=float) - T0_REF - e_cw * PER_REF) * 86400.0
    s_cw = df_cw["err_gp_s"].to_numpy(dtype=float)
    X_cw = np.column_stack([np.ones(len(e_cw)), e_cw])
    b_cw = np.linalg.lstsq(X_cw / s_cw[:, None], y_cw / s_cw, rcond=None)[0]
    chi2_cw7 = float(np.sum(((y_cw - X_cw @ b_cw) / s_cw) ** 2))

    # Original un-rebinned 60-s grid GP sensitivity check on E21 & E22 (broadband) AND ALL 7 common-wavelength visits!
    orig60_broad = {}
    for ep_k in (21, 22):
        ts_o, es_o = [], []
        for sn in ("NRS1", "NRS2"):
            t, f, nb, _, wf0, _, mk, ek = stream_cache[(ep_k, sn)]
            g60 = fit_stream_gp(t, f, wf0, mk, ek, n_int_bin=nb, no_rebin=True)
            ts_o.append(g60["t0_bjd"]); es_o.append(g60["t0_err_gp_s"])
        iv1, iv2 = 1.0 / (es_o[0] ** 2), 1.0 / (es_o[1] ** 2)
        orig60_broad[ep_k] = ((iv1 * ts_o[0] + iv2 * ts_o[1]) / (iv1 + iv2), max(1.0 / math.sqrt(iv1 + iv2), min(es_o)))
    e21_22_orig60_broad_s = float(((orig60_broad[22][0] - orig60_broad[21][0]) - p_lin) * 86400.0)
    e21_22_orig60_broad_err_s = float(math.hypot(orig60_broad[21][1], orig60_broad[22][1]))

    cw_orig60_ep, cw_orig60_t0, cw_orig60_err = [], [], []
    cw_orig60_map = {}
    for ep_c in sorted(cw_cache.keys()):
        tc, fc, nbc, wfc, _, mc, ec = cw_cache[ep_c]
        g60c = fit_stream_gp(tc, fc, wfc, mc, ec, n_int_bin=nbc, u_override=LD_BY_MODE["COMMON"], fix_ars=wfc["ars"], no_rebin=True)
        assert g60c["success"], f"Orig 60-s common-band GP failed at E{ep_c}"
        cw_orig60_ep.append(float(ep_c))
        cw_orig60_t0.append(float(g60c["t0_bjd"]))
        cw_orig60_err.append(float(g60c["t0_err_gp_s"]))
        cw_orig60_map[ep_c] = g60c
    e_cw60 = np.array(cw_orig60_ep, dtype=float)
    y_cw60 = (np.array(cw_orig60_t0, dtype=float) - T0_REF - e_cw60 * PER_REF) * 86400.0
    s_cw60 = np.array(cw_orig60_err, dtype=float)
    X_cw60 = np.column_stack([np.ones(len(e_cw60)), e_cw60])
    b_cw60 = np.linalg.lstsq(X_cw60 / s_cw60[:, None], y_cw60 / s_cw60, rcond=None)[0]
    chi2_cw7_orig60 = float(np.sum(((y_cw60 - X_cw60 @ b_cw60) / s_cw60) ** 2))
    e21_22_orig60_cw_s = float(((cw_orig60_map[22]["t0_bjd"] - cw_orig60_map[21]["t0_bjd"]) - p_lin) * 86400.0)
    e21_22_orig60_cw_err_s = float(math.hypot(cw_orig60_map[21]["t0_err_gp_s"], cw_orig60_map[22]["t0_err_gp_s"]))

    print("[3/9] Fitting ALL 28 4-band color light curves & honest train-only holdout...", flush=True)
    color_rows = []
    for bm in df_band_meta[df_band_meta["kind"] == "4band_color"].itertuples():
        ep = int(bm.ep)
        mode = str(bm.mode)
        eff_s = float(df_rec.loc[df_rec["ep"] == ep, "effinttm_s"].iloc[0])
        lc = pd.read_csv(LC_DIR / bm.filename)
        t = lc["time_bjd_tdb"].to_numpy(dtype=float)
        f = lc["flux"].to_numpy(dtype=float)
        nb = lc["n_int_bin"].to_numpy(dtype=float)
        t_vis = float(df_visits.loc[df_visits["ep"] == ep, "t0_bjd"].iloc[0])
        wf = fit_stream_white(t, f, t_vis, mode, eff_s, n_int_bin=nb)
        c_err = cyclic_shift_error_single(t, wf, mode, eff_s, n_int_bin=nb, full_refit=False)
        color_rows.append({
            "ep": ep, "obs_key": bm.obs_key, "mode": mode, "band": bm.band,
            "wl_min_um": bm.wl_min_um, "wl_max_um": bm.wl_max_um, "wl_med_um": bm.wl_med_um,
            "t0_bjd": wf["t0_bjd"], "err_white_s": wf["t0_err_s"], "err_s": max(c_err, wf["t0_err_s"]),
        })
    df_4band = pd.DataFrame(color_rows)
    chi2_4b_cyc, chi2_4b_w = 0.0, 0.0
    dt_vis_list = []
    for ep_u in sorted(df_4band["ep"].unique()):
        sub = df_4band[df_4band["ep"] == ep_u]
        wc = 1.0 / (sub["err_s"].to_numpy() ** 2)
        mu_c = float(np.sum(wc * sub["t0_bjd"].to_numpy()) / np.sum(wc))
        chi2_4b_cyc += float(np.sum(wc * ((sub["t0_bjd"].to_numpy() - mu_c) * 86400.0) ** 2))
        ww = 1.0 / (sub["err_white_s"].to_numpy() ** 2)
        mu_w = float(np.sum(ww * sub["t0_bjd"].to_numpy()) / np.sum(ww))
        chi2_4b_w += float(np.sum(ww * ((sub["t0_bjd"].to_numpy() - mu_w) * 86400.0) ** 2))
        for idx_r in sub.index:
            dt_vis_list.append((idx_r, (df_4band.loc[idx_r, "t0_bjd"] - mu_c) * 86400.0))
    for idx_r, dv in dt_vis_list:
        df_4band.loc[idx_r, "dt_vs_visit_s"] = dv

    sub22 = df_4band[df_4band["ep"] == 22].sort_values("wl_med_um")
    e22_b_minus_r_s = float((sub22.iloc[0]["t0_bjd"] - sub22.iloc[-1]["t0_bjd"]) * 86400.0)
    e22_b_minus_r_err_s = float(math.hypot(sub22.iloc[0]["err_s"], sub22.iloc[-1]["err_s"]))
    band_summary = {
        "n_visits": 7, "n_bands": 28, "dof": 21,
        "chi2_21dof": chi2_4b_cyc, "p_21dof": float(chi2_dist.sf(chi2_4b_cyc, 21)),
        "chi2_21dof_white": chi2_4b_w, "p_21dof_white": float(chi2_dist.sf(chi2_4b_w, 21)),
        "e22_short_minus_long_s": e22_b_minus_r_s, "e22_short_minus_long_err_s": e22_b_minus_r_err_s,
    }

    r_ie = float(pearsonr(df_half["oc_ing_min"], df_half["oc_egr_min"]).statistic)
    r_loo = [float(pearsonr(df_half["oc_ing_min"].drop(i), df_half["oc_egr_min"].drop(i)).statistic) for i in df_half.index]
    g395_t14 = df_visits.loc[m_g395, "t14_min"].to_numpy(dtype=float)
    t14_summary = {
        "ing_egr_r": r_ie, "ing_egr_r_loo_min": float(min(r_loo)), "ing_egr_r_loo_max": float(max(r_loo)),
        "g395_t14_mean_min": float(np.mean(g395_t14)),
        "g395_t14_sd_sample_min": float(np.std(g395_t14, ddof=1)),
        "g395_t14_sd_pop_min": float(np.std(g395_t14, ddof=0)),
        "g395_only_chi2": chi2_g395, "four_mode_chi2": chi2_4mode,
    }

    holdout_res = retrospective_holdout_predictive(
        epochs_arr, t0_arr, err_arr, (epochs_arr <= 22), F_RADICA, freq_res["rival_freq"],
    )

    print("[4/9] Exact DOP853 (rtol=1e-11) verification of ALL 17 3D/4D models + ledger reconciliation + 5 controls...", flush=True)
    rv_t, rv_y, rv_e, rv_inst = load_rv_data()
    rv_scan = run_rv_periodogram(rv_t, rv_y, rv_e, rv_inst)

    saved_3d = json.loads((DATA_DIR / "nbody3d_best_solutions.json").read_text(encoding="utf-8"))
    df_ledger = pd.read_csv(DATA_DIR / "nbody3d_complete_search_ledger.csv")
    df_mcmc = pd.read_csv(DATA_DIR / "nbody3d_multimode_samples.csv")
    best_by_model = saved_3d["best_by_model"]

    df_hst7 = df_arch[df_arch["include_primary_hst"] == 1].copy()
    hst_t = df_hst7["t0_bjd_tdb_adopted"].to_numpy(dtype=float)
    hst_s = df_hst7["err_min"].to_numpy(dtype=float) * 60.0
    hst_ep = np.round((hst_t - T0_ANCHOR_REF) / P_B_NOM).astype(float)
    Xh = np.column_stack([np.ones(len(hst_ep)), hst_ep])
    yh = (hst_t - T0_ANCHOR_REF - hst_ep * P_B_NOM) * 86400.0
    bh = np.linalg.lstsq(Xh / hst_s[:, None], yh / hst_s, rcond=None)[0]
    p_hst7 = P_B_NOM + float(bh[1]) / 86400.0
    chi2_hst7_lin = float(np.sum(((yh - Xh @ bh) / hst_s) ** 2))
    hst_excess_s_orb = (p_hst7 - p_lin) * 86400.0

    t14_obs_g = df_visits.loc[m_g395, "t14_min"].to_numpy(dtype=float)
    t14_err_g = np.maximum(df_visits.loc[m_g395, "t14_err_min"].to_numpy(dtype=float), 0.25)
    n_data_joint = len(epochs_arr) + len(rv_t) + int(np.sum(m_g395))  # 178

    model_specs = [
        ("H1_opt_c_9p21d",              "H1_opt: 3D c @ 9.21 d (high-eb)",     10, False),
        ("H1_alt_c_9p21d",              "H1_alt: 3D c @ 9.21 d (low-eb)",      10, False),
        ("H1b_c_9p21d_free3Dnode",      "H1b: 3D c @ 9.21 d (free node)",      12, False),
        ("H5b_c_9p21d_b_circular",      "H5b: 3D c @ 9.21 d (only b circ)",     8, False),
        ("H5c_c_9p21d_c_circular",      "H5c: 3D c @ 9.21 d (only c circ)",     8, False),
        ("H5_c_9p21d_both_circ",        "H5: 3D c @ 9.21 d (both circ)",        6, False),
        ("H2_c_8p997d_fixed",           "H2_fix: 3D c @ 8.997 d (Cloutier+19)", 9, False),
        ("H2_c_8p970_9p025_range",      "H2_rng: 3D c [8.970-9.025 d]",        10, False),
        ("H3_c_8p962d_fixed",           "H3_fix: 3D c @ 8.962 d (Cloutier+17)", 9, False),
        ("H3_c_8p935_8p985_range",      "H3_rng: 3D c [8.935-8.985 d]",        10, False),
        ("H3b_alias_free3Dnode",        "H3b: 3D alias [8.955-9.005] free node",12, False),
        ("H4a_f0p300_inner_12p2d",      "H4a: 3D inner ~12.2 d (f=0.30)",      10, False),
        ("H4b_f0p300_outer_47p0d",      "H4b: 3D outer ~47.0 d (f=0.30)",      10, False),
        ("H4c_broad_24p25d",            "H4c: 3D ~24.25 d (TTV-fit/RV-fail)",  12, False),
        ("H8a_4body_9p21d_plus_4p6d",   "H8a: 4-body (9.21 d c + ~4.6 d d)",   13, True),
        ("H8b_4body_9p21d_plus_14p3d",  "H8b: 4-body (9.21 d c + ~14.3 d d)",  13, True),
    ]

    model_rows = []
    verified_models = {}
    m_2122 = np.isin(epochs_arr, [21.0, 22.0])
    ledger_reconciled_count = 0
    for mkey, slbl, k_dyn, is_4b in model_specs:
        rec = best_by_model[mkey]
        params = rec["params"]
        # Strict 100% ledger-to-JSON reconciliation assertion!
        lid = int(rec["ledger_row_id"])
        lrow = df_ledger.loc[df_ledger["ledger_row_id"] == lid].iloc[0]
        assert str(lrow["model"]) == mkey, f"Ledger model mismatch at row {lid}"
        assert bool(lrow["eval_ok"]), f"Selected ledger row {lid} has eval_ok=False"
        assert abs(float(lrow["P_p"]) - float(params["P_p"])) < 1e-11, f"Ledger P_p mismatch for {mkey}"
        assert abs(float(lrow["bic_free_jit"]) - float(rec["bic_free_jit"])) < 1e-6, f"Ledger BIC mismatch for {mkey}"
        ledger_reconciled_count += 1

        if is_4b:
            ev = evaluate_4body_state(params, epochs_arr, rv_t, rtol=1e-11, atol=1e-13, check_transits=True, method="DOP853")
        else:
            ev = evaluate_3body_state(params, epochs_arr, rv_t, rtol=1e-11, atol=1e-13, check_p_transits=True, method="DOP853")
        assert ev.ok, f"Exact DOP853 verification failed for {mkey}"
        r_j = (t0_arr - ev.t_trans_bjd) * 86400.0 / err_arr
        chi2_j = float(np.sum(r_j ** 2))
        lnl_j = -0.5 * float(np.sum((r_j ** 2) + np.log(2.0 * math.pi * (err_arr ** 2))))
        r_t14 = (t14_obs_g - ev.t14_min[m_g395]) / t14_err_g
        chi2_t14 = float(np.sum(r_t14 ** 2))
        lnl_t14 = -0.5 * float(np.sum((r_t14 ** 2) + np.log(2.0 * math.pi * (t14_err_g ** 2))))
        rv_sc = score_rv_residuals(rv_t, rv_y, rv_e, rv_inst, ev.rv_mod_ms, mode="shared_rot", optimize_jitter=True)
        rv_sep = score_rv_residuals(rv_t, rv_y, rv_e, rv_inst, ev.rv_mod_ms, mode="separate_rot", optimize_jitter=False)
        rv_no = score_rv_residuals(rv_t, rv_y, rv_e, rv_inst, ev.rv_mod_ms, mode="no_rot", optimize_jitter=False)

        k_tot = k_dyn + 6
        lnl_tot_free = lnl_j + lnl_t14 + rv_sc["lnl_rv_free_jit"]
        bic_free = -2.0 * lnl_tot_free + k_tot * math.log(n_data_joint)
        aic_free = -2.0 * lnl_tot_free + 2.0 * k_tot
        row_m = {
            "model": mkey, "short_label": slbl, "ledger_row_id": float(lid),
            "converged_stop": bool(rec.get("converged_stop", False)),
            "k_params_total": k_tot, "P_p_d": float(params["P_p"]), "M_p_me": float(params["M_p_me"]),
            "P_b_osc_d": float(params["P_b"]), "dt0_s": float(params["dt0_s"]),
            "e_b": float(params["e_b"]), "e_p": float(params["e_p"]),
            "tilt_b_deg": float(params["tilt_b_deg"]), "tilt_p_deg": float(params.get("tilt_p_deg", 4.0)),
            "node_p_deg": float(params.get("node_p_deg", 0.0)),
            "P_d_d": float(params.get("P_d", float("nan"))), "M_d_me": float(params.get("M_d_me", float("nan"))),
            "b_b_mean": float(np.mean(ev.b_imp_b[m_g395])),
            "b_b_e21_e22": float(np.mean(ev.b_imp_b[m_2122])),
            "min_b_p": float(ev.min_b_imp_p), "n_front_minima_p": int(ev.n_front_minima_p),
            "non_transiting_p": bool(rec.get("non_transiting_p", False)),
            "t14_min_lo": float(ev.t14_min[m_g395].min()), "t14_min_hi": float(ev.t14_min[m_g395].max()),
            "chi2_jwst": chi2_j, "chi2_rv_fixed": rv_sc["chi2_rv_fixed_jit"],
            "chi2_rv_free": rv_sc["chi2_rv_free_jit"], "chi2_t14": chi2_t14,
            "chi2_rv_sep_rot": rv_sep["chi2_rv_fixed_jit"], "chi2_rv_no_rot": rv_no["chi2_rv_fixed_jit"],
            "jit_harps_opt": rv_sc["jit_harps_opt"], "jit_carm_opt": rv_sc["jit_carm_opt"],
            "lnl_joint_free_jit": lnl_tot_free, "aic_free_jit": aic_free, "bic_free_jit": bic_free,
            "at_bounds": rec.get("at_bounds", "none"),
        }
        model_rows.append(row_m)
        verified_models[mkey] = (row_m, ev)

    # H6: Zero-perturber + excess timing jitter sigma_TTV (exact N=178 likelihood)
    def neg_lnl_ttv_jit(log_sig: np.ndarray) -> float:
        sj = math.exp(float(log_sig[0]))
        sv = np.sqrt(err_arr ** 2 + sj ** 2)
        X = np.column_stack([np.ones(len(epochs_arr)), epochs_arr])
        b = np.linalg.lstsq(X / sv[:, None], y_all / sv, rcond=None)[0]
        r = y_all - X @ b
        return 0.5 * float(np.sum((r / sv) ** 2 + np.log(2.0 * math.pi * sv * sv)))

    res_h6j = minimize(neg_lnl_ttv_jit, x0=np.array([math.log(35.0)]), method="Nelder-Mead", options={"xatol": 1e-5, "fatol": 1e-6})
    sig_ttv_h6 = math.exp(float(res_h6j.x[0]))
    lnl_j_h6 = -float(res_h6j.fun)
    sv_h6 = np.sqrt(err_arr ** 2 + sig_ttv_h6 ** 2)
    X_l6 = np.column_stack([np.ones(len(epochs_arr)), epochs_arr])
    b_l6 = np.linalg.lstsq(X_l6 / sv_h6[:, None], y_all / sv_h6, rcond=None)[0]
    chi2_j_h6_with_jit = float(np.sum(((y_all - X_l6 @ b_l6) / sv_h6) ** 2))

    dt_rv = rv_t - T0_ANCHOR_REF
    ph_b = 2.0 * math.pi * dt_rv / PER_REF
    X_b_rv = np.column_stack([(rv_inst == 0).astype(float), (rv_inst == 1).astype(float), np.cos(ph_b), np.sin(ph_b), np.cos(2.0 * math.pi * dt_rv / P_ROT), np.sin(2.0 * math.pi * dt_rv / P_ROT)])
    def eval_rv_b_only(jh: float, jc: float) -> tuple[float, float]:
        sv = np.sqrt(rv_e ** 2 + np.where(rv_inst == 0, jh, jc) ** 2)
        bb = np.linalg.lstsq(X_b_rv / sv[:, None], rv_y / sv, rcond=None)[0]
        rr = rv_y - X_b_rv @ bb
        return float(np.sum((rr / sv) ** 2)), -0.5 * float(np.sum((rr / sv) ** 2 + np.log(2.0 * math.pi * sv * sv)))
    chi2_rv_h6_fix, _ = eval_rv_b_only(3.0, 3.5)
    res_h6r = minimize(lambda z: -eval_rv_b_only(math.exp(z[0]), math.exp(z[1]))[1], x0=np.array([math.log(3.5), math.log(4.0)]), method="Nelder-Mead")
    jh_h6, jc_h6 = math.exp(float(res_h6r.x[0])), math.exp(float(res_h6r.x[1]))
    chi2_rv_h6_free, lnl_rv_h6_free = eval_rv_b_only(jh_h6, jc_h6)
    t14_mu = float(np.sum(t14_obs_g / (t14_err_g ** 2)) / np.sum(1.0 / (t14_err_g ** 2)))
    chi2_t14_h6 = float(np.sum(((t14_obs_g - t14_mu) / t14_err_g) ** 2))
    lnl_t14_h6 = -0.5 * float(np.sum(((t14_obs_g - t14_mu) / t14_err_g) ** 2 + np.log(2.0 * math.pi * t14_err_g ** 2)))
    k_h6 = 12
    lnl_h6 = lnl_j_h6 + lnl_t14_h6 + lnl_rv_h6_free
    model_rows.append({
        "model": "H6_planet_b_only_timing_jitter", "short_label": "H6: No c + timing jitter", "ledger_row_id": float("nan"),
        "converged_stop": True, "k_params_total": k_h6, "P_p_d": float("nan"), "M_p_me": 0.0,
        "P_b_osc_d": p_lin, "dt0_s": 0.0, "e_b": 0.0, "e_p": 0.0,
        "tilt_b_deg": float("nan"), "tilt_p_deg": float("nan"), "node_p_deg": float("nan"),
        "P_d_d": float("nan"), "M_d_me": float("nan"),
        "b_b_mean": 0.606, "b_b_e21_e22": 0.606, "min_b_p": float("nan"), "n_front_minima_p": 0,
        "non_transiting_p": True, "t14_min_lo": t14_mu, "t14_min_hi": t14_mu,
        "chi2_jwst": chi2_j_h6_with_jit, "chi2_rv_fixed": chi2_rv_h6_fix,
        "chi2_rv_free": chi2_rv_h6_free, "chi2_t14": chi2_t14_h6,
        "chi2_rv_sep_rot": float("nan"), "chi2_rv_no_rot": float("nan"),
        "jit_harps_opt": jh_h6, "jit_carm_opt": jc_h6,
        "lnl_joint_free_jit": lnl_h6, "aic_free_jit": -2.0 * lnl_h6 + 2.0 * k_h6,
        "bic_free_jit": -2.0 * lnl_h6 + k_h6 * math.log(n_data_joint),
        "at_bounds": f"sigma_TTV={sig_ttv_h6:.2f}s",
    })

    df_models = pd.DataFrame(model_rows)
    best_3d_idx = df_models["bic_free_jit"].idxmin()
    best_3d_name = str(df_models.loc[best_3d_idx, "model"])
    best_3d_bic = float(df_models.loc[best_3d_idx, "bic_free_jit"])
    h1_alt_bic = float(df_models.loc[df_models["model"] == "H1_alt_c_9p21d", "bic_free_jit"].iloc[0])
    df_models["delta_bic_vs_best3d"] = df_models["bic_free_jit"] - best_3d_bic
    df_models["delta_bic_vs_h1_alt"] = df_models["bic_free_jit"] - h1_alt_bic
    rv_scan["h1_chi2_rv"] = verified_models[best_3d_name][0]["chi2_rv_fixed"]
    rv_scan["best_3d_model_name"] = best_3d_name

    # Reconcile H7_c_9p21d_plus_HST7 (distinct N=185 dataset) against ledger & exact DOP853!
    h7_rec = best_by_model["H7_c_9p21d_plus_HST7"]
    h7_lid = int(h7_rec["ledger_row_id"])
    h7_lrow = df_ledger.loc[df_ledger["ledger_row_id"] == h7_lid].iloc[0]
    assert str(h7_lrow["model"]) == "H7_c_9p21d_plus_HST7"
    assert abs(float(h7_lrow["P_p"]) - float(h7_rec["params"]["P_p"])) < 1e-11
    ledger_reconciled_count += 1
    ledger_reconciled_all = (ledger_reconciled_count == int(saved_3d["n_families"])) and (int(df_ledger["eval_ok"].sum()) == len(df_ledger))

    # Independent-phase RV+TTV diagnostic controls (Astra §6.6!)
    ctrl_rows = fit_independent_phase_controls(
        epochs_arr, t0_arr, err_arr, t14_obs_g, t14_err_g,
        rv_t, rv_y, rv_e, rv_inst, F_RADICA, freq_res["rival_freq"], p_c_radica=P_C_RADICA,
    )
    df_controls = pd.DataFrame(ctrl_rows)
    df_controls["delta_bic_vs_best3d"] = df_controls["bic_free_jit"] - best_3d_bic
    df_controls["delta_bic_vs_h1_alt"] = df_controls["bic_free_jit"] - h1_alt_bic

    # Separate HST7 tension verification across H5b, H1_opt, H1_alt, H1b, H7
    hst_chi2 = {}
    for mk in ("H5b_c_9p21d_b_circular", "H1_opt_c_9p21d", "H1_alt_c_9p21d", "H1b_c_9p21d_free3Dnode", "H7_c_9p21d_plus_HST7"):
        ev_h = evaluate_3body_state(best_by_model[mk]["params"], hst_ep, np.array([], dtype=float), rtol=1e-11, atol=1e-13, check_p_transits=False)
        hst_chi2[mk] = float(np.sum(((hst_t - ev_h.t_trans_bjd) * 86400.0 / hst_s) ** 2)) if ev_h.ok else float("nan")

    # Independent DOP853 verification of H7 consistent joint N=185 Gaussian objective
    ev_h7_j = evaluate_3body_state(h7_rec["params"], epochs_arr, rv_t, rtol=1e-11, atol=1e-13, check_p_transits=True)
    assert ev_h7_j.ok
    r_h7_j = (t0_arr - ev_h7_j.t_trans_bjd) * 86400.0 / err_arr
    lnl_h7_j = -0.5 * float(np.sum((r_h7_j ** 2) + np.log(2.0 * math.pi * (err_arr ** 2))))
    r_h7_t14 = (t14_obs_g - ev_h7_j.t14_min[m_g395]) / t14_err_g
    lnl_h7_t14 = -0.5 * float(np.sum((r_h7_t14 ** 2) + np.log(2.0 * math.pi * (t14_err_g ** 2))))
    rv_h7 = score_rv_residuals(rv_t, rv_y, rv_e, rv_inst, ev_h7_j.rv_mod_ms, mode="shared_rot", optimize_jitter=True)
    ev_h7_h = evaluate_3body_state(h7_rec["params"], hst_ep, np.array([], dtype=float), rtol=1e-11, atol=1e-13, check_p_transits=False)
    r_h7_h = (hst_t - ev_h7_h.t_trans_bjd) * 86400.0 / hst_s
    lnl_h7_h = -0.5 * float(np.sum((r_h7_h ** 2) + np.log(2.0 * math.pi * (hst_s ** 2))))
    lnl_h7_185 = lnl_h7_j + lnl_h7_t14 + rv_h7["lnl_rv_free_jit"] + lnl_h7_h
    bic_h7_185 = -2.0 * lnl_h7_185 + 16 * math.log(n_data_joint + len(hst_ep))
    h7_n185_summary = {
        "ledger_row_id": h7_lid,
        "dataset_scope": "N = 185 (9 JWST + 164 RV + 5 G395H T14 + 7 HST; NOT directly comparable to N=178 BIC)",
        "k_params_total": 16,
        "chi2_jwst": float(np.sum(r_h7_j ** 2)),
        "chi2_rv_fixed": float(rv_h7["chi2_rv_fixed_jit"]),
        "chi2_rv_free": float(rv_h7["chi2_rv_free_jit"]),
        "chi2_t14": float(np.sum(r_h7_t14 ** 2)),
        "chi2_hst7": float(np.sum(r_h7_h ** 2)),
        "lnl_joint_hst185": float(lnl_h7_185),
        "bic_joint_hst185": float(bic_h7_185),
    }

    # Offline 1,500-orbit stability verification of the N=178 BIC leader (recording actual model, row & span!)
    stab_offline_raw = verify_stability(best_by_model[best_3d_name]["params"], n_b_orbits=1500, rtol=1e-10, atol=1e-12, method="VODE")
    stab_offline_best = {
        "model": best_3d_name,
        "ledger_row_id": int(best_by_model[best_3d_name]["ledger_row_id"]),
        **stab_offline_raw,
        "survived": bool(stab_offline_raw["survived"]),
    }

    print("[5/9] Running simultaneous 4-stream correlated-detector shared-geometry E21/E22 flux fit...", flush=True)
    b_h5b_2122 = float(verified_models["H5b_c_9p21d_b_circular"][0]["b_b_e21_e22"])
    b_h1_opt_2122 = float(verified_models["H1_opt_c_9p21d"][0]["b_b_e21_e22"])
    b_h1_alt_2122 = float(verified_models["H1_alt_c_9p21d"][0]["b_b_e21_e22"])
    b_h1b_2122 = float(verified_models["H1b_c_9p21d_free3Dnode"][0]["b_b_e21_e22"])
    shared_geom = run_shared_geometry_e21_e22_fit(
        (e21_s_pair[0], e21_s_pair[1]), (e22_s_pair[0], e22_s_pair[1]), p_lin,
        lambdas=(0.0, 0.5, 0.9),
        fixed_b_tests=[
            (f"H5b b-circ (b={b_h5b_2122:.4f})", b_h5b_2122),
            (f"H1_opt (b={b_h1_opt_2122:.4f})", b_h1_opt_2122),
            (f"H1_alt (b={b_h1_alt_2122:.4f})", b_h1_alt_2122),
            (f"H1b (b={b_h1b_2122:.4f})", b_h1b_2122),
            ("Adopted phot (b=0.6060)", 0.6060),
            ("Benneke+19 (b=0.6410)", 0.6410),
            ("Retired R2 H1 (b=0.5640)", 0.5640),
        ],
        du1_shifts=(-0.04, +0.04),
    )
    sg_lam05 = [r for r in shared_geom["free_b_by_lambda"] if abs(r["lambda_shared"] - 0.5) < 1e-9][0]

    # Build self-contained E21 -> E22 sensitivity stress list (with short 2-line wrapped labels for Fig 2c!)
    r21 = df_visits[df_visits["ep"] == 21].iloc[0]
    r22 = df_visits[df_visits["ep"] == 22].iloc[0]
    e21_e22_stress = [
        {"label": "Per-detector GP (primary)",      "short_label": "Per-det GP\n(primary)",      "jump_s": float(((r22["t0_bjd"] - r21["t0_bjd"]) - p_lin) * 86400.0), "err_s": float(math.hypot(r21["err_s"], r22["err_s"]))},
        {"label": "Shared-geom 4-stream (lam=0.5)", "short_label": "Shared-geom\n(lam=0.5)",     "jump_s": float(sg_lam05["step_s"]), "err_s": float(sg_lam05["step_err_cov_s"])},
        {"label": "Per-det GP orig 60-s grid",      "short_label": "Per-det GP\n(60s grid)",     "jump_s": e21_22_orig60_broad_s, "err_s": e21_22_orig60_broad_err_s},
        {"label": "Per-det White + paired cyclic",  "short_label": "Per-det White\n+ cyclic",    "jump_s": float(((r22["t0_white_bjd"] - r21["t0_white_bjd"]) - p_lin) * 86400.0), "err_s": float(math.hypot(r21["err_white_cyc_s"], r22["err_white_cyc_s"]))},
        {"label": "Common 2.89-3.06 um (GP)",       "short_label": "2.89-3.06 um\n(GP)",         "jump_s": cw_jump_gp_s, "err_s": cw_jump_gp_err_s},
        {"label": "Common 2.89-3.06 um (cyclic)",   "short_label": "2.89-3.06 um\n(cyclic)",     "jump_s": cw_jump_w_s, "err_s": cw_jump_w_err_s},
    ]

    def e21_e22_white_variant(quad: bool = False, du1: float = 0.0, trim_extra_min: float = 0.0) -> tuple[float, float]:
        t_pair, e_pair = {}, {}
        for ep_k in (21, 22):
            ts_k, es_k = [], []
            for sn in ("NRS1", "NRS2"):
                t, f, nb, _, wf0, _, mode_k, eff_k = stream_cache[(ep_k, sn)]
                m_tr = t >= (t[0] + trim_extra_min / 1440.0)
                u0 = LD_BY_MODE[mode_k]
                wfv = fit_stream_white(t[m_tr], f[m_tr], wf0["t0_bjd"], mode_k, eff_k, n_int_bin=nb[m_tr], quad_baseline=quad, u_override=(max(0.01, u0[0] + du1), u0[1]))
                ts_k.append(wfv["t0_bjd"]); es_k.append(wfv["t0_err_s"])
            iv1, iv2 = 1.0 / (es_k[0] ** 2), 1.0 / (es_k[1] ** 2)
            t_pair[ep_k] = (iv1 * ts_k[0] + iv2 * ts_k[1]) / (iv1 + iv2)
            e_pair[ep_k] = float(df_visits.loc[df_visits["ep"] == ep_k, "err_white_cyc_s"].iloc[0])
        return float(((t_pair[22] - t_pair[21]) - p_lin) * 86400.0), float(math.hypot(e_pair[21], e_pair[22]))

    for lbl, slbl, kw in [
        ("Quadratic baseline (white)", "Quad baseline\n(white)", {"quad": True}),
        ("Limb darkening u1 + 0.08",   "LD u1 + 0.08\n(white)",  {"du1": +0.08}),
        ("Limb darkening u1 - 0.08",   "LD u1 - 0.08\n(white)",  {"du1": -0.08}),
        ("30-min initial trim (white)","30-min trim\n(white)",   {"trim_extra_min": 18.0}),
    ]:
        js, es = e21_e22_white_variant(**kw)
        e21_e22_stress.append({"label": lbl, "short_label": slbl, "jump_s": js, "err_s": es})

    e21_e22_lcs["t_lin_21"] = t0_lin + 21.0 * p_lin
    e21_e22_lcs["t_lin_22"] = t0_lin + 22.0 * p_lin
    e21_e22_lcs["cw_jump_gp_s"] = cw_jump_gp_s
    e21_e22_lcs["cw_jump_gp_err_s"] = cw_jump_gp_err_s
    e21_e22_lcs["shared_geom_lam05_step_s"] = float(sg_lam05["step_s"])
    e21_e22_lcs["shared_geom_lam05_err_s"] = float(sg_lam05["step_err_cov_s"])

    print("[6/9] Computing conditional 3x3 (E44,E48,E55) 2027-2028 forecasts (720 draws + H5b + corrected H6)...", flush=True)
    ep_grid = np.arange(0, 34, dtype=float)
    ev_h1_grid = evaluate_3body_state(best_by_model[best_3d_name]["params"], epochs_arr, np.array([], dtype=float), future_epochs=ep_grid, rtol=1e-11, atol=1e-13, check_p_transits=False)
    h1_grid_oc = (ev_h1_grid.t_trans_future_bjd - (t0_lin + ep_grid * p_lin)) * 1440.0
    # 90% multi-mode band over 120 evenly thinned draws (40 per mode across H1_opt, H1_alt, H1b)
    env_rows = []
    for mn in ("H1_opt_c_9p21d", "H1_alt_c_9p21d", "H1b_c_9p21d_free3Dnode"):
        sub_m = df_mcmc[df_mcmc["mode"] == mn]
        idxs = np.linspace(0, len(sub_m) - 1, min(len(sub_m), 40), dtype=int)
        for ii in idxs:
            rw = sub_m.iloc[int(ii)]
            pp = {k: float(rw[k]) for k in ("P_p", "M_p_me", "P_b", "dt0_s", "e_b", "w_b", "e_p", "w_p", "M_p", "tilt_b_deg", "tilt_p_deg", "node_p_deg")}
            ev_e = evaluate_3body_state(pp, ep_grid, np.array([], dtype=float), rtol=1e-10, atol=1e-12, check_p_transits=False, method="VODE")
            if ev_e.ok:
                env_rows.append((ev_e.t_trans_bjd - (t0_lin + ep_grid * p_lin)) * 1440.0)
    env_arr = np.vstack(env_rows)
    h1_q05_min = np.percentile(env_arr, 5, axis=0)
    h1_q95_min = np.percentile(env_arr, 95, axis=0)

    sg_h5b_row_pre = [r for r in shared_geom["fixed_b_at_lambda_0p5"] if "H5b" in r["label"]][0]
    df_pred, scoring_protocol, derived_time_diag = build_frozen_2027_2028_forecasts(
        df_mcmc, saved_3d, freq_res, rv_t, df_hz_fut,
        h6_sigma_ttv_s=sig_ttv_h6,
        h5b_flux_dchi2=float(sg_h5b_row_pre["delta_chi2_vs_free_b"]),
    )

    # Independent design-matrix assertion for H6 fitted-jitter (E44, E48, E55) means & 3x3 covariance (tightened 1e-11 s^2 guard!)
    X_chk = np.column_stack([np.ones(len(epochs_arr)), epochs_arr])
    V_inv_chk = np.diag(1.0 / (err_arr ** 2 + sig_ttv_h6 ** 2))
    B_chk = np.linalg.inv(X_chk.T @ V_inv_chk @ X_chk)
    beta_chk = B_chk @ (X_chk.T @ (V_inv_chk @ y_all))
    e_chk3 = np.array([44.0, 48.0, 55.0])
    X_star_chk = np.column_stack([np.ones(3), e_chk3])
    mu_h6_chk = T0_REF + e_chk3 * PER_REF + (X_star_chk @ beta_chk) / 86400.0
    C_h6_chk = X_star_chk @ B_chk @ X_star_chk.T + (sig_ttv_h6 ** 2) * np.eye(3)

    h6_proto = scoring_protocol["bivariate_E44_E48_comparators"]["Timing_Jitter_Null_H6"]
    h6_max_mean_err_d = float(np.max(np.abs(np.array(h6_proto["mu_E44_E48_E55_bjd_tdb"]) - mu_h6_chk)))
    h6_max_cov_err_s2 = float(np.max(np.abs(np.array(h6_proto["cov_3x3_E44_E48_E55_s2"]) - C_h6_chk)))
    H6_COV_TOL_S2 = 1e-11
    assert h6_max_mean_err_d < 1e-12, f"H6 mean design-matrix assertion failed: {h6_max_mean_err_d}"
    assert h6_max_cov_err_s2 < H6_COV_TOL_S2, f"H6 covariance design-matrix assertion failed: {h6_max_cov_err_s2}"

    # Scale-aware 3x3 & 2x2 covariance verification (Astra R4 §6.4 & §11.1!):
    #   - Linear_ephemeris 3x3 is exact mathematical rank-2 PSD (null vector n = (7, -11, 4), X^T n = 0, C n = 0).
    #   - All OTHER 13/14 3x3 matrices (10/11 comparators + 3/3 mixture components) are strictly PD (eigmin > tol).
    #   - All 42/42 pairwise 2x2 matrices ((44,48), (44,55), (48,55) x 14 entries) match parent submatrices & are strictly PD.
    #   - All 14/14 total observed 3x3 covariances S = C_sym + diag(8^2, 10^2, 10^2) are strictly PD.
    n_null = np.array([7.0, -11.0, 4.0], dtype=float)
    assert float(np.linalg.norm(X_star_chk.T @ n_null)) == 0.0
    entries_14 = [(k, v) for k, v in scoring_protocol["bivariate_E44_E48_comparators"].items()] + [
        (f"component:{c['mode']}", c)
        for c in scoring_protocol["bivariate_E44_E48_comparators"]["H1_multimode_3D_mixture"]["mixture_components"]
    ]
    assert len(entries_14) == 14
    linear_rank2_psd_ok = False
    linear_null_res_s2 = float("nan")
    full_rank_3x3_pd_count = 0
    pairwise_2x2_pd_count = 0
    total_obs_3x3_pd_count = 0
    min_pair_2x2_eig_s2 = 1e18
    sig_obs_3 = np.diag([8.0 ** 2, 10.0 ** 2, 10.0 ** 2])

    for ename, ed in entries_14:
        C_raw = np.array(ed["cov_3x3_E44_E48_E55_s2"], dtype=float)
        assert C_raw.shape == (3, 3) and np.all(np.isfinite(C_raw)), f"Invalid 3x3 matrix for {ename}"
        assert float(np.max(np.abs(C_raw - C_raw.T))) <= 1e-12, f"Asymmetric 3x3 matrix for {ename}"
        C_sym = 0.5 * (C_raw + C_raw.T)
        tol_3 = float(3.0 * np.finfo(float).eps * np.linalg.norm(C_sym, 2))
        eigs_3 = np.linalg.eigvalsh(C_sym)
        if ename == "Linear_ephemeris":
            rk = int(np.linalg.matrix_rank(C_sym, tol=tol_3))
            n_res = float(np.linalg.norm(C_sym @ n_null))
            linear_null_res_s2 = n_res
            assert rk == 2, f"Expected Linear_ephemeris rank 2, got {rk}"
            assert float(eigs_3[0]) >= -tol_3, f"Linear_ephemeris not PSD: {eigs_3}"
            assert n_res <= tol_3 * float(np.linalg.norm(n_null)), f"Linear null residual too large: {n_res}"
            linear_rank2_psd_ok = True
        else:
            assert float(eigs_3[0]) > tol_3, f"Expected full-rank PD 3x3 for {ename}, got {eigs_3} (tol={tol_3})"
            full_rank_3x3_pd_count += 1

        # Verify total observed 3x3 covariance S = C_sym + diag(8^2, 10^2, 10^2) is strictly PD for ALL 14 entries
        S_obs3 = C_sym + sig_obs_3
        tol_s3 = float(3.0 * np.finfo(float).eps * np.linalg.norm(S_obs3, 2))
        assert float(np.linalg.eigvalsh(S_obs3)[0]) > tol_s3, f"Non-PD total observed 3x3 for {ename}"
        total_obs_3x3_pd_count += 1

        # Verify ALL 3 pairwise 2x2 matrices match parent submatrix & are strictly PD!
        pair_checks = [
            ([0, 1], ed["cov_s2_C11_C12_C22"]),
            ([0, 2], ed["backup_pair_E44_E55"]["cov_s2_C11_C12_C22"]),
            ([1, 2], ed["backup_pair_E48_E55"]["cov_s2_C11_C12_C22"]),
        ]
        for idx_p, stored_tri in pair_checks:
            C2_sub = C_sym[np.ix_(idx_p, idx_p)]
            C2_sto = np.array([[stored_tri[0], stored_tri[1]], [stored_tri[1], stored_tri[2]]], dtype=float)
            assert float(np.max(np.abs(C2_sub - C2_sto))) <= 1e-12, f"Pair submatrix mismatch for {ename} {idx_p}"
            tol_2 = float(3.0 * np.finfo(float).eps * np.linalg.norm(C2_sub, 2))
            ev_2 = float(np.linalg.eigvalsh(C2_sub)[0])
            assert ev_2 > tol_2, f"Non-PD 2x2 pair {idx_p} for {ename}: {ev_2}"
            min_pair_2x2_eig_s2 = min(min_pair_2x2_eig_s2, ev_2)
            pairwise_2x2_pd_count += 1

    # Exercise exact joint, marginal, mixture & survivor rules across all 3 pairs at sigma_cal=0 s and 5 s!
    scoring_unit_tests = run_protocol_scoring_unit_tests(scoring_protocol)

    print("[7/9] Running 4-population restricted synthetic fixed-Radica blind gate (TTV winner, GP null, Drift, Spots)...", flush=True)
    ev_h1_obs = verified_models[best_3d_name][1]
    ttv_h1_obs_s = (ev_h1_obs.t_trans_bjd - (t0_lin + epochs_arr * p_lin)) * 86400.0
    ttv_pop_key = "TTV_3D_H5b_bestBIC" if "H5b" in best_3d_name else f"TTV_3D_{best_3d_name}"
    inj_res = run_matched_rule_injections(
        visit_templates, ttv_h1_obs_s, F_RADICA,
        ttv_pop_key=ttv_pop_key, ttv_model_name=best_3d_name, n_trials=24, seed=202612,
    )

    print("[8/9] Running single-visit GP-covariance residual dip scan & empirical completeness (B.E2.[NULL])...", flush=True)
    df_dip_scan, df_dip_comp, dip_summary = single_visit_dip_scan_and_completeness(streams_for_dips, seed=81530, n_tracks=120)

    # Save all CSV & JSON outputs
    df_visits.to_csv(OUT_DIR / "jwst_9visits_master.csv", index=False)
    df_diag.to_csv(OUT_DIR / "jwst_optimizer_diagnostics.csv", index=False)
    df_4band.to_csv(OUT_DIR / "jwst_4band_7visits_colors.csv", index=False)
    df_cw.to_csv(OUT_DIR / "jwst_common_wavelength_2p89_3p06.csv", index=False)
    df_half.to_csv(OUT_DIR / "jwst_half_transit_measured.csv", index=False)
    df_models.to_csv(OUT_DIR / "nbody3d_model_comparison.csv", index=False)
    df_controls.to_csv(OUT_DIR / "nbody3d_independent_phase_controls.csv", index=False)
    df_pred.to_csv(OUT_DIR / "predictions_2027_2028_frozen.csv", index=False)
    df_dip_scan.to_csv(OUT_DIR / "jwst_exomoon_dip_scan.csv", index=False)
    df_dip_comp.to_csv(OUT_DIR / "jwst_exomoon_empirical_completeness.csv", index=False)
    (OUT_DIR / "prospective_scoring_protocol.json").write_text(
        json.dumps(sanitize_json(scoring_protocol), indent=2, allow_nan=False), encoding="utf-8"
    )
    (OUT_DIR / "shared_geometry_e21_e22.json").write_text(
        json.dumps(sanitize_json(shared_geom), indent=2, allow_nan=False), encoding="utf-8"
    )

    # Dynamic Wu+2026 & Zenodo 24445815 quadrature ratios!
    r15_v = df_visits[df_visits["ep"] == 15].iloc[0]
    wu15_row = df_cmp[(df_cmp["ep_jwst"] == 15) & (df_cmp["study"] == "Wu+2026_ExoEchoIII_v0.1")].iloc[0]
    wu15_err_s = float(wu15_row["err_min"]) * 60.0
    e15_diff_wu_s = float((r15_v["t0_bjd"] - wu15_row["t0_bjd"]) * 86400.0)
    e15_quad_sig = abs(e15_diff_wu_s) / math.hypot(float(r15_v["err_s"]), wu15_err_s)

    r26_v = df_visits[df_visits["ep"] == 26].iloc[0]
    zen26_row = df_cmp[(df_cmp["ep_jwst"] == 26) & (df_cmp["study"] == "ExoSpectra_v2.0_Zenodo24445815")].iloc[0]
    zen26_err_s = float(zen26_row["err_min"]) * 60.0
    e26_diff_zen_s = float((r26_v["t0_bjd"] - zen26_row["t0_bjd"]) * 86400.0)
    e26_quad_sig = abs(e26_diff_zen_s) / math.hypot(float(r26_v["err_s"]), zen26_err_s)

    gate_v0_chk = json.loads((DATA_DIR / "gate_v0_live_receipt.json").read_text(encoding="utf-8"))
    sg_h5b_row = [r for r in shared_geom["fixed_b_at_lambda_0p5"] if "H5b" in r["label"]][0]
    sg_opt_row = [r for r in shared_geom["fixed_b_at_lambda_0p5"] if "H1_opt" in r["label"]][0]
    sg_alt_row = [r for r in shared_geom["fixed_b_at_lambda_0p5"] if "H1_alt" in r["label"]][0]

    # Comprehensive ledger winner-selection & row-91 check (tightening Box 10!)
    row91_df = df_ledger.loc[df_ledger["ledger_row_id"] == 91]
    row91_rec = row91_df.iloc[0]
    row91_summary = {
        "ledger_row_id": 91,
        "model": str(row91_rec["model"]),
        "eval_ok": bool(row91_rec["eval_ok"]),
        "stop_reason": str(row91_rec["stop_reason"]),
        "nfev_stage": int(row91_rec["nfev_stage"]),
        "bic_free_jit": float(row91_rec["bic_free_jit"]),
    }
    non_hst_led = df_ledger[df_ledger["model"] != "H7_c_9p21d_plus_HST7"]
    min_led_row_id = int(non_hst_led.loc[non_hst_led["bic_free_jit"].idxmin(), "ledger_row_id"])
    h7_led_rows = df_ledger[df_ledger["model"] == "H7_c_9p21d_plus_HST7"]
    min_h7_led_row_id = int(h7_led_rows.loc[h7_led_rows["bic_joint_hst185"].idxmin(), "ledger_row_id"])
    full_winner_match = (
        ledger_reconciled_all
        and len(df_ledger) == 142
        and bool(row91_rec["eval_ok"])
        and min_led_row_id == int(best_by_model[best_3d_name]["ledger_row_id"])
        and min_h7_led_row_id == h7_lid
        and abs(float(h7_lrow["bic_joint_hst185"]) - float(bic_h7_185)) < 1e-4
    )

    # Expected stability key set & exact spans (tightening Box 12!)
    expected_stab_spans = {
        "H5b_5000_DOP853": (5000, "DOP853"),
        "H5b_10000_VODE": (10000, "VODE"),
        "H1_alt_5000_DOP853": (5000, "DOP853"),
        "H1_alt_10000_VODE": (10000, "VODE"),
        "H1_opt_5000_DOP853": (5000, "DOP853"),
        "H1_opt_10000_VODE": (10000, "VODE"),
        "H1b_10000_VODE": (10000, "VODE"),
    }
    stab_all_ok = (
        set(saved_3d["stability_results"].keys()) == set(expected_stab_spans.keys())
        and all(
            bool(saved_3d["stability_results"][k]["survived"])
            and int(saved_3d["stability_results"][k]["n_b_orbits"]) == exp_n
            and str(saved_3d["stability_results"][k]["method"]) == exp_m
            for k, (exp_n, exp_m) in expected_stab_spans.items()
        )
        and bool(stab_offline_best["survived"])
        and int(stab_offline_best["n_b_orbits"]) == 1500
        and str(stab_offline_best["model"]) == best_3d_name
    )

    dual_rec = df_rec[df_rec["mode"].isin(["G395H", "G235H"])]
    hst_ext_map = {
        "H5b": float(hst_chi2["H5b_c_9p21d_b_circular"]),
        "H1_alt": float(hst_chi2["H1_alt_c_9p21d"]),
        "H1_opt": float(hst_chi2["H1_opt_c_9p21d"]),
        "H1b": float(hst_chi2["H1b_c_9p21d_free3Dnode"]),
    }
    hst_min_model, hst_min_val = min(hst_ext_map.items(), key=lambda kv: kv[1])
    hst_max_model, hst_max_val = max(hst_ext_map.items(), key=lambda kv: kv[1])

    target_identifiers = {
        "planet_name": "K2-18 b",
        "host_name": "K2-18",
        "epic_id": "201912552",
        "tic_id": "388804061",
        "gaia_dr3_id": "3910747531814692736",
        "ra_deg": 172.560141,
        "dec_deg": 7.5878315,
    }
    hex64_re = re.compile(r"^[0-9a-fA-F]{64}$")
    x1d_hex_ok = all(bool(hex64_re.match(str(h))) for h in df_rec["x1d_sha256"])
    whtlt_hex_ok = all(bool(hex64_re.match(str(h))) for h in df_rec["whtlt_sha256"])

    tdb_arr = pd.to_numeric(df_rec["delta_tdb_minus_mjd_sec"], errors="coerce")
    n1_ms_arr = pd.to_numeric(df_rec["max_abs_x1d_minus_whtlt_n1_ms"], errors="coerce")
    n2_ms_arr = pd.to_numeric(dual_rec["max_abs_x1d_minus_whtlt_n2_ms"], errors="coerce")
    clocks_all_ok = (
        len(df_rec) == 9
        and len(dual_rec) == 7
        and bool(tdb_arr.notna().all() and np.all(np.isfinite(tdb_arr.to_numpy(dtype=float))))
        and bool(n1_ms_arr.notna().all() and np.all(np.isfinite(n1_ms_arr.to_numpy(dtype=float))) and np.all(n1_ms_arr.to_numpy(dtype=float) == 0.0))
        and bool(n2_ms_arr.notna().all() and np.all(np.isfinite(n2_ms_arr.to_numpy(dtype=float))) and np.all(n2_ms_arr.to_numpy(dtype=float) == 0.0))
    )

    rho_lo_streams = [
        f"E{int(r.ep)} {r.stream} ({r.stream_group})"
        for r in df_diag[df_diag["gp_rho_at_lower_bound"] == True].itertuples()
    ]

    expected_ctrl_ids = [
        "C1_fixed_9p2072_RV_plus_timing_jitter",
        "C2_fixed_9p2072_RV_plus_Radica_indep_phase",
        "C3_fixed_9p2072_RV_plus_rival_indep_phase",
        "C4_fit_one_Pc_indep_phase",
        "C5_fit_Pc_and_f_indep",
    ]
    ctrl_bic_arr = df_controls["bic_free_jit"].to_numpy(dtype=float)
    ctrl_d_best_err = np.abs((ctrl_bic_arr - best_3d_bic) - df_controls["delta_bic_vs_best3d"].to_numpy(dtype=float))
    ctrl_d_alt_err = np.abs((ctrl_bic_arr - h1_alt_bic) - df_controls["delta_bic_vs_h1_alt"].to_numpy(dtype=float))
    controls_max_recomputed_dbic_err = float(max(np.max(ctrl_d_best_err), np.max(ctrl_d_alt_err))) if len(df_controls) else float("nan")

    # Tightened, traceable 15-box internal predicates (every predicate matches its prose scope; Box 16 EXTERNAL!)
    self_audit_checks = {
        "box01_target_and_receipts": bool(
            target_identifiers["planet_name"] == "K2-18 b"
            and target_identifiers["host_name"] == "K2-18"
            and target_identifiers["epic_id"] == "201912552"
            and target_identifiers["tic_id"] == "388804061"
            and target_identifiers["gaia_dr3_id"] == "3910747531814692736"
            and len(df_rec) == 9
            and len(df_visits) == 9
            and sorted(int(e) for e in df_rec["ep"]) == [0, 4, 11, 14, 15, 21, 22, 26, 32]
            and sorted(int(e) for e in df_visits["ep"]) == [0, 4, 11, 14, 15, 21, 22, 26, 32]
            and x1d_hex_ok
            and whtlt_hex_ok
        ),
        "box02_gate_v0_archived_receipt_clean": bool(
            gate_v0_chk["checks"]["zenodo_24445815_exospectra_v2"].get("http_status") == 200
            and gate_v0_chk["checks"]["zenodo_search_jw02372_o006"].get("http_status") == 200
            and gate_v0_chk["checks"]["zenodo_search_jw02372_o006"].get("total_hits", -1) == 0
            and gate_v0_chk["checks"]["zenodo_search_jw02372_dash_o006"].get("http_status") == 200
            and gate_v0_chk["checks"]["zenodo_search_jw02372_dash_o006"].get("total_hits", -1) == 0
            and gate_v0_chk["checks"]["zenodo_search_jw02372006001"].get("http_status") == 200
            and gate_v0_chk["checks"]["zenodo_search_jw02372006001"].get("total_hits", -1) == 0
            and gate_v0_chk["checks"]["arxiv_k218_ttv_search"].get("http_status") == 200
            and gate_v0_chk["checks"]["wu2026_exoecho3_github_time_csv"].get("http_status") == 200
            and gate_v0_chk["checks"]["local_skydex_fts5"].get("status") == "OK"
            and gate_v0_chk["checks"]["github_skydex_upstream"].get("http_status") == 200
            and gate_v0_chk["checks"]["github_skydex_upstream"].get("open_prs_http_status") == 200
            and len(gate_v0_chk["checks"]["github_skydex_upstream"].get("k218_pr_matches", ["x"])) == 0
        ),
        "box03_per_detector_clocks": bool(clocks_all_ok),
        "box04_gp_convergence_23of23": bool(
            len(df_diag) == 23
            and int(df_diag["gp_success"].sum()) == 23
            and int((df_diag["gp_status"] == 0).sum()) == 23
            and rho_lo_streams == ["E26 NRS1 (primary)"]
        ),
        "box05_shared_geometry_e21_e22": bool(
            sg_lam05["step_s"] > 100.0
            and sg_lam05["step_err_cov_s"] > 0.0
            and sg_h5b_row["delta_chi2_vs_free_b"] > 50.0
            and sg_opt_row["delta_chi2_vs_free_b"] < 10.0
            and sg_alt_row["delta_chi2_vs_free_b"] < 10.0
        ),
        "box06_single_grating_and_common_wl": bool(
            int(np.sum(m_g395)) == 5
            and chi2_g395 > 100.0
            and len(df_cw) == 7
            and len(cw_orig60_ep) == 7
            and chi2_cw7 > 100.0
            and chi2_cw7_orig60 > 100.0
            and abs(chi2_cw7_orig60 - chi2_cw7) > 1.0
        ),
        "box07_color_and_half_transit": bool(
            band_summary["dof"] == 21
            and band_summary["p_21dof"] > 0.05
            and t14_summary["ing_egr_r"] > 0.95
            and math.isfinite(t14_summary["ing_egr_r_loo_min"])
        ),
        "box08_local_vs_blind_search_far": bool(
            freq_res["r2_fixed_exact"] > 0.90
            and freq_res["perm_exact_total"] == 362880
            and freq_res["perm_exact_p"] < 0.005
            and all(
                k in freq_res["far_freq_search"]
                and int(freq_res["far_freq_search"][k].get("n_draws", 0)) == 10000
                and math.isfinite(freq_res["far_freq_search"][k]["far"])
                for k in ("prop_gauss", "equal_jitter", "perm_resid")
            )
        ),
        "box09_conditional_train_only_holdout": bool(
            int(np.sum(epochs_arr <= 22)) == 7
            and holdout_res["fixed_radica"]["lnl_pred"] > holdout_res["linear"]["lnl_pred"]
            and holdout_res["fixed_radica"]["lnl_pred"] > holdout_res["rival_train_only"]["lnl_pred"]
            and (0.25 <= float(holdout_res["rival_train_only"]["freq_used"]) <= 0.35)
        ),
        "box10_ledger_reconciliation_100pct": bool(full_winner_match),
        "box11_independent_phase_controls_honest": bool(
            len(df_controls) == 5
            and list(df_controls["control_id"].astype(str)) == expected_ctrl_ids
            and len(set(df_controls["control_id"].astype(str))) == 5
            and list(df_controls["k_params_total"].astype(int)) == [14, 15, 15, 16, 17]
            and np.all(np.isfinite(df_controls["delta_bic_vs_best3d"].to_numpy(dtype=float)))
            and np.all(np.isfinite(df_controls["delta_bic_vs_h1_alt"].to_numpy(dtype=float)))
            and math.isfinite(controls_max_recomputed_dbic_err)
            and controls_max_recomputed_dbic_err < 1e-6
        ),
        "box12_long_term_stability": bool(stab_all_ok),
        "box13_hst7_tension_and_h7_n185": bool(
            all(math.isfinite(v) and v > 100.0 for v in hst_ext_map.values())
            and math.isfinite(bic_h7_185)
            and len(df_hst7) == 7
        ),
        "box14_h6_design_matrix_and_3x3_protocol": bool(
            h6_max_mean_err_d < 1e-12
            and h6_max_cov_err_s2 < H6_COV_TOL_S2
            and linear_rank2_psd_ok
            and full_rank_3x3_pd_count == 13
            and pairwise_2x2_pd_count == 42
            and total_obs_3x3_pd_count == 14
            and len(scoring_protocol["bivariate_E44_E48_comparators"]) == 11
            and bool(scoring_unit_tests["all_scores_finite"])
            and bool(scoring_unit_tests["marginal_diagonal_matches_joint_diag"])
        ),
        "box15_dip_null_and_synthetic_gate": bool(
            dip_summary["max_residual_snr_observed"] < 5.0
            and dip_summary["covariance_floors_disclosed"]["max_residual_snr_without_300s_floor"] < 5.0
            and inj_res["populations"][ttv_pop_key]["passed"] == inj_res["populations"][ttv_pop_key]["n_trials"]
            and inj_res["populations"]["GP_NULL"]["passed"] == 0
            and inj_res["populations"]["DRIFT_RAMP"]["passed"] == 0
            and inj_res["populations"]["SPOT_REALISTIC"]["passed"] == 0
        ),
        "box16_dual_cold_replay_external_harness": "EXTERNAL_HARNESS",
    }

    master_json = {
        "bundle_version": "p2_bundle_v6",
        "target_identifiers": target_identifiers,
        "claims_graded_separately": {
            "claim_1_jwst_9visit_timing_variability": "A . E2 . [PHYS]",
            "claim_2a_3d_9p21d_dynamical_existence": "A . E2 . [PHYS]",
            "claim_2b_causal_attribution_and_2027_test": "S . E1 . [PHYS]",
            "claim_3_single_visit_residual_dip_nondetection": "B . E2 . [NULL]",
            "universal_circular_b_rejection_claim": "WITHDRAWN_REVERSED_BY_ROW91_H5B",
            "stacked_0p33_re_exomoon_bound": "WITHDRAWN",
            "80_planet_null_census": "REMOVED_OUT_OF_SCOPE",
        },
        "adopted_fixed_stellar_and_planet_params": {
            "M_star_msun": 0.495,
            "R_star_rsun": 0.4445,
            "R_star_pub_err_rsun": 0.0148,
            "M_b_me": 8.63,
            "rp_rs_fixed_dyn": 0.0540,
            "fixed_orbit_rstar_1sig_sensitivity_note": (
                "Holding the dynamical trajectory and Rp/R* fixed, varying R* across Benneke+2019's +/-0.0148 R_sun "
                "full span shifts H1_alt across b = 0.5772-0.6170 (full span 0.040) and mean G395H T14 = 151.95-167.62 min "
                "(full span 15.67 min), and shifts H5b across b = 0.6470-0.6916 (full span 0.045) and T14 = 150.85-168.67 min "
                "(full span 17.82 min); this fixed-trajectory check is distinct from propagating a joint stellar posterior."
            ),
        },
        "timing_summary": {
            "n_gp_streams_total": int(len(df_diag)),
            "n_gp_streams_converged": int(df_diag["gp_success"].sum()),
            "gp_rho_lower_bound_streams": rho_lo_streams,
            "p_linear_d": freq_res["p_lin_d"],
            "p_linear_err_d": freq_res["p_lin_err_d"],
            "t0_linear_bjd": freq_res["t0_lin_bjd"],
            "chi2_linear_9visits_gp": freq_res["chi2_lin"],
            "dof_linear": freq_res["dof_lin"],
            "min_loo_chi2_red": min_loo_chi2_red,
            "chi2_linear_white_cyclic": freq_white["chi2_lin"],
            "chi2_g395h_only_5visits": chi2_g395,
            "chi2_4mode_separate_intercepts": chi2_4mode,
            "chi2_drop_E0_E4_E11": chi2_drop0411,
            "chi2_external_7published_fixed_E4": chi2_ext7,
            "hu2025_c3_to_b2_s": hu_step_s,
            "hu2025_c3_to_b2_err_s": hu_step_err_s,
            "cw_rebinned_e21_to_e22_gp_s": cw_jump_gp_s,
            "cw_rebinned_e21_to_e22_gp_err_s": cw_jump_gp_err_s,
            "chi2_common_wl_7visits_rebinned": chi2_cw7,
            "chi2_common_wl_7visits_orig60": chi2_cw7_orig60,
            "floor_for_p005_s": freq_res["floor_for_p005_s"],
            "e21_to_e22_orig60s_broad_s": e21_22_orig60_broad_s,
            "e21_to_e22_orig60s_broad_err_s": e21_22_orig60_broad_err_s,
            "e21_to_e22_orig60s_cw_s": e21_22_orig60_cw_s,
            "e21_to_e22_orig60s_cw_err_s": e21_22_orig60_cw_err_s,
            "e21_to_e22_stress": e21_e22_stress,
            "activity_mask_shifts_s": activity_mask_shifts,
            "wu2026_e15_err_s": wu15_err_s,
            "e15_ours_minus_wu2026_s": e15_diff_wu_s,
            "e15_ours_minus_wu2026_quad_sigma": e15_quad_sig,
            "e26_ours_minus_zenodo24445815_s": e26_diff_zen_s,
            "e26_ours_minus_zenodo24445815_quad_sigma": e26_quad_sig,
        },
        "shared_geometry_e21_e22": shared_geom,
        "frequency_and_holdout": {
            "freq_radica_exact": F_RADICA,
            "chi2_fixed_radica_gp": freq_res["chi2_fixed"],
            "r2_fixed_radica_exact": freq_res["r2_fixed_exact"],
            "amp_fixed_radica_s": freq_res["amp_fixed_s"],
            "dbic_fixed_vs_linear": freq_res["dbic_fixed_vs_lin"],
            "p_nested_f_fixed": freq_res["p_nested_f_fixed"],
            "perm_9fact_hits": freq_res["perm_exact_hits"],
            "perm_9fact_total": freq_res["perm_exact_total"],
            "perm_exact_p": freq_res["perm_exact_p"],
            "best_grid_freq": freq_res["best_freq"],
            "best_grid_chi2": freq_res["best_chi2"],
            "best_grid_r2": freq_res["best_r2"],
            "rival_grid_freq": freq_res["rival_freq"],
            "rival_grid_chi2": freq_res["rival_chi2"],
            "frequency_search_far_10k": freq_res["far_freq_search"],
            "retrospective_holdout_E26_E32": holdout_res,
            "holdout_scope_qualification": (
                "Leakage-free verification applies strictly to conditional empirical frequency selection "
                "within the retrospectively motivated [0.25, 0.35] cyc/orb window; full 3D N-body family "
                "selection was not re-run on training epochs E0..E22 alone."
            ),
        },
        "color_and_morphology": {
            "four_band_7visits": band_summary,
            "half_transit_and_t14": t14_summary,
        },
        "rv_periodogram": {k: v for k, v in rv_scan.items() if k not in ("p_grid", "dchi2_grid")},
        "dynamical_3d_joint": {
            "best_3d_model_name": best_3d_name,
            "best_3d_bic": best_3d_bic,
            "best_shape_compatible_eccentric_model": "H1_alt_c_9p21d",
            "best_shape_compatible_eccentric_bic": h1_alt_bic,
            "h5b_opposing_flux_shape_delta_chi2": float(sg_h5b_row["delta_chi2_vs_free_b"]),
            "n_ledger_rows": int(len(df_ledger)),
            "n_ledger_rows_eval_ok": int(df_ledger["eval_ok"].sum()),
            "n_families": int(saved_3d["n_families"]),
            "ledger_reconciliation_100pct": bool(full_winner_match),
            "row91_recovered_summary": row91_summary,
            "model_comparison": df_models.to_dict(orient="records"),
            "independent_phase_controls": df_controls.to_dict(orient="records"),
            "controls_max_recomputed_dbic_err": controls_max_recomputed_dbic_err,
            "mcmc_target_conditioning": saved_3d.get("mcmc_target_conditioning", ""),
            "ess_estimator": saved_3d.get("ess_estimator", "Vehtari+2021 / ArviZ Geyer IMS"),
            "mcmc_modes": saved_3d["mcmc_modes"],
            "n_mcmc_samples_total": int(len(df_mcmc)),
            "mcmc_acceptance_rates": saved_3d["mcmc_acceptance_rates"],
            "mcmc_rank_split_rhat_ess": saved_3d["mcmc_rank_split_rhat_ess"],
            "derived_forecast_time_rhat_ess": derived_time_diag,
            "stability_offline_1500orb_best_3d": stab_offline_best,
            "stability_results": {k: {**v, "survived": bool(v["survived"])} for k, v in saved_3d["stability_results"].items()},
        },
        "prospective_verification_assertions": {
            "protocol_version": scoring_protocol["protocol_version"],
            "n_comparators_3x3": int(len(scoring_protocol["bivariate_E44_E48_comparators"])),
            "linear_3x3_rank_2_psd_verified": bool(linear_rank2_psd_ok),
            "linear_3x3_null_vec_residual_s2": float(linear_null_res_s2),
            "full_rank_3x3_pd_count": int(full_rank_3x3_pd_count),
            "full_rank_3x3_expected": 13,
            "pairwise_2x2_pd_count": int(pairwise_2x2_pd_count),
            "pairwise_2x2_expected": 42,
            "min_pair_2x2_eigval_s2": float(min_pair_2x2_eig_s2),
            "total_observed_3x3_pd_count": int(total_obs_3x3_pd_count),
            "total_observed_3x3_expected": 14,
            "h6_cov_tolerance_s2": H6_COV_TOL_S2,
            "h6_independent_design_matrix_max_mean_err_d": h6_max_mean_err_d,
            "h6_independent_design_matrix_max_cov_err_s2": h6_max_cov_err_s2,
            "scoring_unit_tests": scoring_unit_tests,
        },
        "hst_7visit_separate_check": {
            "n_hst_unambiguous": int(len(df_hst7)),
            "row5_omitted_reason": "Tsiaras+2019 Supp Table 3 row 5 repeats HJD_UTC in BJD_TDB column",
            "benneke19_table2_caveat": "Benneke+2019 Table 2 p.4 (2457725.551189 BJD_UTC, literal TDB 2457725.5519782, +69.6 s vs Tsiaras v4) is a global linear anchor, not an individual transit.",
            "p_hst7_local_d": p_hst7,
            "hst7_slope_excess_vs_jwst_s_per_orb": hst_excess_s_orb,
            "chi2_hst7_linear": chi2_hst7_lin,
            "chi2_h5b_on_hst7": hst_chi2["H5b_c_9p21d_b_circular"],
            "chi2_h1_opt_on_hst7": hst_chi2["H1_opt_c_9p21d"],
            "chi2_h1_alt_on_hst7": hst_chi2["H1_alt_c_9p21d"],
            "chi2_h1b_on_hst7": hst_chi2["H1b_c_9p21d_free3Dnode"],
            "chi2_external_four_states_min": float(hst_min_val),
            "chi2_external_four_states_min_model": str(hst_min_model),
            "chi2_external_four_states_max": float(hst_max_val),
            "chi2_external_four_states_max_model": str(hst_max_model),
            "chi2_h7_joint_on_hst7": hst_chi2["H7_c_9p21d_plus_HST7"],
            "h7_n185_joint_summary": h7_n185_summary,
        },
        "matched_rule_injections": inj_res,
        "residual_dip_nondetection": dip_summary,
        "self_audit_measured_checks": self_audit_checks,
    }
    (OUT_DIR / "forensic_results_v6.json").write_text(
        json.dumps(sanitize_json(master_json), indent=2, allow_nan=False), encoding="utf-8"
    )

    print("[9/9] Generating all four 300-dpi publication figures & programmatic REPORT.md / RED_TEAM_AUDIT.md...", flush=True)
    # Build clean Fig 3a comparable BIC panel (14 representative rows sorted by Delta BIC vs recovered H5b!)
    bic_panel_rows = []
    fig3a_select = [
        ("H5b_c_9p21d_b_circular",    "H5b (only b circ)",        "favored_9p21"),
        ("H1_alt_c_9p21d",            "H1_alt (3D 9.21 d)",       "favored_9p21"),
        ("H1_opt_c_9p21d",            "H1_opt (3D 9.21 d)",       "favored_9p21"),
        ("H1b_c_9p21d_free3Dnode",    "H1b (free 3D node)",       "favored_9p21"),
        ("H8a_4body_9p21d_plus_4p6d", "H8a (4-body +4.6 d)",      "fourbody"),
        ("H5c_c_9p21d_c_circular",    "H5c (only c circ)",        "rival"),
        ("H4a_f0p300_inner_12p2d",    "H4a (inner ~12.2 d)",      "rival"),
        ("H4c_broad_24p25d",          "H4c (broad ~24.25 d)",     "rival"),
        ("H6_planet_b_only_timing_jitter", "H6 (No c + jitter)",  "null"),
        ("H3_c_8p962d_fixed",         "H3_fix (Cloutier+17)",     "rival"),
        ("H3b_alias_free3Dnode",      "H3b (free-node alias)",    "rival"),
        ("H5_c_9p21d_both_circ",      "H5 (both circ)",           "rival"),
        ("H2_c_8p997d_fixed",         "H2_fix (Cloutier+19)",     "rival"),
    ]
    for mk, plbl, cat in fig3a_select:
        rw = df_models[df_models["model"] == mk].iloc[0]
        if mk == "H5b_c_9p21d_b_circular":
            ptxt = f"P={rw['P_p_d']:.3f}d; flux {sg_h5b_row['delta_chi2_vs_free_b']:+.0f}"
        elif math.isfinite(rw["P_p_d"]):
            ptxt = f"P={rw['P_p_d']:.3f}d"
        else:
            ptxt = f"jit={sig_ttv_h6:.1f}s"
        bic_panel_rows.append({
            "plot_label": plbl, "category": cat,
            "bic_free_jit": float(rw["bic_free_jit"]), "delta_bic": float(rw["delta_bic_vs_best3d"]),
            "p_note": ptxt,
        })
    c4_r = df_controls[df_controls["control_id"] == "C4_fit_one_Pc_indep_phase"].iloc[0]
    bic_panel_rows.append({
        "plot_label": "C4 (uncoupled phase, k=16)", "category": "control",
        "bic_free_jit": float(c4_r["bic_free_jit"]), "delta_bic": float(c4_r["delta_bic_vs_best3d"]),
        "p_note": f"P={c4_r['P_c_d']:.3f}d",
    })
    df_bic_panel = pd.DataFrame(bic_panel_rows).sort_values("delta_bic", ascending=True).reset_index(drop=True)

    make_fig1(df_visits, freq_res, ep_grid, h1_grid_oc, h1_q05_min, h1_q95_min, e21_e22_lcs, FIG_DIR / "fig1_k218b_jwst_timing_and_3d_dynamics.png")
    make_fig2(df_4band, df_visits, df_half, e21_e22_stress, band_summary, t14_summary, FIG_DIR / "fig2_passbands_morphology_and_controls.png")
    make_fig3(df_bic_panel, rv_scan, df_pred, freq_res["rival_freq"], FIG_DIR / "fig3_3d_joint_rivals_rv_and_2027_forecasts.png")
    make_fig4(df_dip_comp, dip_summary, inj_res, FIG_DIR / "fig4_dip_completeness_and_matched_injections.png")

    render_all_reports(BUNDLE_DIR, master_json)
    print("DONE: All R6 outputs, 4 figures, and programmatic REPORT.md / RED_TEAM_AUDIT.md regenerated cleanly offline!", flush=True)


if __name__ == "__main__":
    main()
