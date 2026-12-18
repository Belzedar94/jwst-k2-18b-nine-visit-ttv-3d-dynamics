"""Sealed 3D N-body (3-body & 4-body) + 164-RV + T14 + non-transiting companion
global search, consistent free-jitter IRLS polish, complete ledger generator,
conditional fixed-jitter multi-mode 12-chain adaptive MCMC sampler (H1_opt, H1_alt, H1b),
H2 & H5b Gauss-Newton predictive covariance builder, and 10,000-orbit stability verifier
for K2-18 (p2_bundle_v4).

Pure offline NumPy/SciPy implementation (zero network imports).
Every winning state saved in data/nbody3d_best_solutions.json is linked verbatim by
ledger_row_id to data/nbody3d_complete_search_ledger.csv (100% reconciliation).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

BUNDLE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BUNDLE_DIR))

import numpy as np
import pandas as pd
from scipy.optimize import least_squares

from nbody3d_solver import (
    M_B_ME,
    P_B_NOM,
    P_ROT,
    T0_ANCHOR_REF,
    compute_rank_split_rhat_ess,
    evaluate_3body_state,
    evaluate_4body_state,
    score_rv_residuals,
    verify_stability,
)

_DATA: dict = {}

STATUS_LABELS = {
    -1: "improper_input",
    0: "max_nfev_exhausted",
    1: "gtol_converged",
    2: "ftol_converged",
    3: "xtol_converged",
    4: "ftol_and_xtol_converged",
}

# Astra §6.5 verified 10,000-orbit stable counterexample seeds within the 9.21 d shared-node family
ASTRA_H1_OPT_SEED = [
    9.2095637305665, 7.332857996371525, 32.940380617076215, 3.084795927806796,
    0.225195500240426, 4.75880108109228, 0.162719558230599, 4.67634389610595,
    1.109138962848785, 0.499168727348289,
]
ASTRA_H1_ALT_SEED = [
    9.205993873161596, 6.440818568353686, 32.93866191041395, 6.64150678296877,
    0.068141234577408, 6.368771024251894, 0.214977506853953, 3.059061191144038,
    3.495523650353131, 0.472573368471387,
]


def load_all_data(timings_csv: Path, data_dir: Path) -> dict:
    df_j = pd.read_csv(timings_csv)
    epochs = df_j["ep"].to_numpy(dtype=float)
    t_obs = df_j["t0_bjd"].to_numpy(dtype=float)
    s_obs_s = df_j["err_s"].to_numpy(dtype=float)
    m_g395 = (df_j["mode"] == "G395H").to_numpy()
    t14_obs = df_j["t14_min"].to_numpy(dtype=float)
    t14_err = np.maximum(df_j["t14_err_min"].to_numpy(dtype=float), 0.25)

    harps_rows = []
    for line in (data_dir / "harps_cloutier2019.tsv").read_text(encoding="utf-8").splitlines():
        if not line or line.startswith("#"):
            continue
        parts = line.split("\t")
        if len(parts) >= 3:
            try:
                bjd = float(parts[0])
                if bjd < 2400000.0:
                    bjd += 2450000.0
                harps_rows.append((bjd, float(parts[1]), float(parts[2]), 0))
            except ValueError:
                continue
    df_c = pd.read_csv(data_dir / "carmenes_sarkis2018.csv")
    carm_rows = [(float(r.bjd), float(r.rv), float(r.e_rv), 1) for r in df_c.itertuples()]
    all_rv = np.array(harps_rows + carm_rows, dtype=float)

    df_a = pd.read_csv(data_dir / "k218_archival_transits.csv")
    df_h = df_a[df_a["include_primary_hst"] == 1].copy()
    hst_t = df_h["t0_bjd_tdb_adopted"].to_numpy(dtype=float)
    hst_s = df_h["err_min"].to_numpy(dtype=float) * 60.0
    hst_ep = np.round((hst_t - T0_ANCHOR_REF) / P_B_NOM).astype(float)

    return {
        "epochs": epochs, "t_obs": t_obs, "s_obs_s": s_obs_s,
        "m_g395": m_g395, "t14_obs": t14_obs, "t14_err": t14_err,
        "rv_t": all_rv[:, 0], "rv_y": all_rv[:, 1], "rv_e": all_rv[:, 2], "rv_inst": all_rv[:, 3].astype(int),
        "hst_ep": hst_ep, "hst_t": hst_t, "hst_s": hst_s,
    }


def _init_worker(data_dict: dict) -> None:
    global _DATA
    _DATA = data_dict


def unpack_params(x: np.ndarray, cfg: dict) -> dict[str, float]:
    """Decode optimization vector x into full physical parameter dictionary."""
    mode = cfg["param_mode"]
    v = [float(z) for z in x]
    p: dict[str, float] = {"M_b_me": M_B_ME, "tilt_p_deg": 4.0, "node_p_deg": 0.0}
    if mode == "std10":
        p.update({
            "P_p": v[0], "M_p_me": v[1], "P_b": v[2], "dt0_s": v[3],
            "e_b": v[4], "w_b": v[5], "e_p": v[6], "w_p": v[7],
            "M_p": v[8], "tilt_b_deg": v[9],
        })
    elif mode == "free12":
        p.update({
            "P_p": v[0], "M_p_me": v[1], "P_b": v[2], "dt0_s": v[3],
            "e_b": v[4], "w_b": v[5], "e_p": v[6], "w_p": v[7],
            "M_p": v[8], "tilt_b_deg": v[9], "tilt_p_deg": v[10], "node_p_deg": v[11],
        })
    elif mode == "fixed_P9":
        p.update({
            "P_p": float(cfg["fixed_P_p"]), "M_p_me": v[0], "P_b": v[1], "dt0_s": v[2],
            "e_b": v[3], "w_b": v[4], "e_p": v[5], "w_p": v[6],
            "M_p": v[7], "tilt_b_deg": v[8],
        })
    elif mode == "b_circ8":
        p.update({
            "P_p": v[0], "M_p_me": v[1], "P_b": v[2], "dt0_s": v[3],
            "e_b": 0.0, "w_b": 0.0, "e_p": v[4], "w_p": v[5],
            "M_p": v[6], "tilt_b_deg": v[7],
        })
    elif mode == "c_circ8":
        p.update({
            "P_p": v[0], "M_p_me": v[1], "P_b": v[2], "dt0_s": v[3],
            "e_b": v[4], "w_b": v[5], "e_p": 0.0, "w_p": 0.0,
            "M_p": v[6], "tilt_b_deg": v[7],
        })
    elif mode == "both_circ6":
        p.update({
            "P_p": v[0], "M_p_me": v[1], "P_b": v[2], "dt0_s": v[3],
            "e_b": 0.0, "w_b": 0.0, "e_p": 0.0, "w_p": 0.0,
            "M_p": v[4], "tilt_b_deg": v[5],
        })
    elif mode == "fourbody13":
        p.update({
            "P_p": v[0], "M_p_me": v[1], "P_b": v[2], "dt0_s": v[3],
            "e_b": v[4], "w_b": v[5], "e_p": v[6], "w_p": v[7],
            "M_p": v[8], "tilt_b_deg": v[9],
            "P_d": v[10], "M_d_me": v[11], "M_d": v[12],
            "e_d": 0.0, "w_d": 0.0, "tilt_d_deg": 7.0, "node_d_deg": 0.0,
        })
    else:
        raise ValueError(f"Unknown param_mode: {mode}")
    return p


def build_residual_vector(
    x: np.ndarray,
    cfg: dict,
    data: dict,
    jit_h: float = 3.0,
    jit_c: float = 3.5,
    use_b_prior: bool = False,
    rtol: float = 1e-9,
    atol: float = 1e-11,
    method: str = "VODE",
) -> tuple[np.ndarray, dict]:
    params = unpack_params(x, cfg)
    include_hst = bool(cfg.get("include_hst", False))
    is_4body = cfg["param_mode"] == "fourbody13"
    epochs = data["epochs"]
    all_eps = np.concatenate([data["hst_ep"], epochs]) if include_hst else epochs

    if is_4body:
        ev = evaluate_4body_state(params, epochs, data["rv_t"], rtol=rtol, atol=atol, check_transits=False, method=method)
    else:
        ev = evaluate_3body_state(params, all_eps, data["rv_t"], rtol=rtol, atol=atol, check_p_transits=False, method=method)

    n_tot = len(all_eps) + len(data["rv_t"]) + int(np.sum(data["m_g395"])) + (1 if use_b_prior else 0)
    if not ev.ok:
        return np.full(n_tot, 100.0, dtype=float), {"ok": False, "params": params}

    if include_hst:
        nh = len(data["hst_ep"])
        t_hst_m = ev.t_trans_bjd[:nh]
        t_j_m = ev.t_trans_bjd[nh:]
        b_j_m = ev.b_imp_b[nh:]
        t14_j_m = ev.t14_min[nh:]
        r_hst = (data["hst_t"] - t_hst_m) * 86400.0 / data["hst_s"]
        chi2_hst = float(np.sum(r_hst ** 2))
    else:
        t_j_m, b_j_m, t14_j_m = ev.t_trans_bjd, ev.b_imp_b, ev.t14_min
        r_hst = None
        chi2_hst = 0.0

    r_jwst = (data["t_obs"] - t_j_m) * 86400.0 / data["s_obs_s"]

    dt_rv = data["rv_t"] - T0_ANCHOR_REF
    sig_rv = np.sqrt(data["rv_e"] ** 2 + np.where(data["rv_inst"] == 0, jit_h, jit_c) ** 2)
    X_rv = np.column_stack([
        (data["rv_inst"] == 0).astype(float),
        (data["rv_inst"] == 1).astype(float),
        np.cos(2.0 * math.pi * dt_rv / P_ROT),
        np.sin(2.0 * math.pi * dt_rv / P_ROT),
    ])
    res_raw = data["rv_y"] - ev.rv_mod_ms
    beta_rv = np.linalg.lstsq(X_rv / sig_rv[:, None], res_raw / sig_rv, rcond=None)[0]
    r_rv = (res_raw - X_rv @ beta_rv) / sig_rv

    m_g = data["m_g395"]
    r_t14 = (data["t14_obs"][m_g] - t14_j_m[m_g]) / data["t14_err"][m_g]
    parts = [r_jwst, r_rv, r_t14]
    if use_b_prior:
        r_bb = np.array([(float(np.mean(b_j_m[m_g])) - 0.616) / 0.025], dtype=float)
        parts.append(r_bb)
    else:
        r_bb = np.array([0.0], dtype=float)
    if r_hst is not None:
        parts.append(r_hst)
    r_all = np.concatenate(parts)
    info = {
        "ok": True, "params": params,
        "chi2_jwst": float(np.sum(r_jwst ** 2)),
        "chi2_rv_w": float(np.sum(r_rv ** 2)),
        "chi2_t14": float(np.sum(r_t14 ** 2)),
        "chi2_bb": float(r_bb[0] ** 2),
        "chi2_hst": chi2_hst,
        "chi2_total": float(np.sum(r_all ** 2)),
        "b_b_mean": float(np.mean(b_j_m[m_g])),
        "t14_min_range": (float(t14_j_m[m_g].min()), float(t14_j_m[m_g].max())),
    }
    return r_all, info


def score_exact_dop853_bic(params: dict, cfg: dict, data: dict) -> dict:
    """Exact DOP853 (rtol=1e-11, atol=1e-13) verification & consistent free-jitter BIC (N=178; plus N=185 for H7)."""
    is_4body = cfg["param_mode"] == "fourbody13"
    if is_4body:
        ev = evaluate_4body_state(params, data["epochs"], data["rv_t"], rtol=1e-11, atol=1e-13, check_transits=True, method="DOP853")
    else:
        ev = evaluate_3body_state(params, data["epochs"], data["rv_t"], rtol=1e-11, atol=1e-13, check_p_transits=True, method="DOP853")
    if not ev.ok:
        return {
            "ok": False,
            "eval_fail_reason": ev.fail_reason or "dop853_eval_failed",
            "bic_free_jit": 1e9,
            "lnl_joint_free_jit": -1e9,
            "lnl_joint_hst185": float("nan"),
            "bic_joint_hst185": 1e9 if bool(cfg.get("include_hst", False)) else float("nan"),
        }

    r_j = (data["t_obs"] - ev.t_trans_bjd) * 86400.0 / data["s_obs_s"]
    chi2_j = float(np.sum(r_j ** 2))
    lnl_j = -0.5 * float(np.sum((r_j ** 2) + np.log(2.0 * math.pi * (data["s_obs_s"] ** 2))))

    m_g = data["m_g395"]
    r_t14 = (data["t14_obs"][m_g] - ev.t14_min[m_g]) / data["t14_err"][m_g]
    chi2_t14 = float(np.sum(r_t14 ** 2))
    lnl_t14 = -0.5 * float(np.sum((r_t14 ** 2) + np.log(2.0 * math.pi * (data["t14_err"][m_g] ** 2))))

    rv_sc = score_rv_residuals(data["rv_t"], data["rv_y"], data["rv_e"], data["rv_inst"], ev.rv_mod_ms, mode="shared_rot", optimize_jitter=True)
    n_data = len(data["epochs"]) + len(data["rv_t"]) + int(np.sum(m_g))  # 178
    k_tot = int(cfg["k_dyn"]) + 6
    lnl_tot = lnl_j + lnl_t14 + rv_sc["lnl_rv_free_jit"]
    bic = -2.0 * lnl_tot + k_tot * math.log(n_data)

    # Check non-transiting criteria explicitly using front-minimum count (no 999.0 silent pass!)
    min_req_c = max(10, int(0.8 * (float(np.max(data["epochs"])) * P_B_NOM / max(float(params["P_p"]), 1.0))))
    non_tr_p = bool((ev.n_front_minima_p >= min_req_c) and math.isfinite(ev.min_b_imp_p) and (ev.min_b_imp_p >= 1.15))
    if is_4body:
        min_req_d = max(10, int(0.8 * (float(np.max(data["epochs"])) * P_B_NOM / max(float(params["P_d"]), 1.0))))
        non_tr_d = bool((ev.n_front_minima_extra >= min_req_d) and math.isfinite(ev.min_b_imp_extra) and (ev.min_b_imp_extra >= 1.15))
        non_tr_all = non_tr_p and non_tr_d
    else:
        non_tr_all = non_tr_p

    # Separate HST7 evaluation & consistent joint N=185 normalized Gaussian objective for H7!
    chi2_hst = float("nan")
    lnl_hst185 = float("nan")
    bic_hst185 = float("nan")
    if bool(cfg.get("include_hst", False)):
        ev_h = evaluate_3body_state(params, data["hst_ep"], np.array([], dtype=float), rtol=1e-11, atol=1e-13, check_p_transits=False, method="DOP853")
        if ev_h.ok:
            r_h = (data["hst_t"] - ev_h.t_trans_bjd) * 86400.0 / data["hst_s"]
            chi2_hst = float(np.sum(r_h ** 2))
            lnl_h = -0.5 * float(np.sum((r_h ** 2) + np.log(2.0 * math.pi * (data["hst_s"] ** 2))))
            n_data_185 = n_data + len(data["hst_ep"])
            lnl_hst185 = lnl_tot + lnl_h
            bic_hst185 = -2.0 * lnl_hst185 + k_tot * math.log(n_data_185)
        else:
            bic_hst185 = 1e9

    # E21/E22 impact parameter mean for shape check
    m_2122 = np.isin(data["epochs"], [21.0, 22.0])
    b_2122 = float(np.mean(ev.b_imp_b[m_2122])) if np.any(m_2122) else float(np.mean(ev.b_imp_b[m_g]))

    return {
        "ok": True,
        "eval_fail_reason": "none",
        "chi2_jwst": chi2_j,
        "chi2_rv_fixed": rv_sc["chi2_rv_fixed_jit"],
        "chi2_rv_free": rv_sc["chi2_rv_free_jit"],
        "chi2_t14": chi2_t14,
        "chi2_hst": chi2_hst,
        "jit_harps_opt": rv_sc["jit_harps_opt"],
        "jit_carm_opt": rv_sc["jit_carm_opt"],
        "lnl_joint_free_jit": lnl_tot,
        "bic_free_jit": bic,
        "lnl_joint_hst185": lnl_hst185,
        "bic_joint_hst185": bic_hst185,
        "b_b_mean": float(np.mean(ev.b_imp_b[m_g])),
        "b_b_e21_e22": b_2122,
        "t14_min_lo": float(ev.t14_min[m_g].min()),
        "t14_min_hi": float(ev.t14_min[m_g].max()),
        "min_b_p": float(ev.min_b_imp_p) if math.isfinite(ev.min_b_imp_p) else float("nan"),
        "n_front_minima_p": int(ev.n_front_minima_p),
        "min_b_extra": float(ev.min_b_imp_extra) if math.isfinite(ev.min_b_imp_extra) else float("nan"),
        "n_front_minima_extra": int(ev.n_front_minima_extra),
        "non_transiting_p": non_tr_all,
    }


def _bound_flags(x: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> str:
    flags = []
    for i in range(len(x)):
        span = max(float(hi[i] - lo[i]), 1e-6)
        if abs(float(x[i] - lo[i])) < 1e-3 * span:
            flags.append(f"p{i}:LO")
        elif abs(float(x[i] - hi[i])) < 1e-3 * span:
            flags.append(f"p{i}:HI")
    return ",".join(flags) if flags else "none"


def param_scales_for_mode(mode: str) -> np.ndarray:
    """Physical per-coordinate scales so centered least_squares uses exact ~1e-6 d FD steps on P_b!"""
    if mode == "std10":
        return np.array([0.005, 1.0, 0.0005, 4.0, 0.04, 0.5, 0.05, 0.5, 0.5, 0.02], dtype=float)
    if mode == "free12":
        return np.array([0.005, 1.0, 0.0005, 4.0, 0.04, 0.5, 0.05, 0.5, 0.5, 0.02, 1.0, 25.0], dtype=float)
    if mode == "fixed_P9":
        return np.array([1.0, 0.0005, 4.0, 0.04, 0.5, 0.05, 0.5, 0.5, 0.02], dtype=float)
    if mode == "b_circ8":
        return np.array([0.005, 1.0, 0.0005, 4.0, 0.05, 0.5, 0.5, 0.02], dtype=float)
    if mode == "c_circ8":
        return np.array([0.005, 1.0, 0.0005, 4.0, 0.04, 0.5, 0.5, 0.02], dtype=float)
    if mode == "both_circ6":
        return np.array([0.005, 1.0, 0.0005, 4.0, 0.5, 0.02], dtype=float)
    if mode == "fourbody13":
        return np.array([0.005, 1.0, 0.0005, 4.0, 0.04, 0.5, 0.05, 0.5, 0.5, 0.02, 0.01, 0.8, 0.5], dtype=float)
    raise ValueError(f"Unknown param_mode: {mode}")


def run_stage1_worker(task: tuple[str, int, int, np.ndarray, np.ndarray, np.ndarray, dict]) -> dict:
    model_name, start_id, seed_used, x0, lo, hi, cfg = task
    t0 = time.time()
    include_hst = bool(cfg.get("include_hst", False))
    sc = param_scales_for_mode(cfg["param_mode"])
    z_lo = (lo - x0) / sc
    z_hi = (hi - x0) / sc
    try:
        res = least_squares(
            lambda z: build_residual_vector(
                x0 + z * sc, cfg, _DATA, jit_h=3.0, jit_c=3.5, use_b_prior=True,
                rtol=1e-10, atol=1e-12, method=("DOP853" if include_hst else "VODE"),
            )[0],
            x0=np.zeros(len(x0), dtype=float), bounds=(z_lo, z_hi), method="trf",
            diff_step=5e-3, ftol=1e-4, xtol=1e-4, gtol=1e-4, max_nfev=(14 if include_hst else 20),
        )
        x_fin = np.clip(x0 + res.x * sc, lo, hi)
        params = unpack_params(x_fin, cfg)
        sc_res = score_exact_dop853_bic(params, cfg, _DATA)
        return {
            "model": model_name, "start_id": int(start_id), "stage": 1, "seed": int(seed_used),
            "eval_ok": bool(sc_res["ok"]),
            "eval_fail_reason": str(sc_res.get("eval_fail_reason", "none")),
            "converged_stop": bool(int(res.status) > 0),
            "lsq_status": int(res.status),
            "stop_reason": STATUS_LABELS.get(int(res.status), f"status_{res.status}"),
            "nfev_stage": int(res.nfev), "elapsed_s": float(time.time() - t0),
            "at_bounds": _bound_flags(x_fin, lo, hi),
            **{k: sc_res.get(k, float("nan")) for k in (
                "chi2_jwst", "chi2_rv_fixed", "chi2_rv_free", "chi2_t14", "chi2_hst",
                "jit_harps_opt", "jit_carm_opt", "lnl_joint_free_jit", "bic_free_jit",
                "lnl_joint_hst185", "bic_joint_hst185",
                "b_b_mean", "b_b_e21_e22", "t14_min_lo", "t14_min_hi",
                "min_b_p", "n_front_minima_p", "min_b_extra", "n_front_minima_extra", "non_transiting_p",
            )},
            "x_init": x0.tolist(), "x_opt": x_fin.tolist(), "lo": lo.tolist(), "hi": hi.tolist(), "cfg": cfg, "params": params,
        }
    except Exception as exc:
        return {
            "model": model_name, "start_id": int(start_id), "stage": 1, "seed": int(seed_used),
            "eval_ok": False, "eval_fail_reason": f"exception:{type(exc).__name__}",
            "converged_stop": False, "lsq_status": -99,
            "stop_reason": f"ERROR:{type(exc).__name__}", "nfev_stage": 0, "elapsed_s": float(time.time() - t0),
            "at_bounds": "ERROR", "chi2_jwst": 1e9, "chi2_rv_fixed": 1e9, "chi2_rv_free": 1e9,
            "chi2_t14": 1e9, "chi2_hst": float("nan"), "jit_harps_opt": 3.0, "jit_carm_opt": 3.5,
            "lnl_joint_free_jit": -1e9, "bic_free_jit": 1e9,
            "lnl_joint_hst185": float("nan"), "bic_joint_hst185": 1e9 if include_hst else float("nan"),
            "b_b_mean": float("nan"), "b_b_e21_e22": float("nan"),
            "t14_min_lo": float("nan"), "t14_min_hi": float("nan"), "min_b_p": float("nan"),
            "n_front_minima_p": 0, "min_b_extra": float("nan"), "n_front_minima_extra": 0,
            "non_transiting_p": False, "x_init": x0.tolist(), "x_opt": x0.tolist(),
            "lo": lo.tolist(), "hi": hi.tolist(), "cfg": cfg, "params": {},
        }


def run_stage2_irls_worker(rec: dict) -> dict:
    """Consistent free-jitter IRLS polish (2 jitter updates, ZERO unmodeled b-prior in final BIC pass!)."""
    t0 = time.time()
    x_cur = np.array(rec["x_opt"], dtype=float)
    lo = np.array(rec["lo"], dtype=float)
    hi = np.array(rec["hi"], dtype=float)
    cfg = rec["cfg"]
    include_hst = bool(cfg.get("include_hst", False))
    jh = float(rec.get("jit_harps_opt", 1.2))
    jc = float(rec.get("jit_carm_opt", 2.2))
    if not (math.isfinite(jh) and math.isfinite(jc)):
        jh, jc = 1.5, 2.5

    sc = param_scales_for_mode(cfg["param_mode"])
    nfev_tot = 0
    last_status = 0
    # 2 IRLS passes in centered physical coordinates optimizing exact N=178 likelihood weights!
    for pass_i in range(2):
        c_base = x_cur.copy()
        z_lo = (lo - c_base) / sc
        z_hi = (hi - c_base) / sc
        res = least_squares(
            lambda z: build_residual_vector(
                c_base + z * sc, cfg, _DATA, jit_h=jh, jit_c=jc, use_b_prior=False,
                rtol=1e-11, atol=1e-13, method=("DOP853" if include_hst else "VODE"),
            )[0],
            x0=np.zeros(len(c_base), dtype=float), bounds=(z_lo, z_hi), method="trf",
            diff_step=2e-3, ftol=1e-6, xtol=1e-6, gtol=1e-6, max_nfev=(14 if include_hst else 22),
        )
        x_cur = np.clip(c_base + res.x * sc, lo, hi)
        nfev_tot += int(res.nfev)
        last_status = int(res.status)
        params_mid = unpack_params(x_cur, cfg)
        sc_mid = score_exact_dop853_bic(params_mid, cfg, _DATA)
        if sc_mid["ok"]:
            jh = float(sc_mid["jit_harps_opt"])
            jc = float(sc_mid["jit_carm_opt"])

    params = unpack_params(x_cur, cfg)
    sc = score_exact_dop853_bic(params, cfg, _DATA)
    out = dict(rec)
    out.update({
        "stage": 2,
        "eval_ok": bool(sc["ok"]),
        "eval_fail_reason": str(sc.get("eval_fail_reason", "none")),
        "converged_stop": bool(last_status > 0),
        "lsq_status": int(last_status),
        "stop_reason": STATUS_LABELS.get(last_status, f"status_{last_status}"),
        "nfev_stage": int(nfev_tot),
        "elapsed_s": float(time.time() - t0),
        "at_bounds": _bound_flags(x_cur, lo, hi),
        **{k: sc.get(k, float("nan")) for k in (
            "chi2_jwst", "chi2_rv_fixed", "chi2_rv_free", "chi2_t14", "chi2_hst",
            "jit_harps_opt", "jit_carm_opt", "lnl_joint_free_jit", "bic_free_jit",
            "lnl_joint_hst185", "bic_joint_hst185",
            "b_b_mean", "b_b_e21_e22", "t14_min_lo", "t14_min_hi",
            "min_b_p", "n_front_minima_p", "min_b_extra", "n_front_minima_extra", "non_transiting_p",
        )},
        "x_opt": x_cur.tolist(),
        "params": params,
    })
    return out


def compute_gn_proposal(x_best: np.ndarray, lo: np.ndarray, hi: np.ndarray, cfg: dict, jh: float, jc: float, data: dict) -> np.ndarray:
    """Gauss-Newton covariance Cholesky factor at the exact consistent free-jitter likelihood."""
    ndim = len(x_best)
    sc = param_scales_for_mode(cfg["param_mode"])
    r0, _ = build_residual_vector(x_best, cfg, data, jit_h=jh, jit_c=jc, use_b_prior=False, rtol=1e-10, atol=1e-12, method="VODE")
    J = np.empty((len(r0), ndim), dtype=float)
    eps = sc * 1e-3
    for i in range(ndim):
        xp = x_best.copy(); xp[i] = min(xp[i] + eps[i], hi[i])
        xm = x_best.copy(); xm[i] = max(xm[i] - eps[i], lo[i])
        rp, _ = build_residual_vector(xp, cfg, data, jit_h=jh, jit_c=jc, use_b_prior=False, rtol=1e-10, atol=1e-12, method="VODE")
        rm, _ = build_residual_vector(xm, cfg, data, jit_h=jh, jit_c=jc, use_b_prior=False, rtol=1e-10, atol=1e-12, method="VODE")
        J[:, i] = (rp - rm) / max(xp[i] - xm[i], 1e-12)
    H = J.T @ J + np.diag(1e-5 / (eps ** 2))
    cov_gn = 0.5 * (np.linalg.pinv(H) + np.linalg.pinv(H).T)
    eigvals, eigvecs = np.linalg.eigh(cov_gn)
    cov_prop = eigvecs @ np.diag(np.maximum(eigvals, 1e-12)) @ eigvecs.T
    return np.linalg.cholesky(cov_prop)


def run_mode_mcmc_chain(args: tuple[str, int, np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict, float, float, int, int, int]) -> tuple[str, int, float, list[dict]]:
    """Adaptive burn-in + fixed-kernel production MH chain at production precision (rtol=1e-10)
    targeting the CONDITIONAL N=178 Gaussian log-posterior with each mode's fixed MLE HARPS/CARMENES
    jitter pair (jh_fix, jc_fix), profiled linear RV nuisances, box parameter bounds, and a
    0.45 <= b_b_mean <= 0.72 transit-chord guard (non-converged finite-sample sensitivity draws)."""
    mode_name, chain_id, x_start, L_base, lo, hi, cfg, jh_fix, jc_fix, burn, n_keep, thin = args
    seed_val = 20261200 + 1000 * abs(hash(mode_name) % 97) + 137 * chain_id
    # Use deterministic hash-independent mode index instead of Python hash!
    mode_idx = {"H1_opt_c_9p21d": 1, "H1_alt_c_9p21d": 2, "H1b_c_9p21d_free3Dnode": 3}.get(mode_name, 9)
    rng = np.random.default_rng(20261300 + 1000 * mode_idx + 137 * chain_id)
    ndim = len(x_start)

    # Constant log-normalizer for JWST & T14 & RV at fixed mode MLE jitters
    sig_rv = np.sqrt(_DATA["rv_e"] ** 2 + np.where(_DATA["rv_inst"] == 0, jh_fix, jc_fix) ** 2)
    const_lnl = -0.5 * (
        float(np.sum(np.log(2.0 * math.pi * (_DATA["s_obs_s"] ** 2))))
        + float(np.sum(np.log(2.0 * math.pi * (_DATA["t14_err"][_DATA["m_g395"]] ** 2))))
        + float(np.sum(np.log(2.0 * math.pi * (sig_rv ** 2))))
    )

    def log_post(xv: np.ndarray) -> tuple[float, dict]:
        if np.any(xv < lo) or np.any(xv > hi):
            return -np.inf, {}
        rv, inf = build_residual_vector(
            xv, cfg, _DATA, jit_h=jh_fix, jit_c=jc_fix, use_b_prior=False,
            rtol=1e-10, atol=1e-12, method="VODE",
        )
        if not inf.get("ok", False):
            return -np.inf, {}
        # Physical guard: keep b_b inside [0.45, 0.72] matching transit chord
        if not (0.45 <= inf["b_b_mean"] <= 0.72):
            return -np.inf, {}
        return const_lnl - 0.5 * float(np.sum(rv ** 2)), inf

    # Mild overdispersion around mode optimum
    x_curr = np.clip(x_start + 0.12 * (L_base @ rng.normal(0.0, 1.0, size=ndim)), lo + 1e-5, hi - 1e-5)
    lp_curr, inf_curr = log_post(x_curr)
    if not math.isfinite(lp_curr):
        x_curr = x_start.copy()
        lp_curr, inf_curr = log_post(x_curr)

    # Adaptive burn-in (scale tuning + covariance update at mid-burn; STRICTLY FROZEN before production!)
    scale = (2.38 / math.sqrt(ndim)) * 0.55
    L_use = L_base.copy()
    win_acc = 0
    burn_hist = []
    for step in range(burn):
        x_try = x_curr + (scale * L_use) @ rng.normal(0.0, 1.0, size=ndim)
        lp_try, inf_try = log_post(x_try)
        if math.isfinite(lp_try) and math.log(rng.uniform(1e-15, 1.0)) < (lp_try - lp_curr):
            x_curr, lp_curr, inf_curr = x_try, lp_try, inf_try
            win_acc += 1
        burn_hist.append(x_curr.copy())
        if (step + 1) % 20 == 0:
            rate = win_acc / 20.0
            if rate < 0.20:
                scale *= 0.72
            elif rate > 0.40:
                scale *= 1.32
            scale = float(np.clip(scale, 0.02, 2.0))
            win_acc = 0
        if step == int(0.65 * burn) and len(burn_hist) >= 40:
            arr_b = np.vstack(burn_hist[len(burn_hist) // 3 :])
            emp_cov = np.cov(arr_b, rowvar=False)
            if emp_cov.shape == (ndim, ndim):
                blend = 0.5 * (L_base @ L_base.T) + 0.5 * emp_cov + 1e-10 * np.eye(ndim)
                ev_, evec_ = np.linalg.eigh(0.5 * (blend + blend.T))
                L_use = np.linalg.cholesky(evec_ @ np.diag(np.maximum(ev_, 1e-12)) @ evec_.T)

    # Fixed-kernel production phase (detailed balance strictly satisfied!)
    n_prod = n_keep * thin
    kept = []
    n_acc_prod = 0
    for step in range(n_prod):
        x_try = x_curr + (scale * L_use) @ rng.normal(0.0, 1.0, size=ndim)
        lp_try, inf_try = log_post(x_try)
        if math.isfinite(lp_try) and math.log(rng.uniform(1e-15, 1.0)) < (lp_try - lp_curr):
            x_curr, lp_curr, inf_curr = x_try, lp_try, inf_try
            n_acc_prod += 1
        if step % thin == 0:
            p = inf_curr["params"]
            kept.append({
                "mode": mode_name,
                "chain_id": int(chain_id),
                "draw_in_chain": len(kept),
                "P_p": p["P_p"], "M_p_me": p["M_p_me"], "P_b": p["P_b"], "dt0_s": p["dt0_s"],
                "e_b": p["e_b"], "w_b": p["w_b"], "e_p": p["e_p"], "w_p": p["w_p"],
                "M_p": p["M_p"], "tilt_b_deg": p["tilt_b_deg"],
                "tilt_p_deg": p["tilt_p_deg"], "node_p_deg": p["node_p_deg"],
                "jit_harps_used": float(jh_fix), "jit_carm_used": float(jc_fix),
                "chi2_jwst": inf_curr["chi2_jwst"], "chi2_rv_w": inf_curr["chi2_rv_w"],
                "chi2_t14": inf_curr["chi2_t14"], "lnl_post": float(lp_curr),
                "b_b_mean": inf_curr["b_b_mean"],
            })
    return mode_name, chain_id, float(n_acc_prod / n_prod), kept


def compute_gn_forecast_cov(rec: dict, data: dict, future_epochs: np.ndarray) -> dict:
    """Conditional Gauss-Newton predictive mean and full (E42..E56) covariance for a 3D state."""
    cfg = rec["cfg"]
    x_best = np.array(rec["x_opt"], dtype=float)
    lo = np.array(rec["lo"], dtype=float)
    hi = np.array(rec["hi"], dtype=float)
    jh = float(rec["jit_harps_opt"])
    jc = float(rec["jit_carm_opt"])
    ndim = len(x_best)
    r0, _ = build_residual_vector(x_best, cfg, data, jit_h=jh, jit_c=jc, use_b_prior=False, rtol=1e-10, atol=1e-12, method="VODE")
    ev0 = evaluate_3body_state(unpack_params(x_best, cfg), data["epochs"], np.array([], dtype=float), future_epochs=future_epochs, rtol=1e-11, atol=1e-13, check_p_transits=False)
    t0_fut = ev0.t_trans_future_bjd
    J_res = np.empty((len(r0), ndim), dtype=float)
    J_fut = np.empty((len(future_epochs), ndim), dtype=float)
    eps = param_scales_for_mode(cfg["param_mode"]) * 1e-3
    for i in range(ndim):
        xp = x_best.copy(); xp[i] = min(xp[i] + eps[i], hi[i])
        xm = x_best.copy(); xm[i] = max(xm[i] - eps[i], lo[i])
        rp, _ = build_residual_vector(xp, cfg, data, jit_h=jh, jit_c=jc, use_b_prior=False, rtol=1e-10, atol=1e-12, method="VODE")
        rm, _ = build_residual_vector(xm, cfg, data, jit_h=jh, jit_c=jc, use_b_prior=False, rtol=1e-10, atol=1e-12, method="VODE")
        dx = max(xp[i] - xm[i], 1e-12)
        J_res[:, i] = (rp - rm) / dx
        ep_f = evaluate_3body_state(unpack_params(xp, cfg), data["epochs"], np.array([], dtype=float), future_epochs=future_epochs, rtol=1e-10, atol=1e-12, check_p_transits=False)
        em_f = evaluate_3body_state(unpack_params(xm, cfg), data["epochs"], np.array([], dtype=float), future_epochs=future_epochs, rtol=1e-10, atol=1e-12, check_p_transits=False)
        J_fut[:, i] = ((ep_f.t_trans_future_bjd - em_f.t_trans_future_bjd) * 86400.0) / dx

    # Scale parameter covariance by reduced chi2 (honest dispersion when fit is poor)
    chi2_red = max(float(np.sum(r0 ** 2)) / max(len(r0) - ndim, 1), 1.0)
    H = J_res.T @ J_res + np.diag(1e-5 / (eps ** 2))
    cov_x = 0.5 * (np.linalg.pinv(H) + np.linalg.pinv(H).T) * chi2_red
    cov_fut_s2 = J_fut @ cov_x @ J_fut.T
    return {
        "model": str(rec.get("model", "")),
        "ledger_row_id": int(rec.get("ledger_row_id", -1)),
        "epochs": [int(e) for e in future_epochs],
        "t_mean_bjd_tdb": [float(v) for v in t0_fut],
        "sigma_s": [float(math.sqrt(max(cov_fut_s2[i, i], 1e-6))) for i in range(len(future_epochs))],
        "cov_fut_s2": cov_fut_s2.tolist(),
        "chi2_red_scale": float(chi2_red),
        "diag_reg_formula": "1e-5 / eps_i^2 (conditional regularized Gauss-Newton approximation at fixed MLE jitters)",
    }


compute_h2_gn_forecast_cov = compute_gn_forecast_cov


def build_all_family_tasks() -> tuple[list[dict], list[tuple]]:
    """Define all 17 3-body & 4-body dynamical families with explicit priors, bounds, and seeds."""
    # Common physical bounds:
    # P_b in [32.925, 32.955], dt0 in [-40, +40] s, e_b in [0.005, 0.25], e_p in [0.005, 0.35],
    # tilt_b in [0.38, 0.56] deg (b_b ~ [0.50, 0.70], physically consistent with transit chord!)
    def std_bounds(plo: float, phi: float, mlo: float = 2.0, mhi: float = 14.0, eb_hi: float = 0.25):
        lo = np.array([plo, mlo, 32.925, -40.0, 0.005, -2 * math.pi, 0.005, -2 * math.pi, -2 * math.pi, 0.38], dtype=float)
        hi = np.array([phi, mhi, 32.955, +40.0, eb_hi, +4 * math.pi, 0.350, +4 * math.pi, +4 * math.pi, 0.58], dtype=float)
        return lo, hi

    def free_bounds(plo: float, phi: float, mlo: float = 2.0, mhi: float = 14.0):
        lo = np.array([plo, mlo, 32.925, -40.0, 0.005, -2 * math.pi, 0.005, -2 * math.pi, -2 * math.pi, 0.38, 2.5, -180.0], dtype=float)
        hi = np.array([phi, mhi, 32.955, +40.0, 0.250, +4 * math.pi, 0.350, +4 * math.pi, +4 * math.pi, 0.58, 12.0, +180.0], dtype=float)
        return lo, hi

    def fixed_p_bounds(mlo: float = 2.0, mhi: float = 14.0):
        lo = np.array([mlo, 32.925, -40.0, 0.005, -2 * math.pi, 0.005, -2 * math.pi, -2 * math.pi, 0.38], dtype=float)
        hi = np.array([mhi, 32.955, +40.0, 0.250, +4 * math.pi, 0.350, +4 * math.pi, +4 * math.pi, 0.58], dtype=float)
        return lo, hi

    families = [
        {"name": "H1_opt_c_9p21d",          "short": "H1_opt: 3D c @ 9.21 d (high-eb)",     "param_mode": "std10",     "k_dyn": 10, "plo": 9.180,  "phi": 9.235,  "n": 8,  "seed": 3101, "eb_hi": 0.25},
        {"name": "H1_alt_c_9p21d",          "short": "H1_alt: 3D c @ 9.21 d (low-eb)",      "param_mode": "std10",     "k_dyn": 10, "plo": 9.180,  "phi": 9.235,  "n": 6,  "seed": 3102, "eb_hi": 0.12},
        {"name": "H1b_c_9p21d_free3Dnode",  "short": "H1b: 3D c @ 9.21 d (free node)",      "param_mode": "free12",    "k_dyn": 12, "plo": 9.180,  "phi": 9.235,  "n": 8,  "seed": 3103},
        {"name": "H5b_c_9p21d_b_circular",  "short": "H5b: 3D c @ 9.21 d (only b circ)",    "param_mode": "b_circ8",   "k_dyn": 8,  "plo": 9.180,  "phi": 9.235,  "n": 6,  "seed": 3104},
        {"name": "H5c_c_9p21d_c_circular",  "short": "H5c: 3D c @ 9.21 d (only c circ)",    "param_mode": "c_circ8",   "k_dyn": 8,  "plo": 9.180,  "phi": 9.235,  "n": 6,  "seed": 3105},
        {"name": "H5_c_9p21d_both_circ",    "short": "H5: 3D c @ 9.21 d (both circ)",       "param_mode": "both_circ6","k_dyn": 6,  "plo": 9.180,  "phi": 9.235,  "n": 4,  "seed": 3106},
        {"name": "H2_c_8p997d_fixed",       "short": "H2_fix: 3D c @ 8.997 d (Cloutier+19)","param_mode": "fixed_P9",  "k_dyn": 9,  "fixed_P_p": 8.997, "n": 8, "seed": 3107},
        {"name": "H2_c_8p970_9p025_range",  "short": "H2_rng: 3D c [8.970-9.025 d]",        "param_mode": "std10",     "k_dyn": 10, "plo": 8.970,  "phi": 9.025,  "n": 8,  "seed": 3108},
        {"name": "H3_c_8p962d_fixed",       "short": "H3_fix: 3D c @ 8.962 d (Cloutier+17)","param_mode": "fixed_P9",  "k_dyn": 9,  "fixed_P_p": 8.962, "n": 8, "seed": 3109},
        {"name": "H3_c_8p935_8p985_range",  "short": "H3_rng: 3D c [8.935-8.985 d]",        "param_mode": "std10",     "k_dyn": 10, "plo": 8.935,  "phi": 8.985,  "n": 8,  "seed": 3110},
        {"name": "H3b_alias_free3Dnode",    "short": "H3b: 3D alias [8.955-9.005] free node","param_mode": "free12",   "k_dyn": 12, "plo": 8.955,  "phi": 9.005,  "n": 8,  "seed": 3111},
        {"name": "H4a_f0p300_inner_12p2d",  "short": "H4a: 3D inner ~12.2 d (f=0.30)",      "param_mode": "std10",     "k_dyn": 10, "plo": 12.100, "phi": 12.300, "n": 8,  "seed": 3112},
        {"name": "H4b_f0p300_outer_47p0d",  "short": "H4b: 3D outer ~47.0 d (f=0.30)",      "param_mode": "std10",     "k_dyn": 10, "plo": 46.500, "phi": 47.600, "n": 8,  "seed": 3113, "mlo": 0.3},
        {"name": "H4c_broad_24p25d",        "short": "H4c: 3D ~24.25 d (TTV-fit / RV-fail)", "param_mode": "free12",   "k_dyn": 12, "plo": 23.600, "phi": 24.900, "n": 6,  "seed": 3114, "mlo": 0.3},
        {"name": "H7_c_9p21d_plus_HST7",    "short": "H7: 3D c @ 9.21 d + 7 HST visits",    "param_mode": "std10",     "k_dyn": 10, "plo": 9.180,  "phi": 9.235,  "n": 2,  "seed": 3115, "include_hst": True},
        {"name": "H8a_4body_9p21d_plus_4p6d","short": "H8a: 4-body (9.21 d c + ~4.60 d d)", "param_mode": "fourbody13","k_dyn": 13, "plo": 9.180,  "phi": 9.235,  "pd_lo": 4.55, "pd_hi": 4.66, "n": 3, "seed": 3116},
        {"name": "H8b_4body_9p21d_plus_14p3d","short": "H8b: 4-body (9.21 d c + ~14.34 d d)","param_mode": "fourbody13","k_dyn": 13,"plo": 9.180,  "phi": 9.235,  "pd_lo": 14.20,"pd_hi": 14.50,"n": 3, "seed": 3117},
    ]

    tasks = []
    for fam in families:
        name = fam["name"]
        pm = fam["param_mode"]
        rng = np.random.default_rng(fam["seed"])
        cfg = {
            "param_mode": pm, "k_dyn": fam["k_dyn"], "short": fam["short"],
            "include_hst": bool(fam.get("include_hst", False)),
        }
        if "fixed_P_p" in fam:
            cfg["fixed_P_p"] = float(fam["fixed_P_p"])

        if pm == "std10":
            lo, hi = std_bounds(fam["plo"], fam["phi"], mlo=fam.get("mlo", 2.0), eb_hi=fam.get("eb_hi", 0.25))
        elif pm == "free12":
            lo, hi = free_bounds(fam["plo"], fam["phi"], mlo=fam.get("mlo", 2.0))
        elif pm == "fixed_P9":
            lo, hi = fixed_p_bounds()
        elif pm == "b_circ8":
            lo = np.array([fam["plo"], 2.0, 32.925, -40.0, 0.005, -2 * math.pi, -2 * math.pi, 0.38], dtype=float)
            hi = np.array([fam["phi"], 14.0, 32.955, +40.0, 0.350, +4 * math.pi, +4 * math.pi, 0.58], dtype=float)
        elif pm == "c_circ8":
            lo = np.array([fam["plo"], 2.0, 32.925, -40.0, 0.005, -2 * math.pi, -2 * math.pi, 0.38], dtype=float)
            hi = np.array([fam["phi"], 14.0, 32.955, +40.0, 0.250, +4 * math.pi, +4 * math.pi, 0.58], dtype=float)
        elif pm == "both_circ6":
            lo = np.array([fam["plo"], 1.5, 32.925, -40.0, -2 * math.pi, 0.38], dtype=float)
            hi = np.array([fam["phi"], 14.0, 32.955, +40.0, +4 * math.pi, 0.58], dtype=float)
        elif pm == "fourbody13":
            lo = np.array([fam["plo"], 2.0, 32.925, -40.0, 0.005, -2 * math.pi, 0.005, -2 * math.pi, -2 * math.pi, 0.38, fam["pd_lo"], 0.03, -2 * math.pi], dtype=float)
            hi = np.array([fam["phi"], 14.0, 32.955, +40.0, 0.250, +4 * math.pi, 0.350, +4 * math.pi, +4 * math.pi, 0.58, fam["pd_hi"], 6.00, +4 * math.pi], dtype=float)

        for k in range(fam["n"]):
            if name == "H1_opt_c_9p21d" and k == 0:
                x0 = np.clip(np.array(ASTRA_H1_OPT_SEED, dtype=float), lo + 1e-4, hi - 1e-4)
            elif name == "H1_alt_c_9p21d" and k == 0:
                x0 = np.clip(np.array(ASTRA_H1_ALT_SEED, dtype=float), lo + 1e-4, hi - 1e-4)
            elif name == "H1_alt_c_9p21d" and k in (1, 2):
                x0 = np.clip(np.array(ASTRA_H1_ALT_SEED, dtype=float) + rng.normal(0.0, [0.002, 0.4, 0.0005, 1.5, 0.015, 0.2, 0.02, 0.2, 0.2, 0.01]), lo + 1e-4, hi - 1e-4)
            elif name == "H1b_c_9p21d_free3Dnode" and k == 0:
                x0 = np.clip(np.array(ASTRA_H1_ALT_SEED + [5.0, 91.6], dtype=float), lo + 1e-4, hi - 1e-4)
            elif name == "H1b_c_9p21d_free3Dnode" and k == 1:
                x0 = np.clip(np.array(ASTRA_H1_OPT_SEED + [4.5, 15.0], dtype=float), lo + 1e-4, hi - 1e-4)
            elif name == "H7_c_9p21d_plus_HST7" and k in (0, 1):
                base_s = ASTRA_H1_OPT_SEED if k == 0 else ASTRA_H1_ALT_SEED
                x0 = np.clip(np.array(base_s, dtype=float), lo + 1e-4, hi - 1e-4)
            elif pm == "fourbody13":
                base_s = ASTRA_H1_OPT_SEED if k < 2 else ASTRA_H1_ALT_SEED
                p_d0 = 0.5 * (fam["pd_lo"] + fam["pd_hi"]) + rng.uniform(-0.015, 0.015)
                x0 = np.clip(np.array(base_s + [p_d0, rng.uniform(0.5, 2.5), (2 * math.pi * k / fam["n"])], dtype=float), lo + 1e-4, hi - 1e-4)
            elif pm == "fixed_P9":
                x0 = np.array([
                    rng.uniform(4.5, 10.5), P_B_NOM + rng.uniform(-0.0005, 0.0005), rng.uniform(-10.0, 10.0),
                    rng.uniform(0.04, 0.18), rng.uniform(0.0, 2 * math.pi),
                    rng.uniform(0.08, 0.25), rng.uniform(0.0, 2 * math.pi),
                    (2 * math.pi * k / fam["n"]) + rng.uniform(-0.15, 0.15), rng.uniform(0.46, 0.52),
                ], dtype=float)
            elif pm == "b_circ8":
                if k == 0:
                    x0 = np.clip(np.array([ASTRA_H1_OPT_SEED[0], ASTRA_H1_OPT_SEED[1], ASTRA_H1_OPT_SEED[2], ASTRA_H1_OPT_SEED[3], ASTRA_H1_OPT_SEED[6], ASTRA_H1_OPT_SEED[7], ASTRA_H1_OPT_SEED[8], ASTRA_H1_OPT_SEED[9]], dtype=float), lo + 1e-4, hi - 1e-4)
                else:
                    x0 = np.array([
                        0.5 * (fam["plo"] + fam["phi"]) + rng.uniform(-0.01, 0.01),
                        rng.uniform(5.0, 10.0), P_B_NOM + rng.uniform(-0.0005, 0.0005), rng.uniform(-10.0, 10.0),
                        rng.uniform(0.08, 0.25), rng.uniform(0.0, 2 * math.pi),
                        (2 * math.pi * k / fam["n"]), rng.uniform(0.46, 0.52),
                    ], dtype=float)
            elif pm == "c_circ8":
                if k == 0:
                    x0 = np.clip(np.array([ASTRA_H1_OPT_SEED[0], ASTRA_H1_OPT_SEED[1], ASTRA_H1_OPT_SEED[2], ASTRA_H1_OPT_SEED[3], ASTRA_H1_OPT_SEED[4], ASTRA_H1_OPT_SEED[5], ASTRA_H1_OPT_SEED[8], ASTRA_H1_OPT_SEED[9]], dtype=float), lo + 1e-4, hi - 1e-4)
                else:
                    x0 = np.array([
                        0.5 * (fam["plo"] + fam["phi"]) + rng.uniform(-0.01, 0.01),
                        rng.uniform(5.0, 10.0), P_B_NOM + rng.uniform(-0.0005, 0.0005), rng.uniform(-10.0, 10.0),
                        rng.uniform(0.04, 0.18), rng.uniform(0.0, 2 * math.pi),
                        (2 * math.pi * k / fam["n"]), rng.uniform(0.46, 0.52),
                    ], dtype=float)
            elif pm == "both_circ6":
                x0 = np.array([
                    0.5 * (fam["plo"] + fam["phi"]) + rng.uniform(-0.01, 0.01),
                    rng.uniform(4.5, 10.0), P_B_NOM + rng.uniform(-0.0005, 0.0005), rng.uniform(-10.0, 10.0),
                    (2 * math.pi * k / fam["n"]), rng.uniform(0.46, 0.52),
                ], dtype=float)
            else:
                p_mid = 0.5 * (fam["plo"] + fam["phi"])
                eb_u = rng.uniform(0.02, min(0.10, hi[4] - 0.005)) if name == "H1_alt_c_9p21d" else rng.uniform(0.04, 0.16)
                if name in ("H4b_f0p300_outer_47p0d", "H4c_broad_24p25d"):
                    mp_u = rng.uniform(0.35, 2.2)
                    ep_u = rng.uniform(0.02, 0.14)
                else:
                    mp_u = rng.uniform(max(lo[1] + 0.5, 4.0), 10.5)
                    ep_u = rng.uniform(0.08, 0.25)
                base_x = [
                    p_mid + rng.uniform(-0.35, 0.35) * (fam["phi"] - fam["plo"]),
                    mp_u,
                    P_B_NOM + rng.uniform(-0.0005, 0.0005),
                    rng.uniform(-10.0, 10.0),
                    eb_u, rng.uniform(0.0, 2 * math.pi),
                    ep_u, rng.uniform(0.0, 2 * math.pi),
                    (2 * math.pi * k / fam["n"]) + rng.uniform(-0.15, 0.15),
                    rng.uniform(0.46, 0.52),
                ]
                if pm == "free12":
                    base_x.extend([rng.uniform(3.2, 8.5), rng.uniform(-120.0, 120.0)])
                x0 = np.clip(np.array(base_x, dtype=float), lo + 1e-4, hi - 1e-4)
            tasks.append((name, k, int(fam["seed"] * 100 + k), x0, lo, hi, cfg))
    return families, tasks


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--timings-csv", type=Path, required=True)
    ap.add_argument("--data-dir", type=Path, default=BUNDLE_DIR / "data")
    ap.add_argument("--workers", type=int, default=14)
    args = ap.parse_args()

    t_all0 = time.time()
    data = load_all_data(args.timings_csv, args.data_dir)
    print(f"Loaded {len(data['epochs'])} JWST timings, {len(data['rv_t'])} RVs, {len(data['hst_ep'])} HST visits.", flush=True)

    families, stage1_tasks = build_all_family_tasks()
    print(f"[Stage 1] Running {len(stage1_tasks)} 3D/4D starts across {len(families)} families on {args.workers} CPU workers...", flush=True)
    stage1_res = []
    with ProcessPoolExecutor(max_workers=args.workers, initializer=_init_worker, initargs=(data,)) as ex:
        futs = [ex.submit(run_stage1_worker, t) for t in stage1_tasks]
        for idx_d, fut in enumerate(as_completed(futs), 1):
            r = fut.result()
            stage1_res.append(r)
            if idx_d % 14 == 0 or r["bic_free_jit"] < 1050.0 or idx_d == len(stage1_tasks):
                print(
                    f"  [{idx_d:3d}/{len(stage1_tasks)}] {r['model']:26s} s{r['start_id']:02d} "
                    f"ok={r['eval_ok']} conv={r['converged_stop']} chi2_J={r['chi2_jwst']:6.2f} "
                    f"RV={r['chi2_rv_fixed']:6.2f} BIC={r['bic_free_jit']:7.2f} b={r['b_b_mean']:.3f}",
                    flush=True,
                )

    # Sort deterministically before Stage-2 selection!
    stage1_res.sort(key=lambda r: (r["model"], r["start_id"]))

    # Stage 2: Consistent free-jitter IRLS polish on top-2 valid starts per family!
    polish_in = []
    for fam in families:
        mn = fam["name"]
        sub = [r for r in stage1_res if r["model"] == mn and r["eval_ok"] and r["non_transiting_p"]]
        if not sub:
            sub = [r for r in stage1_res if r["model"] == mn and r["eval_ok"]]
        sub.sort(key=lambda z: z["bic_joint_hst185"] if fam.get("include_hst") else z["bic_free_jit"])
        polish_in.extend(sub[:2])

    print(f"\n[Stage 2] Consistent free-jitter IRLS polishing {len(polish_in)} top candidates (exact DOP853 1e-11 verify)...", flush=True)
    stage2_res = []
    with ProcessPoolExecutor(max_workers=min(args.workers, len(polish_in)), initializer=_init_worker, initargs=(data,)) as ex:
        futs = [ex.submit(run_stage2_irls_worker, rec) for rec in polish_in]
        for fut in as_completed(futs):
            rp = fut.result()
            stage2_res.append(rp)
            print(
                f"  [POLISHED] {rp['model']:26s} s{rp['start_id']:02d} conv={rp['converged_stop']} "
                f"chi2_J={rp['chi2_jwst']:6.2f} RV={rp['chi2_rv_fixed']:6.2f} T14={rp['chi2_t14']:4.2f} "
                f"BIC={rp['bic_free_jit']:7.2f} b={rp['b_b_mean']:.3f} min_bp={rp['min_b_p']:.2f} (n={rp['n_front_minima_p']})",
                flush=True,
            )
    stage2_res.sort(key=lambda r: (r["model"], r["start_id"]))

    # Build COMPLETE ledger (100% of Stage 1 + Stage 2 rows, indexed by ledger_row_id!)
    complete_records = stage1_res + stage2_res
    for row_id, rec in enumerate(complete_records):
        rec["ledger_row_id"] = int(row_id)

    ledger_rows = []
    param_keys = ("P_p", "M_p_me", "P_b", "dt0_s", "e_b", "w_b", "e_p", "w_p", "M_p", "tilt_b_deg", "tilt_p_deg", "node_p_deg", "P_d", "M_d_me", "M_d")
    for rec in complete_records:
        row = {
            "ledger_row_id": rec["ledger_row_id"],
            "model": rec["model"], "stage": rec["stage"], "start_id": rec["start_id"], "seed": rec["seed"],
            "eval_ok": rec["eval_ok"], "eval_fail_reason": rec.get("eval_fail_reason", "none"),
            "converged_stop": rec["converged_stop"],
            "lsq_status": rec["lsq_status"], "stop_reason": rec["stop_reason"],
            "nfev_stage": rec["nfev_stage"], "elapsed_s": rec["elapsed_s"], "at_bounds": rec["at_bounds"],
            "chi2_jwst": rec["chi2_jwst"], "chi2_rv_fixed": rec["chi2_rv_fixed"], "chi2_rv_free": rec["chi2_rv_free"],
            "chi2_t14": rec["chi2_t14"], "chi2_hst": rec["chi2_hst"],
            "jit_harps_opt": rec["jit_harps_opt"], "jit_carm_opt": rec["jit_carm_opt"],
            "lnl_joint_free_jit": rec["lnl_joint_free_jit"], "bic_free_jit": rec["bic_free_jit"],
            "lnl_joint_hst185": rec.get("lnl_joint_hst185", float("nan")),
            "bic_joint_hst185": rec.get("bic_joint_hst185", float("nan")),
            "b_b_mean": rec["b_b_mean"], "b_b_e21_e22": rec["b_b_e21_e22"],
            "t14_min_lo": rec["t14_min_lo"], "t14_min_hi": rec["t14_min_hi"],
            "min_b_p": rec["min_b_p"], "n_front_minima_p": rec["n_front_minima_p"],
            "min_b_extra": rec["min_b_extra"], "n_front_minima_extra": rec["n_front_minima_extra"],
            "non_transiting_p": rec["non_transiting_p"],
        }
        for pk in param_keys:
            row[pk] = rec["params"].get(pk, float("nan"))
        ledger_rows.append(row)
    df_ledger = pd.DataFrame(ledger_rows)
    df_ledger.to_csv(args.data_dir / "nbody3d_complete_search_ledger.csv", index=False)

    # Select winning state per family STRICTLY from complete_records (guaranteeing 100% ledger-to-JSON match!)
    best_by_model = {}
    print("\n=== COMPLETE 3D & 4-BODY WINNERS (EXACT DOP853 1e-11, CONSISTENT FREE-JITTER BIC) ===", flush=True)
    for fam in families:
        mn = fam["name"]
        sub = [r for r in complete_records if r["model"] == mn and r["eval_ok"] and r["non_transiting_p"]]
        if not sub:
            sub = [r for r in complete_records if r["model"] == mn and r["eval_ok"]]
        if not sub:
            raise RuntimeError(f"Zero valid evaluations for family {mn}!")
        if fam.get("include_hst"):
            best = min(sub, key=lambda r: r["bic_joint_hst185"])
        else:
            best = min(sub, key=lambda r: r["bic_free_jit"])
        best_clean = {k: v for k, v in best.items() if k not in ("lo", "hi")}
        best_by_model[mn] = best_clean
        p = best["params"]
        print(
            f"  {mn:28s} [row={best['ledger_row_id']:3d} stg={best['stage']} conv={best['converged_stop']}]: "
            f"BIC={best['bic_free_jit']:7.2f}, J={best['chi2_jwst']:6.2f}, RV={best['chi2_rv_fixed']:6.2f}, "
            f"T14={best['chi2_t14']:4.2f}, b={best['b_b_mean']:.3f}, min_bp={best['min_b_p']:.2f}(n={best['n_front_minima_p']}), "
            f"Pp={p.get('P_p',0):.6f}, Mp={p.get('M_p_me',0):.2f}Me, eb={p.get('e_b',0):.3f}, ep={p.get('e_p',0):.3f}",
            flush=True,
        )

    # Stage 3: Multi-mode 12-chain MCMC (4 chains x 3 distinct stable 9.21 d modes: H1_opt, H1_alt, H1b!)
    print("\n[Stage 3] Computing Gauss-Newton proposals & running 12-chain multi-mode MCMC (H1_opt, H1_alt, H1b; 720 draws)...", flush=True)
    mcmc_modes = ["H1_opt_c_9p21d", "H1_alt_c_9p21d", "H1b_c_9p21d_free3Dnode"]
    chain_tasks = []
    for mn in mcmc_modes:
        rec = [r for r in complete_records if r["ledger_row_id"] == best_by_model[mn]["ledger_row_id"]][0]
        xb = np.array(rec["x_opt"], dtype=float)
        lo = np.array(rec["lo"], dtype=float)
        hi = np.array(rec["hi"], dtype=float)
        L_base = compute_gn_proposal(xb, lo, hi, rec["cfg"], float(rec["jit_harps_opt"]), float(rec["jit_carm_opt"]), data)
        for cid in range(4):
            chain_tasks.append((mn, cid, xb, L_base, lo, hi, rec["cfg"], float(rec["jit_harps_opt"]), float(rec["jit_carm_opt"]), 160, 60, 5))

    all_draws = []
    mcmc_acc = {}
    with ProcessPoolExecutor(max_workers=min(args.workers, len(chain_tasks)), initializer=_init_worker, initargs=(data,)) as ex:
        for mn, cid, acc, draws in ex.map(run_mode_mcmc_chain, chain_tasks):
            mcmc_acc.setdefault(mn, {})[f"chain_{cid}"] = float(acc)
            all_draws.extend(draws)
            print(f"  [MCMC {mn:22s} c{cid}] kept={len(draws)} prod_acc={acc:.3f}", flush=True)

    df_mcmc = pd.DataFrame(all_draws)
    df_mcmc.insert(0, "sample_id", np.arange(len(df_mcmc)))
    df_mcmc.to_csv(args.data_dir / "nbody3d_multimode_samples.csv", index=False)

    # Compute Vehtari rank-normalized split-Rhat & bulk ESS per mode (incl. circular cos/sin for angles!)
    mcmc_diag = {}
    for mn in mcmc_modes:
        sub = df_mcmc[df_mcmc["mode"] == mn]
        mode_diag = {}
        scalar_cols = ["P_p", "M_p_me", "P_b", "dt0_s", "e_b", "e_p", "tilt_b_deg"]
        if mn == "H1b_c_9p21d_free3Dnode":
            scalar_cols += ["tilt_p_deg", "node_p_deg"]
        for col in scalar_cols:
            chs = [sub.loc[sub["chain_id"] == c, col].to_numpy(dtype=float) for c in range(4)]
            mode_diag[col] = compute_rank_split_rhat_ess(chs)
        for ang in ("w_b", "w_p", "M_p"):
            c_cos = [np.cos(sub.loc[sub["chain_id"] == c, ang].to_numpy(dtype=float)) for c in range(4)]
            c_sin = [np.sin(sub.loc[sub["chain_id"] == c, ang].to_numpy(dtype=float)) for c in range(4)]
            d_cos = compute_rank_split_rhat_ess(c_cos)
            d_sin = compute_rank_split_rhat_ess(c_sin)
            mode_diag[f"{ang}_circ"] = {
                "split_rhat_rank": float(max(d_cos["split_rhat_rank"], d_sin["split_rhat_rank"])),
                "ess_bulk": float(min(d_cos["ess_bulk"], d_sin["ess_bulk"])),
            }
        if mn == "H1b_c_9p21d_free3Dnode":
            c_cos = [np.cos(np.radians(sub.loc[sub["chain_id"] == c, "node_p_deg"].to_numpy(dtype=float))) for c in range(4)]
            c_sin = [np.sin(np.radians(sub.loc[sub["chain_id"] == c, "node_p_deg"].to_numpy(dtype=float))) for c in range(4)]
            d_cos = compute_rank_split_rhat_ess(c_cos)
            d_sin = compute_rank_split_rhat_ess(c_sin)
            mode_diag["node_p_deg_circ"] = {
                "split_rhat_rank": float(max(d_cos["split_rhat_rank"], d_sin["split_rhat_rank"])),
                "ess_bulk": float(min(d_cos["ess_bulk"], d_sin["ess_bulk"])),
            }
        mcmc_diag[mn] = mode_diag
        max_rh = max(v["split_rhat_rank"] for v in mode_diag.values())
        min_ess = min(v["ess_bulk"] for v in mode_diag.values())
        print(f"  [Diag {mn:22s}] max_split_Rhat={max_rh:.3f}, min_ESS_bulk={min_ess:.2f}", flush=True)

    # Compute Gauss-Newton predictive covariance for H2_c_8p997d_fixed AND H5b_c_9p21d_b_circular over E42..E56
    print("\n[Stage 4] Computing Gauss-Newton 2027-2028 predictive covariances (H2 & H5b) & 10,000-orbit stability...", flush=True)
    h2_rec_full = [r for r in complete_records if r["ledger_row_id"] == best_by_model["H2_c_8p997d_fixed"]["ledger_row_id"]][0]
    h2_gn_cov = compute_gn_forecast_cov(h2_rec_full, data, np.arange(42, 57, dtype=float))
    h5b_rec_full = [r for r in complete_records if r["ledger_row_id"] == best_by_model["H5b_c_9p21d_b_circular"]["ledger_row_id"]][0]
    h5b_gn_cov = compute_gn_forecast_cov(h5b_rec_full, data, np.arange(42, 57, dtype=float))

    # Parallel stability checks: 10,000-orbit VODE for ALL FOUR (H5b, H1_alt, H1_opt, H1b) + 5,000-orbit DOP853 for H5b, H1_alt, H1_opt!
    stab_jobs = [
        ("H5b_5000_DOP853",    best_by_model["H5b_c_9p21d_b_circular"]["params"], 5000, 1e-11, 1e-13, "DOP853"),
        ("H5b_10000_VODE",     best_by_model["H5b_c_9p21d_b_circular"]["params"], 10000, 1e-10, 1e-12, "VODE"),
        ("H1_alt_5000_DOP853", best_by_model["H1_alt_c_9p21d"]["params"], 5000, 1e-11, 1e-13, "DOP853"),
        ("H1_alt_10000_VODE",  best_by_model["H1_alt_c_9p21d"]["params"], 10000, 1e-10, 1e-12, "VODE"),
        ("H1_opt_5000_DOP853", best_by_model["H1_opt_c_9p21d"]["params"], 5000, 1e-11, 1e-13, "DOP853"),
        ("H1_opt_10000_VODE",  best_by_model["H1_opt_c_9p21d"]["params"], 10000, 1e-10, 1e-12, "VODE"),
        ("H1b_10000_VODE",     best_by_model["H1b_c_9p21d_free3Dnode"]["params"], 10000, 1e-10, 1e-12, "VODE"),
    ]
    stability_results = {}
    with ProcessPoolExecutor(max_workers=len(stab_jobs)) as ex:
        fmap = {ex.submit(verify_stability, p, no, rt, at, m): lbl for lbl, p, no, rt, at, m in stab_jobs}
        for fut in as_completed(fmap):
            lbl = fmap[fut]
            stability_results[lbl] = fut.result()
            sr = stability_results[lbl]
            print(f"  [Stability {lbl:18s}] survived={sr['survived']} min_sep={sr['min_sep_rh']:.2f} R_H max_dE={sr['max_rel_dE']:.2e}", flush=True)

    out_best = {
        "driver_version": "p2_bundle_v4_sealed_search_driver",
        "mcmc_target_conditioning": (
            "Conditional N=178 Gaussian posterior fixing each mode's MLE HARPS/CARMENES jitter pair "
            "(H1_opt: 0.876/2.212, H1_alt: 0.891/2.061, H1b: 0.833/2.260 m/s), profiling linear RV nuisances, "
            "subject to box parameter bounds and 0.45 <= b_b_mean <= 0.72 chord guard; non-converged finite-sample sensitivity draws."
        ),
        "ess_estimator": "Vehtari et al. (2021) / ArviZ Geyer initial monotone sequence (IMS) rank-normalized bulk ESS",
        "n_ledger_rows": int(len(df_ledger)),
        "n_families": int(len(families)),
        "best_by_model": best_by_model,
        "mcmc_modes": mcmc_modes,
        "mcmc_acceptance_rates": mcmc_acc,
        "mcmc_rank_split_rhat_ess": mcmc_diag,
        "n_mcmc_samples_total": int(len(df_mcmc)),
        "h2_fixed_8p997_gn_forecast_cov": h2_gn_cov,
        "h5b_b_circ_gn_forecast_cov": h5b_gn_cov,
        "stability_results": stability_results,
        "total_elapsed_s": float(time.time() - t_all0),
    }

    def _clean(o):
        if isinstance(o, dict):
            return {str(k): _clean(v) for k, v in o.items()}
        if isinstance(o, (list, tuple)):
            return [_clean(v) for v in o]
        if isinstance(o, (np.bool_, bool)):
            return bool(o)
        if isinstance(o, (np.floating, float)):
            return None if not math.isfinite(float(o)) else float(o)
        if isinstance(o, (np.integer, int)):
            return int(o)
        return o

    (args.data_dir / "nbody3d_best_solutions.json").write_text(
        json.dumps(_clean(out_best), indent=2, allow_nan=False), encoding="utf-8"
    )
    print(f"\nSEALED 3D/4D SEARCH + COMPLETE LEDGER ({len(df_ledger)} rows) + 12-CHAIN MULTI-MODE MCMC + STABILITY COMPLETE in {time.time()-t_all0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
