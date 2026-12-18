"""Exact 3D 3-body and 4-body N-body + 164-RV + T14 + non-transiting companion
dynamical engine, independent-phase causal controls, and Vehtari et al. (2021)
rank-normalized split-Rhat / Geyer IMS bulk ESS diagnostics for K2-18 (p2_bundle_v6).

Pure offline NumPy/SciPy implementation (zero network imports).
Uses inner-first Jacobi 3D initialization with exact DOP853 integration
(rtol=1e-11, atol=1e-13), sky-plane transit-center root finding (y*vy + z*vz = 0, x > 0),
exact front-minimum bracketing for companion conjunctions (counting n_front_minima_p),
exact stellar reflex radial velocity (-v_star,x), consistent free-jitter Gaussian
joint log-likelihood / BIC, and multi-thousand-orbit stability verification.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.integrate import ode, solve_ivp
from scipy.optimize import minimize, minimize_scalar
from scipy.stats import norm

# Physical constants (IAU / REBOUND-compatible units: AU, M_sun, day)
G_AU = 2.959122082855911e-4
ME_MSUN = 3.00348959632e-6
AU_M = 149597870700.0
AU_D_TO_MS = AU_M / 86400.0
RSUN_AU = 0.004650467260962157

# Adopted K2-18 stellar & planet-b physical scales (Benneke+2019; Cloutier+2019)
M_STAR = 0.495
R_STAR_RSUN = 0.4445
R_STAR_AU = R_STAR_RSUN * RSUN_AU
M_B_ME = 8.63
RP_RS = 0.0540
P_ROT = 39.63
T0_ANCHOR_REF = 2459965.469472
P_B_NOM = 32.9399825


def solve_kepler(M: float, e: float) -> float:
    """Solve M = E - e sin(E) to machine precision (<1e-14 rad)."""
    M_wrap = math.atan2(math.sin(M), math.cos(M))
    E = M_wrap + e * math.sin(M_wrap) + 0.5 * e * e * math.sin(2.0 * M_wrap)
    for _ in range(14):
        f = E - e * math.sin(E) - M_wrap
        fp = 1.0 - e * math.cos(E)
        dE = -f / fp
        E += dE
        if abs(dE) < 1e-14:
            break
    return E


def elements_to_cart_3d(
    mu: float,
    P: float,
    e: float,
    omega: float,
    M_anom: float | None,
    f_true: float | None,
    tilt_rad: float,
    node_rad: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """3D Cartesian relative state (observer at +x, sky plane (y, z))."""
    a = (mu * (P / (2.0 * math.pi)) ** 2) ** (1.0 / 3.0)
    if f_true is None:
        if M_anom is None:
            raise ValueError("Provide either M_anom or f_true")
        E = solve_kepler(M_anom, e)
        f = 2.0 * math.atan2(
            math.sqrt(1.0 + e) * math.sin(0.5 * E),
            math.sqrt(1.0 - e) * math.cos(0.5 * E),
        )
    else:
        f = f_true
    p = a * (1.0 - e * e)
    r = p / (1.0 + e * math.cos(f))
    u = f + omega
    v_fac = math.sqrt(mu / p)
    x0 = r * math.cos(u)
    y0 = r * math.sin(u)
    vx0 = -v_fac * (math.sin(u) + e * math.sin(omega))
    vy0 = v_fac * (math.cos(u) + e * math.cos(omega))

    ct, st = math.cos(tilt_rad), math.sin(tilt_rad)
    x1 = x0 * ct
    y1 = y0
    z1 = x0 * st
    vx1 = vx0 * ct
    vy1 = vy0
    vz1 = vx0 * st

    if node_rad != 0.0:
        cn, sn = math.cos(node_rad), math.sin(node_rad)
        y2 = y1 * cn - z1 * sn
        z2 = y1 * sn + z1 * cn
        vy2 = vy1 * cn - vz1 * sn
        vz2 = vy1 * sn + vz1 * cn
        return np.array([x1, y2, z2], dtype=float), np.array([vx1, vy2, vz2], dtype=float)
    return np.array([x1, y1, z1], dtype=float), np.array([vx1, vy1, vz1], dtype=float)


def init_nbody_jacobi(planets: list[dict]) -> tuple[np.ndarray, np.ndarray, dict[str, int]]:
    """General inner-first Jacobi 3D initializer for N_p >= 1 planets around K2-18.

    Each planet dict contains: name, P, M_me, e, w, M_anom (or None), f_true (or None),
    tilt_rad, node_rad. Planets are sorted ascending by orbital period P.
    Returns (y0 [6*(N_p+1)], masses [N_p+1], index_map {name -> body_idx}).
    """
    ordered = sorted(planets, key=lambda d: float(d["P"]))
    n_tot = 1 + len(ordered)
    masses = np.empty(n_tot, dtype=float)
    masses[0] = M_STAR
    pos = np.zeros((n_tot, 3), dtype=float)
    vel = np.zeros((n_tot, 3), dtype=float)
    idx_map = {"star": 0}
    m_cum = M_STAR

    for k, pl in enumerate(ordered, start=1):
        mp = float(pl["M_me"]) * ME_MSUN
        masses[k] = mp
        idx_map[str(pl["name"])] = k
        mu_k = G_AU * (m_cum + mp)
        r_rel, v_rel = elements_to_cart_3d(
            mu_k, float(pl["P"]), float(pl["e"]), float(pl["w"]),
            M_anom=pl.get("M_anom"), f_true=pl.get("f_true"),
            tilt_rad=float(pl["tilt_rad"]), node_rad=float(pl.get("node_rad", 0.0)),
        )
        m_new = m_cum + mp
        shift_r = -(mp / m_new) * r_rel
        shift_v = -(mp / m_new) * v_rel
        pos[:k] += shift_r
        vel[:k] += shift_v
        pos[k] = (m_cum / m_new) * r_rel
        vel[k] = (m_cum / m_new) * v_rel
        m_cum = m_new

    y0 = np.concatenate([pos.reshape(-1), vel.reshape(-1)])
    return y0, masses, idx_map


def init_3body_jacobi(
    P_p: float,
    M_p_me: float,
    e_p: float,
    w_p: float,
    M_p: float,
    tilt_p_rad: float,
    P_b: float,
    e_b: float,
    w_b: float,
    tilt_b_rad: float,
    node_p_rad: float = 0.0,
    M_b_me: float = M_B_ME,
) -> tuple[np.ndarray, np.ndarray, int, int]:
    """Inner-first 3D Jacobi initialization supporting both inner and outer perturbers."""
    planets = [
        {"name": "p", "P": P_p, "M_me": M_p_me, "e": e_p, "w": w_p, "M_anom": M_p, "f_true": None, "tilt_rad": tilt_p_rad, "node_rad": node_p_rad},
        {"name": "b", "P": P_b, "M_me": M_b_me, "e": e_b, "w": w_b, "M_anom": None, "f_true": -w_b, "tilt_rad": tilt_b_rad, "node_rad": 0.0},
    ]
    y0, masses, imap = init_nbody_jacobi(planets)
    return y0, masses, imap["b"], imap["p"]


_sqrt = math.sqrt


def nbody3_rhs(t: float, y: np.ndarray, masses: np.ndarray) -> list[float]:
    gm0 = G_AU * float(masses[0])
    gm1 = G_AU * float(masses[1])
    gm2 = G_AU * float(masses[2])
    r0x, r0y, r0z, r1x, r1y, r1z, r2x, r2y, r2z, v0x, v0y, v0z, v1x, v1y, v1z, v2x, v2y, v2z = y.tolist()
    dx01 = r1x - r0x; dy01 = r1y - r0y; dz01 = r1z - r0z
    dx02 = r2x - r0x; dy02 = r2y - r0y; dz02 = r2z - r0z
    dx12 = r2x - r1x; dy12 = r2y - r1y; dz12 = r2z - r1z
    d01 = dx01 * dx01 + dy01 * dy01 + dz01 * dz01; i01 = 1.0 / (d01 * _sqrt(d01))
    d02 = dx02 * dx02 + dy02 * dy02 + dz02 * dz02; i02 = 1.0 / (d02 * _sqrt(d02))
    d12 = dx12 * dx12 + dy12 * dy12 + dz12 * dz12; i12 = 1.0 / (d12 * _sqrt(d12))
    return [
        v0x, v0y, v0z, v1x, v1y, v1z, v2x, v2y, v2z,
        gm1 * dx01 * i01 + gm2 * dx02 * i02,
        gm1 * dy01 * i01 + gm2 * dy02 * i02,
        gm1 * dz01 * i01 + gm2 * dz02 * i02,
        -gm0 * dx01 * i01 + gm2 * dx12 * i12,
        -gm0 * dy01 * i01 + gm2 * dy12 * i12,
        -gm0 * dz01 * i01 + gm2 * dz12 * i12,
        -gm0 * dx02 * i02 - gm1 * dx12 * i12,
        -gm0 * dy02 * i02 - gm1 * dy12 * i12,
        -gm0 * dz02 * i02 - gm1 * dz12 * i12,
    ]


def nbody4_rhs(t: float, y: np.ndarray, masses: np.ndarray) -> list[float]:
    """Fast native-float 4-body Cartesian gravitational RHS (star + 3 planets)."""
    gm0 = G_AU * float(masses[0])
    gm1 = G_AU * float(masses[1])
    gm2 = G_AU * float(masses[2])
    gm3 = G_AU * float(masses[3])
    (r0x, r0y, r0z, r1x, r1y, r1z, r2x, r2y, r2z, r3x, r3y, r3z,
     v0x, v0y, v0z, v1x, v1y, v1z, v2x, v2y, v2z, v3x, v3y, v3z) = y.tolist()
    dx01 = r1x - r0x; dy01 = r1y - r0y; dz01 = r1z - r0z
    dx02 = r2x - r0x; dy02 = r2y - r0y; dz02 = r2z - r0z
    dx03 = r3x - r0x; dy03 = r3y - r0y; dz03 = r3z - r0z
    dx12 = r2x - r1x; dy12 = r2y - r1y; dz12 = r2z - r1z
    dx13 = r3x - r1x; dy13 = r3y - r1y; dz13 = r3z - r1z
    dx23 = r3x - r2x; dy23 = r3y - r2y; dz23 = r3z - r2z
    d01 = dx01 * dx01 + dy01 * dy01 + dz01 * dz01; i01 = 1.0 / (d01 * _sqrt(d01))
    d02 = dx02 * dx02 + dy02 * dy02 + dz02 * dz02; i02 = 1.0 / (d02 * _sqrt(d02))
    d03 = dx03 * dx03 + dy03 * dy03 + dz03 * dz03; i03 = 1.0 / (d03 * _sqrt(d03))
    d12 = dx12 * dx12 + dy12 * dy12 + dz12 * dz12; i12 = 1.0 / (d12 * _sqrt(d12))
    d13 = dx13 * dx13 + dy13 * dy13 + dz13 * dz13; i13 = 1.0 / (d13 * _sqrt(d13))
    d23 = dx23 * dx23 + dy23 * dy23 + dz23 * dz23; i23 = 1.0 / (d23 * _sqrt(d23))
    return [
        v0x, v0y, v0z, v1x, v1y, v1z, v2x, v2y, v2z, v3x, v3y, v3z,
        gm1 * dx01 * i01 + gm2 * dx02 * i02 + gm3 * dx03 * i03,
        gm1 * dy01 * i01 + gm2 * dy02 * i02 + gm3 * dy03 * i03,
        gm1 * dz01 * i01 + gm2 * dz02 * i02 + gm3 * dz03 * i03,
        -gm0 * dx01 * i01 + gm2 * dx12 * i12 + gm3 * dx13 * i13,
        -gm0 * dy01 * i01 + gm2 * dy12 * i12 + gm3 * dy13 * i13,
        -gm0 * dz01 * i01 + gm2 * dz12 * i12 + gm3 * dz13 * i13,
        -gm0 * dx02 * i02 - gm1 * dx12 * i12 + gm3 * dx23 * i23,
        -gm0 * dy02 * i02 - gm1 * dy12 * i12 + gm3 * dy23 * i23,
        -gm0 * dz02 * i02 - gm1 * dz12 * i12 + gm3 * dz23 * i23,
        -gm0 * dx03 * i03 - gm1 * dx13 * i13 - gm2 * dx23 * i23,
        -gm0 * dy03 * i03 - gm1 * dy13 * i13 - gm2 * dy23 * i23,
        -gm0 * dz03 * i03 - gm1 * dz13 * i13 - gm2 * dz23 * i23,
    ]


def nbody_gen_rhs(t: float, y: np.ndarray, masses: np.ndarray) -> np.ndarray:
    """General N-body Cartesian gravitational RHS (fast scalar paths for 3-body and 4-body)."""
    nb = len(masses)
    if nb == 3:
        return nbody3_rhs(t, y, masses)
    if nb == 4:
        return nbody4_rhs(t, y, masses)
    pos = y[: 3 * nb].reshape(nb, 3)
    out = np.empty(6 * nb, dtype=float)
    out[: 3 * nb] = y[3 * nb :]
    acc = np.zeros((nb, 3), dtype=float)
    for i in range(nb):
        for j in range(i + 1, nb):
            dr = pos[j] - pos[i]
            inv_r3 = G_AU / ((dr[0] * dr[0] + dr[1] * dr[1] + dr[2] * dr[2]) ** 1.5)
            acc[i] += masses[j] * inv_r3 * dr
            acc[j] -= masses[i] * inv_r3 * dr
    out[3 * nb :] = acc.reshape(-1)
    return out


def total_energy(y: np.ndarray, masses: np.ndarray) -> float:
    nb = len(masses)
    pos = y[: 3 * nb].reshape(nb, 3)
    vel = y[3 * nb :].reshape(nb, 3)
    ke = 0.5 * float(np.sum(masses * np.sum(vel * vel, axis=1)))
    pe = 0.0
    for i in range(nb):
        for j in range(i + 1, nb):
            pe -= G_AU * masses[i] * masses[j] / float(np.linalg.norm(pos[j] - pos[i]))
    return ke + pe


def mutual_hill_radius_au(masses: np.ndarray, a1: float, a2: float) -> float:
    return 0.5 * (a1 + a2) * (((masses[1] + masses[2]) / (3.0 * masses[0])) ** (1.0 / 3.0))


@dataclass
class NBodyEvalResult:
    ok: bool
    t_trans_bjd: np.ndarray
    b_imp_b: np.ndarray
    t14_min: np.ndarray
    min_b_imp_p: float
    rv_mod_ms: np.ndarray
    t_trans_future_bjd: np.ndarray | None = None
    b_imp_future_b: np.ndarray | None = None
    t14_future_min: np.ndarray | None = None
    n_front_minima_p: int = 0
    min_b_imp_extra: float = float("nan")
    n_front_minima_extra: int = 0
    fail_reason: str = ""


def rk4_step(t: float, y: np.ndarray, dt: float, masses: np.ndarray) -> np.ndarray:
    rhs = nbody3_rhs if len(masses) == 3 else nbody_gen_rhs
    k1 = np.asarray(rhs(t, y, masses), dtype=float)
    k2 = np.asarray(rhs(t + 0.5 * dt, y + 0.5 * dt * k1, masses), dtype=float)
    k3 = np.asarray(rhs(t + 0.5 * dt, y + 0.5 * dt * k2, masses), dtype=float)
    k4 = np.asarray(rhs(t + dt, y + dt * k3, masses), dtype=float)
    return y + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)


def integrate_vode_samples(
    y0: np.ndarray,
    masses: np.ndarray,
    t_targets: np.ndarray,
    rtol: float = 1e-9,
    atol: float = 1e-11,
) -> tuple[bool, np.ndarray]:
    """Fast Fortran VODE Adams-12 integration from t=0 to monotone sequence t_targets."""
    rhs = nbody3_rhs if len(masses) == 3 else nbody_gen_rhs
    integrator = ode(rhs).set_integrator("vode", method="adams", order=12, rtol=rtol, atol=atol, nsteps=140000)
    integrator.set_initial_value(y0, 0.0).set_f_params(masses)
    out = np.empty((len(y0), len(t_targets)), dtype=float)
    for k, tv in enumerate(t_targets):
        tf = float(tv)
        if abs(tf - integrator.t) > 1e-15:
            integrator.integrate(tf)
            if not integrator.successful():
                return False, out
        out[:, k] = integrator.y
    return True, out


def _measure_front_conjunctions(
    sol_fwd,
    masses: np.ndarray,
    body_idx: int,
    period_est_d: float,
    t_span_d: float,
) -> tuple[float, int]:
    """Bracket exact front sky-separation minima (g = dr_y*dv_y + dr_z*dv_z crossing - to + with dr_x > 0).

    Fixes R2 sign-flip-of-y heuristic and silent 999.0 fallback (Astra §6.1).
    Returns (min_b_imp, n_front_minima). If n_front_minima == 0, returns (nan, 0).
    """
    nb = len(masses)
    rhs = nbody3_rhs if nb == 3 else nbody_gen_rhs
    rp_sl = slice(3 * body_idx, 3 * body_idx + 3)
    vp_sl = slice(3 * nb + 3 * body_idx, 3 * nb + 3 * body_idx + 3)
    step_d = min(max(period_est_d / 14.0, 0.15), 0.50)
    n_pts = max(250, int(math.ceil(t_span_d / step_d)) + 1)
    t_grid = np.linspace(0.0, t_span_d, n_pts)
    st_g = sol_fwd.sol(t_grid)
    drx = st_g[rp_sl.start, :] - st_g[0, :]
    dry = st_g[rp_sl.start + 1, :] - st_g[1, :]
    drz = st_g[rp_sl.start + 2, :] - st_g[2, :]
    dvy = st_g[vp_sl.start + 1, :] - st_g[3 * nb + 1, :]
    dvz = st_g[vp_sl.start + 2, :] - st_g[3 * nb + 2, :]
    g_arr = dry * dvy + drz * dvz

    min_b = float("inf")
    n_min = 0
    for k in range(len(t_grid) - 1):
        # Minimum of projected sky distance occurs where g = d(0.5*(y^2+z^2))/dt crosses from <=0 to >=0
        if (drx[k] > 0.0 or drx[k + 1] > 0.0) and g_arr[k] <= 0.0 and g_arr[k + 1] >= 0.0:
            # Linear interpolation seed then Newton-Raphson polish
            denom = g_arr[k + 1] - g_arr[k]
            frac = (-g_arr[k] / denom) if abs(denom) > 1e-18 else 0.5
            tc = float(t_grid[k] + frac * (t_grid[k + 1] - t_grid[k]))
            for _ in range(8):
                if tc < 0.0 or tc > t_span_d:
                    break
                st = sol_fwd.sol(tc)
                acc = np.asarray(rhs(tc, st, masses), dtype=float)
                dr = st[rp_sl] - st[0:3]
                dv = st[vp_sl] - st[3 * nb : 3 * nb + 3]
                da = acc[vp_sl] - acc[3 * nb : 3 * nb + 3]
                g = float(dr[1] * dv[1] + dr[2] * dv[2])
                gp = float(dv[1] * dv[1] + dv[2] * dv[2] + dr[1] * da[1] + dr[2] * da[2])
                if gp <= 0.0 or not math.isfinite(gp):
                    break
                dt = -g / gp
                if abs(dt) > 0.5 * step_d:
                    dt = math.copysign(0.5 * step_d, dt)
                tc += dt
                if abs(dt) < 1e-9:
                    break
            if 0.0 <= tc <= t_span_d:
                st = sol_fwd.sol(tc)
                dr = st[rp_sl] - st[0:3]
                if dr[0] > 0.0:
                    bp = math.hypot(float(dr[1]), float(dr[2])) / R_STAR_AU
                    n_min += 1
                    if bp < min_b:
                        min_b = bp

    if n_min == 0:
        return float("nan"), 0
    return float(min_b), int(n_min)


class _IntegrationAbort(RuntimeError):
    """Raised when an adaptive integration exceeds its safe evaluation cap (e.g., planetary collision)."""


def _guarded_solve_ivp(rhs_fn, t_span, y0, masses, rtol, atol, max_rhs_evals: int = 80000, **kw):
    cnt = [0]

    def wrapped(t, y):
        cnt[0] += 1
        if cnt[0] > max_rhs_evals:
            raise _IntegrationAbort()
        return rhs_fn(t, y, masses)

    try:
        return solve_ivp(wrapped, t_span, y0, method="DOP853", rtol=rtol, atol=atol, **kw)
    except _IntegrationAbort:
        class _Fail:
            success = False
        return _Fail()


def evaluate_3body_state(
    params: dict[str, float],
    epochs_jwst: np.ndarray,
    rv_times_bjd: np.ndarray,
    future_epochs: np.ndarray | None = None,
    extra_past_epochs: np.ndarray | None = None,
    rtol: float = 1e-11,
    atol: float = 1e-13,
    check_p_transits: bool = True,
    method: str = "DOP853",
) -> NBodyEvalResult:
    """Integrate one 3D 3-body dynamical state forward and backward from common anchor epoch."""
    dt0_s = float(params.get("dt0_s", 0.0))
    t_anchor = T0_ANCHOR_REF + dt0_s / 86400.0
    P_p = float(params["P_p"])
    M_p_me = float(params["M_p_me"])
    e_p = float(params["e_p"])
    w_p = float(params["w_p"])
    M_p = float(params["M_p"])
    tilt_p_rad = math.radians(float(params.get("tilt_p_deg", 4.0)))
    node_p_rad = math.radians(float(params.get("node_p_deg", 0.0)))
    P_b = float(params["P_b"])
    e_b = float(params["e_b"])
    w_b = float(params["w_b"])
    tilt_b_rad = math.radians(float(params.get("tilt_b_deg", 0.48)))
    M_b_me = float(params.get("M_b_me", M_B_ME))

    y0, masses, idx_b, idx_p = init_3body_jacobi(
        P_p, M_p_me, e_p, w_p, M_p, tilt_p_rad,
        P_b, e_b, w_b, tilt_b_rad, node_p_rad=node_p_rad, M_b_me=M_b_me,
    )

    max_ep = float(np.max(epochs_jwst))
    if future_epochs is not None and len(future_epochs) > 0:
        max_ep = max(max_ep, float(np.max(future_epochs)))
    t_fwd_end = max(max_ep * P_B_NOM + 5.0, 5.0)

    rv_rel = rv_times_bjd - t_anchor if len(rv_times_bjd) > 0 else np.array([], dtype=float)
    t_bwd_end = min(float(np.min(epochs_jwst)) * P_B_NOM - 5.0, -5.0)
    if len(rv_rel) > 0:
        t_bwd_end = min(t_bwd_end, float(np.min(rv_rel)) - 5.0)
    if extra_past_epochs is not None and len(extra_past_epochs) > 0:
        t_bwd_end = min(t_bwd_end, float(np.min(extra_past_epochs)) * P_B_NOM - 5.0)

    # Fast VODE branch for global search & MCMC
    if method == "VODE" and (not check_p_transits) and (future_epochs is None) and (extra_past_epochs is None) and (float(np.min(epochs_jwst)) >= 0.0):
        rb_sl = slice(3 * idx_b, 3 * idx_b + 3)
        vb_sl = slice(9 + 3 * idx_b, 12 + 3 * idx_b)
        ig_f = ode(nbody3_rhs).set_integrator("vode", method="adams", order=12, rtol=rtol, atol=atol, nsteps=140000)
        ig_f.set_initial_value(y0, 0.0).set_f_params(masses)
        t_j = np.empty(len(epochs_jwst), dtype=float)
        b_j = np.empty(len(epochs_jwst), dtype=float)
        d_j = np.empty(len(epochs_jwst), dtype=float)
        for i, ep in enumerate(epochs_jwst):
            t_nom = float(ep) * P_B_NOM
            if t_nom > ig_f.t + 1e-12:
                ig_f.integrate(t_nom)
                if not ig_f.successful():
                    return NBodyEvalResult(False, t_j, b_j, d_j, float("nan"), np.array([]), fail_reason="vode_fwd_abort")
            t_cur = float(ig_f.t)
            st = ig_f.y.copy()
            ok_ep = False
            for _ in range(10):
                acc = np.asarray(nbody3_rhs(t_cur, st, masses), dtype=float)
                dr = st[rb_sl] - st[0:3]
                dv = st[vb_sl] - st[9:12]
                da = acc[vb_sl] - acc[9:12]
                g = dr[1] * dv[1] + dr[2] * dv[2]
                gp = dv[1] * dv[1] + dv[2] * dv[2] + dr[1] * da[1] + dr[2] * da[2]
                if gp <= 0.0 or not math.isfinite(gp):
                    break
                dt = -g / gp
                if abs(dt) > 2.0:
                    dt = math.copysign(2.0, dt)
                n_sub = max(1, int(math.ceil(abs(dt) / 0.02)))
                h_sub = dt / n_sub
                for _s in range(n_sub):
                    st = rk4_step(t_cur, st, h_sub, masses)
                    t_cur += h_sub
                if abs(dt) < 1e-10:
                    ok_ep = True
                    break
            dr = st[rb_sl] - st[0:3]
            dv = st[vb_sl] - st[9:12]
            if (not ok_ep) or dr[0] <= 0.0:
                return NBodyEvalResult(False, t_j, b_j, d_j, float("nan"), np.array([]), fail_reason="vode_b_transit_root_or_behind_star")
            t_j[i] = t_anchor + t_cur
            sky_r = math.hypot(dr[1], dr[2])
            sky_v = math.hypot(dv[1], dv[2])
            b = sky_r / R_STAR_AU
            b_j[i] = b
            chord = (1.0 + RP_RS) ** 2 - b * b
            if chord <= 0.0:
                return NBodyEvalResult(False, t_j, b_j, d_j, float("nan"), np.array([]), fail_reason="vode_b_non_transiting_chord")
            d_j[i] = (2.0 * R_STAR_AU * math.sqrt(chord) / sky_v) * 1440.0

        if len(rv_rel) == 0:
            return NBodyEvalResult(True, t_j, b_j, d_j, float("nan"), np.array([], dtype=float), n_front_minima_p=0)
        rv_u_asc, inv_rv = np.unique(rv_rel, return_inverse=True)
        rv_u_desc = rv_u_asc[::-1]
        ok_rv, y_rv = integrate_vode_samples(y0, masses, rv_u_desc, rtol=rtol, atol=atol)
        if not ok_rv:
            return NBodyEvalResult(False, t_j, b_j, d_j, float("nan"), np.array([]), fail_reason="vode_bwd_rv_abort")
        rv_mod = (-y_rv[9, :] * AU_D_TO_MS)[::-1][inv_rv]
        return NBodyEvalResult(True, t_j, b_j, d_j, float("nan"), rv_mod, n_front_minima_p=0)

    sol_fwd = _guarded_solve_ivp(
        nbody3_rhs, (0.0, t_fwd_end), y0, masses, rtol=rtol, atol=atol, max_rhs_evals=500000, dense_output=True,
    )
    if not sol_fwd.success:
        return NBodyEvalResult(False, np.array([]), np.array([]), np.array([]), float("nan"), np.array([]), fail_reason="dop853_fwd_abort")

    need_bwd_dense = (float(np.min(epochs_jwst)) < 0.0) or (extra_past_epochs is not None and len(extra_past_epochs) > 0)
    sol_zero = None
    sol_bwd = None
    if need_bwd_dense:
        sol_bwd = _guarded_solve_ivp(
            nbody3_rhs, (0.0, t_bwd_end), y0, masses, rtol=rtol, atol=atol, max_rhs_evals=600000, dense_output=True,
        )
    else:
        sol_zero = _guarded_solve_ivp(
            nbody3_rhs, (0.0, -0.5), y0, masses, rtol=rtol, atol=atol, max_rhs_evals=20000, dense_output=True,
        )
        if len(rv_rel) > 0:
            rv_u_asc, inv_rv = np.unique(rv_rel, return_inverse=True)
            rv_u_desc = rv_u_asc[::-1]
            sol_bwd = _guarded_solve_ivp(
                nbody3_rhs, (0.0, t_bwd_end), y0, masses, rtol=rtol, atol=atol, max_rhs_evals=600000, t_eval=rv_u_desc, dense_output=False,
            )
    if (sol_bwd is not None and not sol_bwd.success) or (sol_zero is not None and not sol_zero.success):
        why = "dop853_zero_abort" if (sol_zero is not None and not sol_zero.success) else "dop853_bwd_abort"
        return NBodyEvalResult(False, np.array([]), np.array([]), np.array([]), float("nan"), np.array([]), fail_reason=why)

    def eval_state(t: float) -> np.ndarray:
        if t >= 0.0:
            return sol_fwd.sol(t)
        if sol_zero is not None and t >= -0.5:
            return sol_zero.sol(t)
        return sol_bwd.sol(t)

    rb_sl = slice(3 * idx_b, 3 * idx_b + 3)
    vb_sl = slice(9 + 3 * idx_b, 12 + 3 * idx_b)

    def find_b_transits(eps: np.ndarray) -> tuple[bool, np.ndarray, np.ndarray, np.ndarray]:
        t_out = np.empty(len(eps), dtype=float)
        b_out = np.empty(len(eps), dtype=float)
        d_out = np.empty(len(eps), dtype=float)
        for i, ep in enumerate(eps):
            t = float(ep) * P_B_NOM
            ok_ep = False
            for _ in range(10):
                st = eval_state(t)
                acc = np.asarray(nbody3_rhs(t, st, masses), dtype=float)
                dr = st[rb_sl] - st[0:3]
                dv = st[vb_sl] - st[9:12]
                da = acc[vb_sl] - acc[9:12]
                g = dr[1] * dv[1] + dr[2] * dv[2]
                gp = dv[1] * dv[1] + dv[2] * dv[2] + dr[1] * da[1] + dr[2] * da[2]
                if gp <= 0.0 or not math.isfinite(gp):
                    break
                dt = -g / gp
                if abs(dt) > 5.0:
                    dt = math.copysign(5.0, dt)
                t += dt
                if abs(dt) < 1e-11:
                    ok_ep = True
                    break
            st = eval_state(t)
            dr = st[rb_sl] - st[0:3]
            dv = st[vb_sl] - st[9:12]
            if (not ok_ep) or dr[0] <= 0.0:
                return False, t_out, b_out, d_out
            t_out[i] = t_anchor + t
            sky_r = math.hypot(dr[1], dr[2])
            sky_v = math.hypot(dv[1], dv[2])
            b = sky_r / R_STAR_AU
            b_out[i] = b
            chord = (1.0 + RP_RS) ** 2 - b * b
            if chord <= 0.0:
                return False, t_out, b_out, d_out
            d_out[i] = (2.0 * R_STAR_AU * math.sqrt(chord) / sky_v) * 1440.0
        return True, t_out, b_out, d_out

    ok_j, t_j, b_j, d_j = find_b_transits(epochs_jwst)
    if not ok_j:
        return NBodyEvalResult(False, t_j, b_j, d_j, float("nan"), np.array([]), fail_reason="dop853_b_transit_or_chord_fail")

    t_fut, b_fut, d_fut = None, None, None
    if future_epochs is not None and len(future_epochs) > 0:
        ok_f, t_fut, b_fut, d_fut = find_b_transits(future_epochs)
        if not ok_f:
            return NBodyEvalResult(False, t_j, b_j, d_j, float("nan"), np.array([]), fail_reason="dop853_future_transit_fail")

    min_b_p, n_min_p = float("nan"), 0
    if check_p_transits and M_p_me > 0.0:
        t_span_j = float(np.max(epochs_jwst)) * P_B_NOM
        min_b_p, n_min_p = _measure_front_conjunctions(sol_fwd, masses, idx_p, P_p, t_span_j)

    if len(rv_rel) == 0:
        rv_mod = np.array([], dtype=float)
    elif need_bwd_dense:
        st_rv = sol_bwd.sol(rv_rel)
        rv_mod = -st_rv[9, :] * AU_D_TO_MS
    else:
        rv_u_asc_vals = (-sol_bwd.y[9, :] * AU_D_TO_MS)[::-1]
        rv_mod = rv_u_asc_vals[inv_rv]
    return NBodyEvalResult(True, t_j, b_j, d_j, min_b_p, rv_mod, t_fut, b_fut, d_fut, n_front_minima_p=n_min_p)


def evaluate_4body_state(
    params: dict[str, float],
    epochs_jwst: np.ndarray,
    rv_times_bjd: np.ndarray,
    rtol: float = 1e-11,
    atol: float = 1e-13,
    check_transits: bool = True,
    method: str = "DOP853",
) -> NBodyEvalResult:
    """Integrate a 4-body 3D state (star + b + inner c + extra circular planet d) via DOP853 or VODE."""
    dt0_s = float(params.get("dt0_s", 0.0))
    t_anchor = T0_ANCHOR_REF + dt0_s / 86400.0
    planets = [
        {
            "name": "b", "P": float(params["P_b"]), "M_me": float(params.get("M_b_me", M_B_ME)),
            "e": float(params["e_b"]), "w": float(params["w_b"]), "M_anom": None, "f_true": -float(params["w_b"]),
            "tilt_rad": math.radians(float(params.get("tilt_b_deg", 0.49))), "node_rad": 0.0,
        },
        {
            "name": "c", "P": float(params["P_p"]), "M_me": float(params["M_p_me"]),
            "e": float(params["e_p"]), "w": float(params["w_p"]), "M_anom": float(params["M_p"]), "f_true": None,
            "tilt_rad": math.radians(float(params.get("tilt_p_deg", 4.0))),
            "node_rad": math.radians(float(params.get("node_p_deg", 0.0))),
        },
        {
            "name": "d", "P": float(params["P_d"]), "M_me": float(params["M_d_me"]),
            "e": float(params.get("e_d", 0.0)), "w": float(params.get("w_d", 0.0)), "M_anom": float(params["M_d"]), "f_true": None,
            "tilt_rad": math.radians(float(params.get("tilt_d_deg", 7.0))),
            "node_rad": math.radians(float(params.get("node_d_deg", 0.0))),
        },
    ]
    y0, masses, imap = init_nbody_jacobi(planets)
    nb = len(masses)
    idx_b, idx_c, idx_d = imap["b"], imap["c"], imap["d"]
    rb_sl = slice(3 * idx_b, 3 * idx_b + 3)
    vb_sl = slice(3 * nb + 3 * idx_b, 3 * nb + 3 * idx_b + 3)

    t_fwd_end = max(float(np.max(epochs_jwst)) * P_B_NOM + 5.0, 5.0)
    rv_rel = rv_times_bjd - t_anchor
    t_bwd_end = min(float(np.min(rv_rel)) - 5.0, -5.0)

    if method == "VODE" and (not check_transits):
        ig_f = ode(nbody_gen_rhs).set_integrator("vode", method="adams", order=12, rtol=rtol, atol=atol, nsteps=140000)
        ig_f.set_initial_value(y0, 0.0).set_f_params(masses)
        t_j = np.empty(len(epochs_jwst), dtype=float)
        b_j = np.empty(len(epochs_jwst), dtype=float)
        d_j = np.empty(len(epochs_jwst), dtype=float)
        for i, ep in enumerate(epochs_jwst):
            t_nom = float(ep) * P_B_NOM
            if t_nom > ig_f.t + 1e-12:
                ig_f.integrate(t_nom)
                if not ig_f.successful():
                    return NBodyEvalResult(False, t_j, b_j, d_j, float("nan"), np.array([]), fail_reason="vode_fwd_abort")
            t_cur = float(ig_f.t)
            st = ig_f.y.copy()
            ok_ep = False
            for _ in range(10):
                acc = np.asarray(nbody_gen_rhs(t_cur, st, masses), dtype=float)
                dr = st[rb_sl] - st[0:3]
                dv = st[vb_sl] - st[3 * nb : 3 * nb + 3]
                da = acc[vb_sl] - acc[3 * nb : 3 * nb + 3]
                g = dr[1] * dv[1] + dr[2] * dv[2]
                gp = dv[1] * dv[1] + dv[2] * dv[2] + dr[1] * da[1] + dr[2] * da[2]
                if gp <= 0.0 or not math.isfinite(gp):
                    break
                dt = -g / gp
                if abs(dt) > 2.0:
                    dt = math.copysign(2.0, dt)
                n_sub = max(1, int(math.ceil(abs(dt) / 0.02)))
                h_sub = dt / n_sub
                for _s in range(n_sub):
                    st = rk4_step(t_cur, st, h_sub, masses)
                    t_cur += h_sub
                if abs(dt) < 1e-10:
                    ok_ep = True
                    break
            dr = st[rb_sl] - st[0:3]
            dv = st[vb_sl] - st[3 * nb : 3 * nb + 3]
            if (not ok_ep) or dr[0] <= 0.0:
                return NBodyEvalResult(False, t_j, b_j, d_j, float("nan"), np.array([]))
            t_j[i] = t_anchor + t_cur
            b = math.hypot(dr[1], dr[2]) / R_STAR_AU
            b_j[i] = b
            chord = (1.0 + RP_RS) ** 2 - b * b
            if chord <= 0.0:
                return NBodyEvalResult(False, t_j, b_j, d_j, float("nan"), np.array([]))
            d_j[i] = (2.0 * R_STAR_AU * math.sqrt(chord) / math.hypot(dv[1], dv[2])) * 1440.0

        rv_u_asc, inv_rv = np.unique(rv_rel, return_inverse=True)
        rv_u_desc = rv_u_asc[::-1]
        ok_rv, y_rv = integrate_vode_samples(y0, masses, rv_u_desc, rtol=rtol, atol=atol)
        if not ok_rv:
            return NBodyEvalResult(False, t_j, b_j, d_j, float("nan"), np.array([]))
        rv_mod = (-y_rv[3 * nb, :] * AU_D_TO_MS)[::-1][inv_rv]
        return NBodyEvalResult(True, t_j, b_j, d_j, float("nan"), rv_mod)

    sol_fwd = _guarded_solve_ivp(nbody_gen_rhs, (0.0, t_fwd_end), y0, masses, rtol=rtol, atol=atol, max_rhs_evals=400000, dense_output=True)
    sol_zero = _guarded_solve_ivp(nbody_gen_rhs, (0.0, -0.5), y0, masses, rtol=rtol, atol=atol, max_rhs_evals=20000, dense_output=True)
    rv_u_asc, inv_rv = np.unique(rv_rel, return_inverse=True)
    rv_u_desc = rv_u_asc[::-1]
    sol_bwd = _guarded_solve_ivp(nbody_gen_rhs, (0.0, t_bwd_end), y0, masses, rtol=rtol, atol=atol, max_rhs_evals=800000, t_eval=rv_u_desc, dense_output=False)
    if not (sol_fwd.success and sol_zero.success and sol_bwd.success):
        why4 = "4body_fwd_abort" if not sol_fwd.success else ("4body_zero_abort" if not sol_zero.success else "4body_bwd_abort")
        return NBodyEvalResult(False, np.array([]), np.array([]), np.array([]), float("nan"), np.array([]), fail_reason=why4)

    t_j = np.empty(len(epochs_jwst), dtype=float)
    b_j = np.empty(len(epochs_jwst), dtype=float)
    d_j = np.empty(len(epochs_jwst), dtype=float)
    for i, ep in enumerate(epochs_jwst):
        t = float(ep) * P_B_NOM
        ok_ep = False
        for _ in range(10):
            st = sol_fwd.sol(t) if t >= 0.0 else sol_zero.sol(t)
            acc = np.asarray(nbody_gen_rhs(t, st, masses), dtype=float)
            dr = st[rb_sl] - st[0:3]
            dv = st[vb_sl] - st[3 * nb : 3 * nb + 3]
            da = acc[vb_sl] - acc[3 * nb : 3 * nb + 3]
            g = dr[1] * dv[1] + dr[2] * dv[2]
            gp = dv[1] * dv[1] + dv[2] * dv[2] + dr[1] * da[1] + dr[2] * da[2]
            if gp <= 0.0 or not math.isfinite(gp):
                break
            dt = -g / gp
            if abs(dt) > 5.0:
                dt = math.copysign(5.0, dt)
            t += dt
            if abs(dt) < 1e-11:
                ok_ep = True
                break
        st = sol_fwd.sol(t) if t >= 0.0 else sol_zero.sol(t)
        dr = st[rb_sl] - st[0:3]
        dv = st[vb_sl] - st[3 * nb : 3 * nb + 3]
        if (not ok_ep) or dr[0] <= 0.0:
            return NBodyEvalResult(False, t_j, b_j, d_j, float("nan"), np.array([]), fail_reason="4body_b_transit_fail")
        t_j[i] = t_anchor + t
        b = math.hypot(dr[1], dr[2]) / R_STAR_AU
        b_j[i] = b
        chord = (1.0 + RP_RS) ** 2 - b * b
        if chord <= 0.0:
            return NBodyEvalResult(False, t_j, b_j, d_j, float("nan"), np.array([]), fail_reason="4body_b_non_transiting_chord")
        d_j[i] = (2.0 * R_STAR_AU * math.sqrt(chord) / math.hypot(dv[1], dv[2])) * 1440.0

    min_bc, nc = float("nan"), 0
    min_bd, nd = float("nan"), 0
    if check_transits:
        t_span_j = float(np.max(epochs_jwst)) * P_B_NOM
        min_bc, nc = _measure_front_conjunctions(sol_fwd, masses, idx_c, float(params["P_p"]), t_span_j)
        min_bd, nd = _measure_front_conjunctions(sol_fwd, masses, idx_d, float(params["P_d"]), t_span_j)

    rv_mod = ((-sol_bwd.y[3 * nb, :] * AU_D_TO_MS)[::-1])[inv_rv]
    return NBodyEvalResult(
        True, t_j, b_j, d_j, min_bc, rv_mod,
        n_front_minima_p=nc, min_b_imp_extra=min_bd, n_front_minima_extra=nd,
    )


def score_rv_residuals(
    rv_times_bjd: np.ndarray,
    rv_y: np.ndarray,
    rv_e: np.ndarray,
    rv_inst: np.ndarray,
    rv_mod: np.ndarray,
    jit_harps: float = 3.0,
    jit_carm: float = 3.5,
    mode: str = "shared_rot",
    optimize_jitter: bool = False,
) -> dict[str, float]:
    """Profile instrumental offsets & 39.63 d rotation; optionally maximize exact Gaussian log-likelihood over RV jitters."""
    dt = rv_times_bjd - T0_ANCHOR_REF
    c_rot = np.cos(2.0 * math.pi * dt / P_ROT)
    s_rot = np.sin(2.0 * math.pi * dt / P_ROT)
    is_h = (rv_inst == 0).astype(float)
    is_c = (rv_inst == 1).astype(float)
    if mode == "shared_rot":
        X = np.column_stack([is_h, is_c, c_rot, s_rot])
    elif mode == "separate_rot":
        X = np.column_stack([is_h, is_c, is_h * c_rot, is_h * s_rot, is_c * c_rot, is_c * s_rot])
    elif mode == "no_rot":
        X = np.column_stack([is_h, is_c])
    else:
        raise ValueError(f"Unknown RV activity mode: {mode}")

    res_raw = rv_y - rv_mod

    def eval_at_jit(jh: float, jc: float) -> tuple[float, float, np.ndarray]:
        sig = np.sqrt(rv_e ** 2 + np.where(rv_inst == 0, jh, jc) ** 2)
        beta = np.linalg.lstsq(X / sig[:, None], res_raw / sig, rcond=None)[0]
        r = res_raw - X @ beta
        chi2 = float(np.sum((r / sig) ** 2))
        lnl = -0.5 * float(np.sum((r / sig) ** 2 + np.log(2.0 * math.pi * sig * sig)))
        return chi2, lnl, beta

    chi2_fix, lnl_fix, beta_fix = eval_at_jit(jit_harps, jit_carm)
    out = {
        "chi2_rv_fixed_jit": chi2_fix,
        "lnl_rv_fixed_jit": lnl_fix,
        "gamma_harps_fixed": float(beta_fix[0]),
        "gamma_carm_fixed": float(beta_fix[1]),
        "k_rot_fixed": float(math.hypot(beta_fix[2], beta_fix[3])) if mode == "shared_rot" else 0.0,
    }
    if optimize_jitter:
        res_opt = minimize(
            lambda z: -eval_at_jit(math.exp(float(np.clip(z[0], -3.0, 2.7))), math.exp(float(np.clip(z[1], -3.0, 2.7))))[1],
            x0=np.array([math.log(max(jit_harps, 0.5)), math.log(max(jit_carm, 0.5))]),
            method="Nelder-Mead",
            options={"xatol": 1e-4, "fatol": 1e-5, "maxiter": 300},
        )
        jh_opt = float(np.clip(math.exp(res_opt.x[0]), 0.05, 15.0))
        jc_opt = float(np.clip(math.exp(res_opt.x[1]), 0.05, 15.0))
        chi2_free, lnl_free, beta_free = eval_at_jit(jh_opt, jc_opt)
        out.update({
            "jit_harps_opt": jh_opt,
            "jit_carm_opt": jc_opt,
            "chi2_rv_free_jit": chi2_free,
            "lnl_rv_free_jit": lnl_free,
            "gamma_harps_free": float(beta_free[0]),
            "gamma_carm_free": float(beta_free[1]),
        })
    return out


def fit_independent_phase_controls(
    epochs: np.ndarray,
    t0_bjd: np.ndarray,
    err_s: np.ndarray,
    t14_obs_g: np.ndarray,
    t14_err_g: np.ndarray,
    rv_t: np.ndarray,
    rv_y: np.ndarray,
    rv_e: np.ndarray,
    rv_inst: np.ndarray,
    f_radica: float,
    f_rival: float,
    p_c_radica: float = 9.2072,
) -> list[dict]:
    """Exact Astra §6.6 independent-phase RV+TTV causal attribution diagnostic controls on N=178.

    Tests whether the joint data demand gravitational phase locking between the 9.21 d RV
    and JWST TTV signals, using identical Gaussian units (s, m/s, min) and normalization.
    """
    e = np.asarray(epochs, dtype=float)
    y_s = (np.asarray(t0_bjd, dtype=float) - T0_ANCHOR_REF - e * P_B_NOM) * 86400.0
    s = np.asarray(err_s, dtype=float)
    n_tot = len(e) + len(rv_t) + len(t14_obs_g)
    ln_n = math.log(n_tot)

    # Constant T14 Gaussian likelihood (1 param)
    w_t14 = 1.0 / (t14_err_g ** 2)
    t14_mu = float(np.sum(w_t14 * t14_obs_g) / np.sum(w_t14))
    chi2_t14 = float(np.sum(((t14_obs_g - t14_mu) / t14_err_g) ** 2))
    lnl_t14 = -0.5 * float(np.sum(((t14_obs_g - t14_mu) / t14_err_g) ** 2 + np.log(2.0 * math.pi * (t14_err_g ** 2))))

    dt_rv = rv_t - T0_ANCHOR_REF
    is_h = (rv_inst == 0).astype(float)
    is_c = (rv_inst == 1).astype(float)
    ph_b = 2.0 * math.pi * dt_rv / P_B_NOM
    ph_r = 2.0 * math.pi * dt_rv / P_ROT
    X_rv_base = np.column_stack([is_h, is_c, np.cos(ph_b), np.sin(ph_b), np.cos(ph_r), np.sin(ph_r)])

    def fit_rv_circ_c(p_c: float) -> tuple[float, float, float, float]:
        ph_c = 2.0 * math.pi * dt_rv / float(p_c)
        X = np.column_stack([X_rv_base, np.cos(ph_c), np.sin(ph_c)])
        def ev(jh: float, jc: float) -> tuple[float, float]:
            sig = np.sqrt(rv_e ** 2 + np.where(rv_inst == 0, jh, jc) ** 2)
            beta = np.linalg.lstsq(X / sig[:, None], rv_y / sig, rcond=None)[0]
            r = rv_y - X @ beta
            return float(np.sum((r / sig) ** 2)), -0.5 * float(np.sum((r / sig) ** 2 + np.log(2.0 * math.pi * sig * sig)))
        chi2_fix, _ = ev(3.0, 3.5)
        res = minimize(
            lambda z: -ev(math.exp(float(np.clip(z[0], -3.0, 2.7))), math.exp(float(np.clip(z[1], -3.0, 2.7))))[1],
            x0=np.array([math.log(1.2), math.log(2.5)]),
            method="Nelder-Mead",
            options={"xatol": 1e-4, "fatol": 1e-5, "maxiter": 300},
        )
        jh = float(np.clip(math.exp(res.x[0]), 0.05, 15.0))
        jc = float(np.clip(math.exp(res.x[1]), 0.05, 15.0))
        _, lnl_free = ev(jh, jc)
        return chi2_fix, lnl_free, jh, jc

    def fit_ttv_sine(fq: float) -> tuple[float, float]:
        ph = 2.0 * math.pi * float(fq) * e
        X = np.column_stack([np.ones(len(e)), e, np.cos(ph), np.sin(ph)])
        b = np.linalg.lstsq(X / s[:, None], y_s / s, rcond=None)[0]
        r = y_s - X @ b
        c2 = float(np.sum((r / s) ** 2))
        lnl = -0.5 * float(np.sum((r / s) ** 2 + np.log(2.0 * math.pi * s * s)))
        return c2, lnl

    def fit_ttv_jitter() -> tuple[float, float, float]:
        X = np.column_stack([np.ones(len(e)), e])
        def nll(ls: np.ndarray) -> float:
            sj = math.exp(float(np.clip(ls[0], -4.0, 6.0)))
            sv = np.sqrt(s * s + sj * sj)
            b = np.linalg.lstsq(X / sv[:, None], y_s / sv, rcond=None)[0]
            r = y_s - X @ b
            return 0.5 * float(np.sum((r / sv) ** 2 + np.log(2.0 * math.pi * sv * sv)))
        res = minimize(nll, x0=np.array([math.log(35.0)]), method="Nelder-Mead", options={"xatol": 1e-5, "fatol": 1e-6})
        sj = math.exp(float(res.x[0]))
        sv = np.sqrt(s * s + sj * sj)
        b = np.linalg.lstsq(X / sv[:, None], y_s / sv, rcond=None)[0]
        c2_j = float(np.sum(((y_s - X @ b) / sv) ** 2))
        return c2_j, -float(res.fun), sj

    chi2_rv_rad, lnl_rv_rad, jh_rad, jc_rad = fit_rv_circ_c(p_c_radica)
    c2_jit, lnl_jit, sig_ttv_jit = fit_ttv_jitter()
    c2_rad, lnl_rad = fit_ttv_sine(f_radica)
    c2_riv, lnl_riv = fit_ttv_sine(f_rival)

    # C4: Fit one shared P_c in [9.18, 9.235], f = 4 - P_B_NOM / P_c, independent phase/amplitude (k=16)
    p_scan = np.linspace(9.185, 9.230, 91)
    best_c4 = (-1e18, 9.21)
    for pc in p_scan:
        fq = 4.0 - P_B_NOM / float(pc)
        _, l_rv, _, _ = fit_rv_circ_c(float(pc))
        _, l_tt = fit_ttv_sine(fq)
        if l_rv + l_tt > best_c4[0]:
            best_c4 = (l_rv + l_tt, float(pc))
    res_c4 = minimize_scalar(
        lambda pc: -(fit_rv_circ_c(float(pc))[1] + fit_ttv_sine(4.0 - P_B_NOM / float(pc))[1]),
        bounds=(best_c4[1] - 0.002, best_c4[1] + 0.002),
        method="bounded",
        options={"xatol": 1e-6},
    )
    pc_c4 = float(res_c4.x)
    f_c4 = 4.0 - P_B_NOM / pc_c4
    c2_rv_c4, lnl_rv_c4, jh_c4, jc_c4 = fit_rv_circ_c(pc_c4)
    c2_tt_c4, lnl_tt_c4 = fit_ttv_sine(f_c4)

    # C5: Fit P_c in RV and f in TTV independently (k=17)
    res_rv5 = minimize_scalar(
        lambda pc: -fit_rv_circ_c(float(pc))[1],
        bounds=(9.190, 9.225),
        method="bounded",
        options={"xatol": 1e-6},
    )
    pc_c5 = float(res_rv5.x)
    c2_rv_c5, lnl_rv_c5, jh_c5, jc_c5 = fit_rv_circ_c(pc_c5)
    # Find fine best TTV frequency near global peak
    f_scan = np.linspace(0.415, 0.435, 201)
    best_f5 = max(f_scan, key=lambda fq: fit_ttv_sine(float(fq))[1])
    res_f5 = minimize_scalar(
        lambda fq: -fit_ttv_sine(float(fq))[1],
        bounds=(float(best_f5) - 0.001, float(best_f5) + 0.001),
        method="bounded",
        options={"xatol": 1e-7},
    )
    f_c5 = float(res_f5.x)
    c2_tt_c5, lnl_tt_c5 = fit_ttv_sine(f_c5)

    def make_row(cid: str, label: str, k: int, pc: float, fq: float | None, c2_j: float, c2_rv: float, lnl: float, jh: float, jc: float, note: str) -> dict:
        return {
            "control_id": cid,
            "label": label,
            "k_params_total": int(k),
            "P_c_d": float(pc),
            "f_ttv_cyc_orb": float(fq) if fq is not None else float("nan"),
            "chi2_jwst": float(c2_j),
            "chi2_rv_fixed": float(c2_rv),
            "chi2_t14": float(chi2_t14),
            "jit_harps_opt": float(jh),
            "jit_carm_opt": float(jc),
            "lnl_joint_free_jit": float(lnl),
            "aic_free_jit": float(-2.0 * lnl + 2.0 * k),
            "bic_free_jit": float(-2.0 * lnl + k * ln_n),
            "note": note,
        }

    return [
        make_row("C1_fixed_9p2072_RV_plus_timing_jitter", "C1: Fixed 9.2072 d RV + timing jitter", 14, p_c_radica, None, c2_jit, chi2_rv_rad, lnl_jit + lnl_rv_rad + lnl_t14, jh_rad, jc_rad, f"sigma_TTV={sig_ttv_jit:.2f}s (chi2_jwst includes jitter)"),
        make_row("C2_fixed_9p2072_RV_plus_Radica_indep_phase", "C2: Fixed 9.2072 d RV + Radica TTV (indep phase)", 15, p_c_radica, f_radica, c2_rad, chi2_rv_rad, lnl_rad + lnl_rv_rad + lnl_t14, jh_rad, jc_rad, "Fixed prior period; RV & TTV amplitudes/phases uncoupled"),
        make_row("C3_fixed_9p2072_RV_plus_rival_indep_phase", "C3: Fixed 9.2072 d RV + rival TTV (indep phase)", 15, p_c_radica, f_rival, c2_riv, chi2_rv_rad, lnl_riv + lnl_rv_rad + lnl_t14, jh_rad, jc_rad, f"Secondary peak f={f_rival:.6f} selected in-sample"),
        make_row("C4_fit_one_Pc_indep_phase", "C4: Fitted common P_c, uncoupled RV+TTV phase", 16, pc_c4, f_c4, c2_tt_c4, c2_rv_c4, lnl_tt_c4 + lnl_rv_c4 + lnl_t14, jh_c4, jc_c4, "Same k=16 as 3D H1; tests dynamical phase-locking directly"),
        make_row("C5_fit_Pc_and_f_indep", "C5: Free RV P_c + free TTV f (indep phase)", 17, pc_c5, f_c5, c2_tt_c5, c2_rv_c5, lnl_tt_c5 + lnl_rv_c5 + lnl_t14, jh_c5, jc_c5, "Uncoupled RV period and TTV frequency"),
    ]


def compute_rank_split_rhat_ess(chains: list[np.ndarray]) -> dict[str, float]:
    """Vehtari et al. (2021) rank-normalized split-Rhat (max of bulk & folded) and bulk ESS."""
    # Split every chain in half (drop odd tail if needed)
    halves = []
    for ch in chains:
        a = np.asarray(ch, dtype=float)
        h = len(a) // 2
        if h < 4:
            continue
        halves.append(a[:h])
        halves.append(a[h : 2 * h])
    if len(halves) < 4:
        return {"split_rhat_rank": float("nan"), "ess_bulk": float("nan")}

    arr = np.vstack(halves)  # (M, N)
    M, N = arr.shape

    def _split_rhat_from_z(z: np.ndarray) -> tuple[float, float]:
        means = np.mean(z, axis=1)
        vars_ = np.var(z, axis=1, ddof=1)
        W = float(np.mean(vars_))
        B = float(N * np.var(means, ddof=1))
        var_hat = ((N - 1.0) / N) * W + (1.0 / N) * B
        rhat = math.sqrt(var_hat / max(W, 1e-18)) if W > 0.0 else 1.0
        # Exact Vehtari et al. (2021) / ArviZ Geyer initial monotone sequence (IMS) bulk ESS
        nfft = 1 << (2 * N - 1).bit_length()
        zc = z - means[:, None]
        fz = np.fft.rfft(zc, n=nfft, axis=1)
        acov = np.fft.irfft(fz * np.conj(fz), n=nfft, axis=1)[:, :N] / float(N)
        mean_acov = np.mean(acov, axis=0)
        rho_hat = 1.0 - (W - mean_acov) / max(var_hat, 1e-18)
        rho_hat[0] = 1.0
        P: list[float] = [1.0 + float(rho_hat[1])] if N > 1 else [1.0]
        lag = 2
        while lag <= N - 5:
            pair_sum = float(rho_hat[lag] + rho_hat[lag + 1])
            if pair_sum <= 0.0:
                break
            P.append(pair_sum)
            lag += 2
        for idx_p in range(1, len(P)):
            if P[idx_p] > P[idx_p - 1]:
                P[idx_p] = P[idx_p - 1]
        tau = -1.0 + 2.0 * float(sum(P))
        if lag < N and rho_hat[lag] > 0.0:
            tau += float(rho_hat[lag])
        tau = max(tau, 1.0 / max(math.log10(M * N), 1.0))
        ess = (M * N) / tau
        return float(rhat), float(ess)

    def _rank_norm(x: np.ndarray) -> np.ndarray:
        flat = x.reshape(-1)
        order = np.argsort(flat, kind="mergesort")
        ranks = np.empty_like(flat)
        ranks[order] = np.arange(1, len(flat) + 1, dtype=float)
        # Handle ties via average rank
        u_vals, inv, cnts = np.unique(flat, return_inverse=True, return_counts=True)
        if np.any(cnts > 1):
            # Average ranks for identical values (e.g., Metropolis rejections)
            avg_r = np.zeros(len(u_vals), dtype=float)
            for idx_u in range(len(u_vals)):
                avg_r[idx_u] = float(np.mean(ranks[inv == idx_u]))
            ranks = avg_r[inv]
        u = (ranks - 0.375) / (len(flat) + 0.25)
        return norm.ppf(np.clip(u, 1e-9, 1.0 - 1e-9)).reshape(x.shape)

    z_bulk = _rank_norm(arr)
    rhat_bulk, ess_bulk = _split_rhat_from_z(z_bulk)
    z_tail = _rank_norm(np.abs(arr - float(np.median(arr))))
    rhat_tail, _ = _split_rhat_from_z(z_tail)
    return {
        "split_rhat_rank": float(max(rhat_bulk, rhat_tail)),
        "split_rhat_bulk": float(rhat_bulk),
        "split_rhat_tail": float(rhat_tail),
        "ess_bulk": float(ess_bulk),
    }


def verify_stability(
    params: dict[str, float],
    n_b_orbits: int = 10000,
    rtol: float = 1e-10,
    atol: float = 1e-12,
    method: str = "VODE",
) -> dict[str, float]:
    """Integrate 3D state forward for n_b_orbits (~902 yr for 10,000 orbits) and check energy & Hill separation."""
    y0, masses, idx_b, idx_p = init_3body_jacobi(
        float(params["P_p"]), float(params["M_p_me"]), float(params["e_p"]),
        float(params["w_p"]), float(params["M_p"]), math.radians(float(params.get("tilt_p_deg", 4.0))),
        float(params["P_b"]), float(params["e_b"]), float(params["w_b"]),
        math.radians(float(params.get("tilt_b_deg", 0.48))),
        node_p_rad=math.radians(float(params.get("node_p_deg", 0.0))),
        M_b_me=float(params.get("M_b_me", M_B_ME)),
    )
    a1 = (G_AU * (masses[0] + masses[1]) * (min(float(params["P_p"]), float(params["P_b"])) / (2.0 * math.pi)) ** 2) ** (1.0 / 3.0)
    a2 = (G_AU * (masses[0] + masses[1] + masses[2]) * (max(float(params["P_p"]), float(params["P_b"])) / (2.0 * math.pi)) ** 2) ** (1.0 / 3.0)
    r_hill = mutual_hill_radius_au(masses, a1, a2)
    e0 = total_energy(y0, masses)

    t_end = float(n_b_orbits) * P_B_NOM
    min_sep_au = 1e9
    max_rel_dE = 0.0
    max_r1 = 0.0
    max_r2 = 0.0
    survived = True

    if method == "VODE":
        ig = ode(nbody3_rhs).set_integrator("vode", method="adams", order=12, rtol=rtol, atol=atol, nsteps=500000)
        ig.set_initial_value(y0, 0.0).set_f_params(masses)
        t_grid = np.arange(2.0, t_end + 0.1, 2.0)
        for idx_s, tv in enumerate(t_grid):
            ig.integrate(float(tv))
            if not ig.successful():
                survived = False
                break
            y = ig.y
            r0, r1, r2 = y[0:3], y[3:6], y[6:9]
            sep12 = float(np.linalg.norm(r2 - r1))
            if sep12 < min_sep_au:
                min_sep_au = sep12
            d1 = float(np.linalg.norm(r1 - r0))
            d2 = float(np.linalg.norm(r2 - r0))
            if d1 > max_r1:
                max_r1 = d1
            if d2 > max_r2:
                max_r2 = d2
            if idx_s % 500 == 0 or idx_s == len(t_grid) - 1:
                e_c = total_energy(y, masses)
                de = abs((e_c - e0) / e0)
                if de > max_rel_dE:
                    max_rel_dE = de
            if min_sep_au < 3.0 * r_hill or max_r2 > 1.0:
                survived = False
                break
    else:
        y_curr = y0.copy()
        chunk_days = 1000.0 * P_B_NOM
        t_curr = 0.0
        while t_curr < t_end - 1e-6:
            t_next = min(t_curr + chunk_days, t_end)
            t_eval = np.linspace(t_curr, t_next, int((t_next - t_curr) / 2.0) + 1)
            sol = solve_ivp(nbody3_rhs, (t_curr, t_next), y_curr, args=(masses,), method="DOP853", rtol=rtol, atol=atol, t_eval=t_eval)
            if not sol.success:
                survived = False
                break
            r0 = sol.y[0:3, :]
            r1 = sol.y[3:6, :]
            r2 = sol.y[6:9, :]
            sep12 = np.linalg.norm(r2 - r1, axis=0)
            min_sep_au = min(min_sep_au, float(np.min(sep12)))
            max_r1 = max(max_r1, float(np.max(np.linalg.norm(r1 - r0, axis=0))))
            max_r2 = max(max_r2, float(np.max(np.linalg.norm(r2 - r0, axis=0))))
            y_curr = sol.y[:, -1].copy()
            e_end = total_energy(y_curr, masses)
            max_rel_dE = max(max_rel_dE, abs((e_end - e0) / e0))
            if min_sep_au < 3.0 * r_hill or max_r2 > 1.0:
                survived = False
                break
            t_curr = t_next

    return {
        "survived": bool(survived),
        "method": str(method),
        "n_b_orbits": int(n_b_orbits),
        "duration_yr": float(t_end / 365.25),
        "mutual_hill_radius_au": float(r_hill),
        "init_sep_rh": float((a2 - a1) / r_hill),
        "min_sep_au": float(min_sep_au),
        "min_sep_rh": float(min_sep_au / r_hill),
        "max_rel_dE": float(max_rel_dE),
        "max_r1_au": float(max_r1),
        "max_r2_au": float(max_r2),
    }
