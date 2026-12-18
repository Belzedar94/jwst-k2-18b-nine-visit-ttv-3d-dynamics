"""Publication-grade 4-figure generator for K2-18 b Round 6 (p2_bundle_v6).

Includes all R2 §9.2 & R3 §8 fixes PLUS the two R4 §9 micro-polishes:
  - Fig 3b: Labels the fixed-jitter RV callout unambiguously as 'H5b at joint BIC minimum'
            instead of '3D best common-orbit RV fit'.
  - Fig 3c: Positions the amber 'Past context (Nov-Dec 2026)' box cleanly clear of the
            left spine and +3 min tick.
"""
from __future__ import annotations

import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.5,
    "axes.titlesize": 10.3,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.3,
    "xtick.labelsize": 8.4,
    "ytick.labelsize": 8.3,
    "legend.fontsize": 7.8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.22,
    "grid.linewidth": 0.6,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white",
    "savefig.dpi": 300,
    "svg.hashsalt": "k218b_p2_bundle_v6",
})

MODE_STYLE = {
    "G395H":    ("#0B7285", "o", "NIRSpec G395H (2.88-5.18 um)"),
    "G235H":    ("#D97706", "D", "NIRSpec G235H (1.70-3.07 um)"),
    "SOSS":     ("#475569", "s", "NIRISS SOSS Ord1 (0.87-2.77 um)"),
    "MIRI_LRS": ("#DC2626", "^", "MIRI LRS (5.0-11.8 um)"),
}


def save_png(fig: plt.Figure, out_path: Path) -> None:
    fig.savefig(
        out_path,
        dpi=300,
        bbox_inches="tight",
        pad_inches=0.14,
        pil_kwargs={"compress_level": 6},
        metadata={"Software": "Matplotlib/k218b_p2_bundle_v6"},
    )
    plt.close(fig)


def make_fig1(
    df_visits: pd.DataFrame,
    freq_res: dict,
    h1_curve_ep: np.ndarray,
    h1_curve_oc_min: np.ndarray,
    h1_q05_min: np.ndarray,
    h1_q95_min: np.ndarray,
    e21_e22_lcs: dict,
    out_path: Path,
) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(17.0, 5.6))
    fig.subplots_adjust(wspace=0.28, top=0.77)

    # Panel (a): 9-visit JWST O-C + conditional 3-mode 90% range + recovered BIC leader H5b
    ax = axes[0]
    ax.axhline(0.0, color="#94A3B8", ls="--", lw=1.0, zorder=1, label="Linear ephemeris")
    ax.fill_between(
        h1_curve_ep, h1_q05_min, h1_q95_min,
        color="#0EA5E9", alpha=0.20, zorder=2, label="Conditional 3-mode 90% (40/mode)",
    )
    ax.plot(h1_curve_ep, h1_curve_oc_min, color="#0369A1", lw=1.6, zorder=3, label="3D BIC leader (H5b, b-circ)")

    for mode, (col, mk, lbl) in MODE_STYLE.items():
        sub = df_visits[df_visits["mode"] == mode]
        if len(sub) == 0:
            continue
        ax.errorbar(
            sub["ep"], sub["ttv_min"], yerr=sub["err_s"] / 60.0,
            fmt=mk, color=col, ms=6.5, elinewidth=1.4, capsize=2.8,
            markeredgecolor="white", markeredgewidth=0.6, zorder=5, label=lbl,
        )

    r21 = df_visits[df_visits["ep"] == 21].iloc[0]
    r22 = df_visits[df_visits["ep"] == 22].iloc[0]
    jump_s = (r22["ttv_min"] - r21["ttv_min"]) * 60.0
    jump_e = math.hypot(r21["err_s"], r22["err_s"])
    ax.annotate(
        f"E21 -> E22 step:\n+{jump_s:.1f} +/- {jump_e:.1f} s\n(1 orbit)",
        xy=(22.2, float(r22["ttv_min"])), xytext=(24.2, 1.05),
        fontsize=7.7, fontweight="bold", color="#9A3412",
        bbox=dict(boxstyle="round,pad=0.25", fc="#FFF7ED", ec="#F97316", lw=0.8),
        arrowprops=dict(arrowstyle="->", color="#EA580C", lw=1.0, connectionstyle="arc3,rad=-0.15"),
        zorder=6,
    )
    r26 = df_visits[df_visits["ep"] == 26].iloc[0]
    r32 = df_visits[df_visits["ep"] == 32].iloc[0]
    ax.annotate(
        "E26 (005)\nExo-Spectra v2",
        xy=(26.0, float(r26["ttv_min"]) - 0.14), xytext=(21.4, -1.58),
        fontsize=7.1, color="#334155", ha="center",
        arrowprops=dict(arrowstyle="->", color="#64748B", lw=0.8),
    )
    ax.annotate(
        "E32 (006)\nPublic 10 Dec 2026",
        xy=(32.0, float(r32["ttv_min"]) - 0.14), xytext=(30.5, -1.42),
        fontsize=7.1, color="#0F766E", ha="center", fontweight="bold",
        arrowprops=dict(arrowstyle="->", color="#0F766E", lw=0.8),
    )
    ax.set_xlim(-2.0, 34.5)
    ax.set_ylim(-1.78, 1.82)
    ax.set_xlabel("JWST Transit Epoch E (since 2023-01-20)")
    ax.set_ylabel("Timing Residual O - C (min)")
    ax.set_title("(a) 9-Visit JWST Timing Series & 3D 9.21 d Modes", pad=54)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2, frameon=False, fontsize=7.0, columnspacing=0.8, handletextpad=0.4)

    # Panel (b): E21 & E22 BOTH detectors + Common-wavelength 2.89-3.06 um
    ax = axes[1]
    t_lin_21 = e21_e22_lcs["t_lin_21"]
    t_lin_22 = e21_e22_lcs["t_lin_22"]
    offsets = [
        ("E21_NRS1", t_lin_21, 0.0000, "#0B7285", "E21 G395H NRS1"),
        ("E22_NRS1", t_lin_22, 0.0000, "#D97706", "E22 G235H NRS1"),
        ("E21_NRS2", t_lin_21, -0.0042, "#0E7490", "E21 G395H NRS2 (-4200 ppm)"),
        ("E22_NRS2", t_lin_22, -0.0042, "#B45309", "E22 G235H NRS2 (-4200 ppm)"),
        ("E21_CW",   t_lin_21, -0.0084, "#0F766E", "E21 2.89-3.06 um (-8400 ppm)"),
        ("E22_CW",   t_lin_22, -0.0084, "#C2410C", "E22 2.89-3.06 um (-8400 ppm)"),
    ]
    for key, tlin, off, col, lbl in offsets:
        d = e21_e22_lcs[key]
        dt_m = (d["t"] - tlin) * 1440.0
        m = np.abs(dt_m) <= 115.0
        ax.plot(dt_m[m], (d["f_corr"][m] - 1.0) * 1e3 + off * 1e3, ".", color=col, ms=2.6, alpha=0.55)
        ax.plot(dt_m[m], (d["model"][m] - 1.0) * 1e3 + off * 1e3, "-", color=col, lw=1.35, label=lbl)

    ax.axvline(0.0, color="#64748B", ls=":", lw=0.9)
    cw_jump = e21_e22_lcs["cw_jump_gp_s"]
    cw_err = e21_e22_lcs["cw_jump_gp_err_s"]
    sg_jump = e21_e22_lcs["shared_geom_lam05_step_s"]
    sg_err = e21_e22_lcs["shared_geom_lam05_err_s"]
    ax.text(
        0.03, 0.04,
        f"Common 2.89-3.06 um GP: +{cw_jump:.1f} +/- {cw_err:.1f} s\n"
        f"4-stream shared-geom (lam=0.5): +{sg_jump:.1f} +/- {sg_err:.1f} s",
        transform=ax.transAxes, fontsize=7.2, color="#7C2D12", fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.25", fc="#FFFBEB", ec="#D97706", lw=0.8),
    )
    ax.set_xlim(-115, 115)
    ax.set_ylim(-14.0, 1.4)
    ax.set_xlabel("Time from Linear Ephemeris (min)")
    ax.set_ylabel("Relative Flux - 1 (ppt, vertically offset)")
    ax.set_title("(b) E21 vs E22: Both Detectors & Shared 2.89-3.06 um", pad=54)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2, frameon=False, fontsize=7.0, columnspacing=0.7, handletextpad=0.4)

    # Panel (c): Frequency scan with ALL THREE search FAR rates displayed!
    ax = axes[2]
    fg = freq_res["f_grid"]
    r2g = freq_res["r2_grid"] * 100.0
    ax.plot(fg, r2g, color="#1E293B", lw=1.3, label="Weighted R^2(f) scan (1999 pts)")
    f_rad = freq_res["freq_fixed"]
    f_riv = freq_res["rival_freq"]
    f_8997 = 1.0 - ((32.9399825 / 8.997) % 1.0)
    f_8962 = 1.0 - ((32.9399825 / 8.962) % 1.0)
    ax.axvline(f_rad, color="#0284C7", lw=1.8, ls="-", label=f"Radica+22 prior ({f_rad:.4f})")
    ax.axvline(f_riv, color="#9333EA", lw=1.2, ls="--", label=f"Secondary peak ({f_riv:.5f})")
    ax.axvline(f_8997, color="#DC2626", lw=1.1, ls=":", label=f"Cloutier+19 8.997 d ({f_8997:.3f})")
    ax.axvline(f_8962, color="#EA580C", lw=1.1, ls="-.", label=f"Cloutier+17 8.962 d ({f_8962:.3f})")

    far_g = freq_res["far_freq_search"]["prop_gauss"]["far"] * 100.0
    far_e = freq_res["far_freq_search"]["equal_jitter"]["far"] * 100.0
    far_p = freq_res["far_freq_search"]["perm_resid"]["far"] * 100.0
    txt = (
        f"Fixed Radica prior:\n"
        f"  R^2 = {freq_res['r2_fixed_exact']*100:.2f}%\n"
        f"  Local 9! perm p = {freq_res['perm_exact_p']:.5f}\n"
        f"  Local nested-F p = {freq_res['p_nested_f_fixed']:.5f}\n"
        f"Blind 1999-grid FAR (10k):\n"
        f"  Gauss {far_g:.2f}% | Eq-jit {far_e:.2f}%\n"
        f"  Perm {far_p:.2f}%"
    )
    ax.text(
        0.03, 0.94, txt, transform=ax.transAxes, va="top", ha="left", fontsize=7.2,
        bbox=dict(boxstyle="round,pad=0.28", fc="#F8FAFC", ec="#94A3B8", lw=0.8),
    )
    ax.set_xlim(0.01, 0.50)
    ax.set_ylim(0, 105)
    ax.set_xlabel("Aliased Frequency (cycles / b-orbit)")
    ax.set_ylabel("Variance Explained R^2 (%)")
    ax.set_title("(c) Timing Frequency Spectrum & Local vs Search FAR", pad=54)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2, frameon=False, fontsize=6.9, columnspacing=0.7, handletextpad=0.4)

    save_png(fig, out_path)


def make_fig2(
    df_4band: pd.DataFrame,
    df_visits: pd.DataFrame,
    df_half: pd.DataFrame,
    stress_rows: list[dict],
    band_summary: dict,
    t14_summary: dict,
    out_path: Path,
) -> None:
    fig = plt.figure(figsize=(17.6, 5.8))
    gs = gridspec.GridSpec(1, 3, width_ratios=[1.05, 0.92, 1.18], wspace=0.46)
    ax0 = fig.add_subplot(gs[0, 0])
    ax1 = fig.add_subplot(gs[0, 1])
    ax2 = fig.add_subplot(gs[0, 2])
    fig.subplots_adjust(top=0.76)

    # Panel (a): 7-visit 4-band wavelength consistency with clean x-offsets so error bars NEVER overprint!
    ax = ax0
    ax.axvspan(2.89, 3.06, color="#FEF3C7", alpha=0.8, zorder=0, label="2.89-3.06 um overlap")
    ax.axhline(0.0, color="#94A3B8", ls="--", lw=0.9, zorder=1)
    vis_meta = {
        0:  ("#64748B", "o", "E0 (G395H)",  -0.060),
        15: ("#0E7490", "s", "E15 (G395H)", -0.030),
        21: ("#0284C7", "^", "E21 (G395H)",  0.000),
        26: ("#059669", "P", "E26 (G395H)", +0.030),
        32: ("#7C3AED", "X", "E32 (G395H)", +0.060),
        11: ("#B45309", "D", "E11 (G235H)", -0.025),
        22: ("#D97706", "v", "E22 (G235H)", +0.025),
    }
    for ep, (col, mk, lbl, dx) in vis_meta.items():
        sub = df_4band[df_4band["ep"] == ep].sort_values("wl_med_um")
        if len(sub) == 0:
            continue
        ax.errorbar(
            sub["wl_med_um"].to_numpy(dtype=float) + dx, sub["dt_vs_visit_s"], yerr=sub["err_s"],
            fmt=mk + "-", color=col, ms=5.0, lw=0.95, elinewidth=1.0, capsize=2.0, alpha=0.88, label=lbl,
        )
    wl_s = np.linspace(1.75, 3.00, 30)
    spot_curve = 14.0 * ((2.40 / wl_s) - 1.0)
    ax.plot(wl_s, spot_curve, color="#DC2626", ls=":", lw=1.6, label="Illustrative G235H spot trend")

    ax.text(
        0.97, 0.04,
        f"7 visits x 4 bands (21 dof, x-offset +/-0.06 um):\n"
        f"chi2 = {band_summary['chi2_21dof']:.1f}, p = {band_summary['p_21dof']:.2f}\n"
        f"(consistent within each grating)",
        transform=ax.transAxes, ha="right", va="bottom", fontsize=7.2,
        bbox=dict(boxstyle="round,pad=0.25", fc="#F8FAFC", ec="#94A3B8", lw=0.8),
    )
    ax.set_xlim(1.62, 5.20)
    ax.set_ylim(-56, 56)
    ax.set_xlabel("Band Median Wavelength (um, visit-offset for clarity)")
    ax.set_ylabel("Band Mid-Time Minus Visit Mean (s)")
    ax.set_title("(a) 7-Visit 4-Band Color Consistency (incl. E0 & E11)", pad=54)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=3, frameon=False, fontsize=6.6, columnspacing=0.5, handletextpad=0.3)

    # Panel (b): Measured Half-Transit Ingress vs Egress Co-Motion (explicitly noting shared conditioning!)
    ax = ax1
    lim = 1.65
    ax.plot([-lim, lim], [-lim, lim], color="#94A3B8", ls="--", lw=1.0, label="Pure timing shift (1:1)")
    for mode, (col, mk, _) in MODE_STYLE.items():
        sub = df_half[df_half["mode"] == mode]
        if len(sub) == 0:
            continue
        ax.errorbar(
            sub["oc_ing_min"], sub["oc_egr_min"],
            xerr=sub["err_ing_s"] / 60.0, yerr=sub["err_egr_s"] / 60.0,
            fmt=mk, color=col, ms=6.0, elinewidth=1.2, capsize=2.4,
            markeredgecolor="white", markeredgewidth=0.5, label=mode,
        )
    ax.text(
        0.03, 0.96,
        f"Shared detector, ephemeris & shape\n"
        f"Pearson r = +{t14_summary['ing_egr_r']:.3f}\n"
        f"  (LOO: {t14_summary['ing_egr_r_loo_min']:.3f} to {t14_summary['ing_egr_r_loo_max']:.3f})\n"
        f"G395H T14 = {t14_summary['g395_t14_mean_min']:.2f} min\n"
        f"  sample SD = {t14_summary['g395_t14_sd_sample_min']:.2f} min\n"
        f"  pop SD = {t14_summary['g395_t14_sd_pop_min']:.2f} min",
        transform=ax.transAxes, va="top", ha="left", fontsize=7.2,
        bbox=dict(boxstyle="round,pad=0.26", fc="#F8FAFC", ec="#94A3B8", lw=0.8),
    )
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_xlabel("Ingress-Only O - C (min)")
    ax.set_ylabel("Egress-Only O - C (min)")
    ax.set_title("(b) Ingress vs Egress Co-Motion (Measured Errors)", pad=54)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=3, frameon=False, fontsize=6.9, columnspacing=0.6)

    # Panel (c): Self-contained E21 -> E22 Robustness & Shared-Geometry Stress Matrix (wrapped short labels!)
    ax = ax2
    labels = [r["short_label"] for r in stress_rows]
    vals = np.array([r["jump_s"] for r in stress_rows], dtype=float)
    errs = np.array([r["err_s"] for r in stress_rows], dtype=float)
    y_pos = np.arange(len(labels))
    cols = []
    for r in stress_rows:
        lb = r["label"]
        if "Shared-geom" in lb:
            cols.append("#0F766E")
        elif "GP" in lb:
            cols.append("#0369A1")
        elif "2.89" in lb:
            cols.append("#D97706")
        else:
            cols.append("#475569")
    ax.barh(y_pos, vals, xerr=errs, color=cols, alpha=0.85, height=0.64, capsize=2.8, error_kw={"lw": 1.1, "ecolor": "#0F172A"})
    ax.axvline(vals[0], color="#0369A1", ls="--", lw=1.0, alpha=0.7)
    for yi, v, e in zip(y_pos, vals, errs):
        ax.text(v + e + 2.5, yi, f"+{v:.1f} +/- {e:.1f} s", va="center", ha="left", fontsize=7.2, color="#1E293B")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels, fontsize=7.3, linespacing=0.95)
    ax.set_ylim(len(labels) + 1.05, -0.65)
    ax.set_xlim(0, 232)
    ax.set_xlabel("E21 -> E22 Consecutive-Orbit Timing Step (s)")
    ax.set_title("(c) E21->E22 Sensitivity & Shared-Geometry Tests", pad=54)
    ax.text(
        0.50, 0.025,
        f"G395H-only (5 vis): chi2 = {t14_summary['g395_only_chi2']:.1f}/3  |  "
        f"4-mode: chi2 = {t14_summary['four_mode_chi2']:.1f}/4",
        transform=ax.transAxes, ha="center", va="bottom", fontsize=7.0,
        bbox=dict(boxstyle="round,pad=0.22", fc="#F0FDFA", ec="#0D9488", lw=0.8),
    )

    save_png(fig, out_path)


def make_fig3(
    df_bic_panel: pd.DataFrame,
    rv_scan: dict,
    df_pred: pd.DataFrame,
    rival_peak_freq: float,
    out_path: Path,
) -> None:
    fig = plt.figure(figsize=(17.4, 5.8))
    gs = gridspec.GridSpec(1, 3, width_ratios=[1.18, 0.94, 1.02], wspace=0.34)
    ax0 = fig.add_subplot(gs[0, 0])
    ax1 = fig.add_subplot(gs[0, 1])
    ax2 = fig.add_subplot(gs[0, 2])
    fig.subplots_adjust(top=0.77)

    # Panel (a): Comparable N=178 Delta BIC across 3D/4D dynamical models + C4 uncoupled-phase control + H6 jitter!
    ax = ax0
    disp = df_bic_panel.copy().reset_index(drop=True)
    y_pos = np.arange(len(disp))
    dbic = disp["delta_bic"].to_numpy(dtype=float)
    bics = disp["bic_free_jit"].to_numpy(dtype=float)
    cat_cols = {
        "favored_9p21": "#0284C7",
        "control":      "#D97706",
        "null":         "#64748B",
        "rival":        "#DC2626",
        "fourbody":     "#7C3AED",
    }
    colors = [cat_cols.get(str(c), "#475569") for c in disp["category"]]
    plot_vals = np.maximum(dbic, 0.0)
    ax.barh(y_pos, plot_vals, color=colors, alpha=0.86, height=0.62, edgecolor="#0F172A", linewidth=0.5)
    ax.axvline(0.0, color="#0F172A", lw=0.9)
    for yi, db, bc, ptxt in zip(y_pos, dbic, bics, disp["p_note"]):
        x_txt = max(db, 0.0) + 5.5
        sgn = "+" if db >= 0.0 else ""
        ax.text(x_txt, yi, f"{sgn}{db:.1f} (BIC {bc:.1f}; {ptxt})", va="center", ha="left", fontsize=6.6, color="#0F172A")

    ax.set_yticks(y_pos)
    ax.set_yticklabels(disp["plot_label"], fontsize=7.3)
    ax.invert_yaxis()
    ax.set_xlim(-8.0, max(float(np.max(plot_vals)) * 1.78, 540.0))
    ax.set_xlabel("Delta BIC vs N=178 BIC Leader H5b (lower is better)")
    ax.set_title("(a) 3D/4D Dynamical Rivals & Uncoupled Controls (BIC)", pad=46)
    # Clean manual legend by category
    from matplotlib.patches import Patch
    handles = [
        Patch(fc="#0284C7", ec="#0F172A", lw=0.5, label="3D 9.21 d modes"),
        Patch(fc="#D97706", ec="#0F172A", lw=0.5, label="Uncoupled-phase control"),
        Patch(fc="#64748B", ec="#0F172A", lw=0.5, label="No-c jitter null (H6)"),
        Patch(fc="#DC2626", ec="#0F172A", lw=0.5, label="3D period/circ rivals"),
        Patch(fc="#7C3AED", ec="#0F172A", lw=0.5, label="4-body extra planet"),
    ]
    ax.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2, frameon=False, fontsize=6.7, columnspacing=0.6)

    # Panel (b): 164-RV Periodogram (HARPS Cloutier+2019 + CARMENES Sarkis+2018)
    ax = ax1
    p_g = rv_scan["p_grid"]
    dchi2 = rv_scan["dchi2_grid"]
    ax.plot(p_g, dchi2, color="#1E293B", lw=1.25, label="HARPS+CARMENES Delta chi2")
    ax.axvline(9.2072, color="#0284C7", lw=1.6, ls="-", label="Radica+22 (9.2072 d)")
    ax.axvline(8.997, color="#DC2626", lw=1.2, ls="--", label="Cloutier+19 (8.997 d)")
    ax.axvline(8.962, color="#D97706", lw=1.2, ls=":", label="Cloutier+17 (8.962 d)")
    pref_val = rv_scan["pref_9p208_vs_8p998"]
    ax.text(
        0.03, 0.96,
        f"RV preference (9.208 vs 8.998 d):\n"
        f"  Delta chi2 = +{pref_val:.1f} (fixed 3/3.5 m/s)\n"
        f"H5b at joint BIC minimum:\n"
        f"  chi2_RV (fix) = {rv_scan['h1_chi2_rv']:.1f} (vs {rv_scan['no_c_chi2_rv']:.1f} no-c)",
        transform=ax.transAxes, va="top", ha="left", fontsize=7.2,
        bbox=dict(boxstyle="round,pad=0.28", fc="#F0F9FF", ec="#0284C7", lw=0.8),
    )
    ax.set_xlim(8.85, 9.35)
    ax.set_ylim(-2.0, max(float(np.max(dchi2)) * 1.18, 56.0))
    ax.set_xlabel("Inner Companion Period P_c (days)")
    ax.set_ylabel("RV Improvement Delta chi2 (164 RVs)")
    ax.set_title("(b) 164-RV Period Scan & Common-Orbit Verification", pad=46)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2, frameon=False, fontsize=6.9, columnspacing=0.7)

    # Panel (c): Frozen 2027-2028 Prospective Forecasts (E42-E43 marked as Past Context; cleanly ending at E55!)
    ax = ax2
    df_p = df_pred[df_pred["ep"] <= 55].copy()
    ep_f = df_p["ep"].to_numpy(dtype=float)
    for _, row in df_p.iterrows():
        e_i = float(row["ep"])
        if e_i < 44.0:
            ax.axvspan(e_i - 0.45, e_i + 0.45, color="#FEF3C7", alpha=0.50, zorder=0)
        elif bool(row["jwst_for_observable"]):
            ax.axvspan(e_i - 0.45, e_i + 0.45, color="#DCFCE7", alpha=0.55, zorder=0)
        else:
            ax.axvspan(e_i - 0.45, e_i + 0.45, color="#F1F5F9", alpha=0.65, zorder=0)

    ax.axvline(43.5, color="#B45309", ls=":", lw=1.1, zorder=2)
    ax.text(
        42.50, 2.38, "Past\ncontext\n(Nov-Dec\n2026)",
        ha="center", va="center", fontsize=5.6, color="#92400E", fontweight="bold",
        linespacing=1.12,
        bbox=dict(boxstyle="round,pad=0.16", fc="#FFFBEB", ec="#D97706", lw=0.6),
    )

    ax.axhline(0.0, color="#64748B", ls="--", lw=1.0, label="Linear ephemeris")
    ax.fill_between(
        ep_f, df_p["oc_h1_multimode_q05_min"], df_p["oc_h1_multimode_q95_min"],
        color="#0284C7", alpha=0.24, label="Cond. 3-mode 90% (H1_opt/alt/b)",
    )
    ax.plot(ep_f, df_p["oc_h1_multimode_mean_min"], "o-", color="#0369A1", ms=4.5, lw=1.5, label="Cond. 3-mode mean")
    ax.errorbar(
        ep_f, df_p["oc_rival_data_peak_min"], yerr=df_p["err_rival_data_peak_s"] / 60.0,
        fmt="s--", color="#9333EA", ms=3.8, lw=1.1, capsize=2.0, alpha=0.85,
        label=f"Rival f={rival_peak_freq:.5f} +/-1sig",
    )

    for target_ep, date_lbl, dx, dy in [
        (44, "E44 (9 Jan 2027)", 1.3, +1.55),
        (48, "E48 (21 May 2027)", -0.3, +1.70),
    ]:
        sub_r = df_p[df_p["ep"] == target_ep]
        if len(sub_r):
            r = sub_r.iloc[0]
            el_j = float(r["solar_elong_jwst_horizons_deg"])
            ax.scatter([target_ep], [r["oc_h1_multimode_mean_min"]], s=70, fc="none", ec="#15803D", lw=1.8, zorder=6)
            ax.annotate(
                f"{date_lbl}\nJWST {el_j:.1f} deg\nFOR OK",
                xy=(target_ep, float(r["oc_h1_multimode_mean_min"])),
                xytext=(target_ep + dx, float(r["oc_h1_multimode_mean_min"]) + dy),
                ha="center", fontsize=6.7, fontweight="bold", color="#166534",
                arrowprops=dict(arrowstyle="->", color="#166534", lw=0.9),
            )
    r50 = df_p[df_p["ep"] == 50].iloc[0]
    r44p = df_p[df_p["ep"] == 44].iloc[0]
    r48p = df_p[df_p["ep"] == 48].iloc[0]
    r55p = df_p[df_p["ep"] == 55].iloc[0]
    ax.text(
        52.3, 2.55,
        f"Jul 2027 (E50)\nJWST {r50['solar_elong_jwst_horizons_deg']:.1f} deg: NO FOR",
        ha="center", va="center", fontsize=6.7, color="#475569", style="italic",
        bbox=dict(boxstyle="round,pad=0.22", fc="#F8FAFC", ec="#CBD5E1", lw=0.6),
    )
    ax.text(
        0.02, 0.03,
        f"H5b (b-circ) vs 3-mode: {r44p['h5b_minus_h1_mix_s']:+.1f} / {r48p['h5b_minus_h1_mix_s']:+.1f} / {r55p['h5b_minus_h1_mix_s']:+.1f} s (E44/48/55)",
        transform=ax.transAxes, ha="left", va="bottom", fontsize=6.5, color="#334155",
        bbox=dict(boxstyle="round,pad=0.18", fc="#F8FAFC", ec="#94A3B8", lw=0.6),
    )

    ax.set_xlim(41.5, 55.6)
    ax.set_ylim(-4.8, 3.6)
    ax.set_xlabel("Epoch E42-E55 (Amber = Past Context; Green = JWST FOR)")
    ax.set_ylabel("Predicted O - C vs Linear (min)")
    ax.set_title("(c) Frozen 2027-2028 Forecasts (E42-E43 Context; E44-E55)", pad=46)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2, frameon=False, fontsize=6.8, columnspacing=0.7)

    save_png(fig, out_path)


def make_fig4(
    df_comp: pd.DataFrame,
    dip_summary: dict,
    inj_res: dict,
    out_path: Path,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(14.4, 5.5))
    fig.subplots_adjust(wspace=0.26, top=0.78)

    # Panel (a): Measured empirical completeness with +/-0.010 Re x-offset so BOTH CI bars are visible!
    ax = axes[0]
    r_m = df_comp["moon_radius_re"].to_numpy(dtype=float)
    f1 = df_comp["frac_ge1_visit"].to_numpy(dtype=float) * 100.0
    e1_lo = (df_comp["frac_ge1_visit"] - df_comp["ci95_lo_ge1"]).to_numpy(dtype=float) * 100.0
    e1_hi = (df_comp["ci95_hi_ge1"] - df_comp["frac_ge1_visit"]).to_numpy(dtype=float) * 100.0
    f2 = df_comp["frac_ge2_visits"].to_numpy(dtype=float) * 100.0
    e2_lo = (df_comp["frac_ge2_visits"] - df_comp["ci95_lo_ge2"]).to_numpy(dtype=float) * 100.0
    e2_hi = (df_comp["ci95_hi_ge2"] - df_comp["frac_ge2_visits"]).to_numpy(dtype=float) * 100.0

    ax.errorbar(r_m - 0.009, f1, yerr=[e1_lo, e1_hi], fmt="o-", color="#0369A1", lw=1.7, ms=5.8, capsize=3.0, label=">= 1 visit >= 5-sig (full grid + GLS proj)")
    ax.errorbar(r_m + 0.009, f2, yerr=[e2_lo, e2_hi], fmt="s--", color="#D97706", lw=1.6, ms=5.4, capsize=3.0, label=">= 2 visits >= 5-sig (repeatable)")
    ax.axhline(90.0, color="#94A3B8", ls=":", lw=1.0, label="90% completeness reference")

    max_snr_v = dip_summary["max_residual_snr_observed"]
    snr_tag = "(< 5.0 null)" if max_snr_v < 5.0 else "(above 5.0)"
    ax.text(
        0.97, 0.05,
        f"Real 16-stream GP-covariance scan ({dip_summary['n_templates_total']} tmpl):\n"
        f"  Max dip SNR = {max_snr_v:.2f} {snr_tag}\n"
        f"  Median 2h GP err = {dip_summary['median_err_2hr_ppm']:.1f} ppm\n"
        f"  Single-visit 5-sig med = {dip_summary['median_nominal_single_visit_5sig_re']:.2f} R_earth\n"
        f"  (Stacked 0.33 R_earth claim withdrawn)",
        transform=ax.transAxes, ha="right", va="bottom", fontsize=7.3,
        bbox=dict(boxstyle="round,pad=0.28", fc="#F8FAFC", ec="#94A3B8", lw=0.8),
    )
    ax.set_xlim(0.27, 1.07)
    ax.set_ylim(-5, 108)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.set_xlabel("Injected Prograde Moon Radius (R_earth, +/-0.009 Re offset)")
    ax.set_ylabel("Empirical Search-Grid Recovery (%)")
    ax.set_title("(a) Single-Visit Residual Dip Completeness (B . E2 . [NULL])", pad=44)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2, frameon=False, fontsize=7.2)

    # Panel (b): Synthetic Fixed-Radica Blind Gate across ALL 4 populations (percentage ticks end at 100%, ylim 130)
    ax = axes[1]
    ttv_key = str(inj_res.get("injected_ttv_population_key", "TTV_3D_H5b_bestBIC"))
    ttv_short = "3D H5b TTV\n+ GP noise" if "H5b" in ttv_key else "3D Best TTV\n+ GP noise"
    pops = [
        (ttv_key,          ttv_short,                   "#0284C7"),
        ("GP_NULL",        "Null (0 TTV)\n+ GP noise",  "#64748B"),
        ("DRIFT_RAMP",     "Instr. Drifts\n+ GP noise", "#D97706"),
        ("SPOT_REALISTIC", "Chord Spots\n+ GP noise",   "#DC2626"),
    ]
    x_pos = np.arange(len(pops))
    rates, lo_err, hi_err, labels, cols = [], [], [], [], []
    for pkey, plbl, pcol in pops:
        d = inj_res["populations"][pkey]
        rt = d["pass_rate"] * 100.0
        ci_l, ci_h = d["clopper_pearson_95ci"]
        rates.append(rt)
        lo_err.append(rt - ci_l * 100.0)
        hi_err.append(ci_h * 100.0 - rt)
        labels.append(plbl)
        cols.append(pcol)

    ax.bar(x_pos, rates, width=0.52, color=cols, alpha=0.86, edgecolor="#0F172A", linewidth=0.8)
    ax.errorbar(x_pos, rates, yerr=[lo_err, hi_err], fmt="none", ecolor="#0F172A", elinewidth=1.4, capsize=4.2, zorder=5)
    for xi, (pkey, _, _) in enumerate(pops):
        d = inj_res["populations"][pkey]
        ci_l, ci_h = d["clopper_pearson_95ci"]
        y_txt = min(d["pass_rate"] * 100.0 + (ci_h - d["pass_rate"]) * 100.0 + 3.5, 104.0)
        ax.text(
            xi, y_txt,
            f"{d['passed']}/{d['n_trials']}\n[{ci_l*100:.0f}%, {ci_h*100:.0f}%]",
            ha="center", va="bottom", fontsize=7.6, fontweight="bold", color="#0F172A",
        )
    ax.set_xticks(x_pos)
    ax.set_xticklabels(labels, fontsize=8.0)
    ax.set_xlim(-0.55, 3.55)
    ax.set_ylim(0, 130)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.set_ylabel("Pass Rate Through Synthetic Blind Gate (%)")
    ax.set_title("(b) Synthetic Fixed-Radica Blind Gate (1 Stream/Vis, White Refits)", pad=44)
    ax.text(
        0.50, 0.96,
        "Synthetic fixed-Radica blind gate (1 stream/visit, bin-integrated white refits):\n"
        "chi2_red >= 10, LOO >= 5, G395H >= 8, R^2_Radica >= 0.70, color chi2_red <= 3",
        transform=ax.transAxes, ha="center", va="top", fontsize=6.8, color="#334155",
        bbox=dict(boxstyle="round,pad=0.22", fc="#F8FAFC", ec="#CBD5E1", lw=0.7),
    )

    save_png(fig, out_path)
