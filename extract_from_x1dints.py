"""Versioned raw-to-binned Stage-3 JWST _x1dints.fits extractor for K2-18 b (p2_bundle_v2).

Extracts all 9 public JWST transits of K2-18 b (GO 2722 & GO 2372, CAL_VER 3.0.0,
CRDS jwst_1584.pmap) directly from MAST Stage-3 _x1dints.fits files using
per-detector EXTRACT1D TDB-MID clocks (fixing the pre-March-2025 NIRSpec NRS1/NRS2
clock synchronization offset documented in JWST-STScI-009452).

Produces:
  - 16 full-band detector/order binned light curves (60 s bins)
  - 28 4-band wavelength-resolved color light curves across ALL 7 NIRSpec visits (including E11)
  - 7 common-wavelength (2.89 - 3.06 um) light curves spanning both G395H NRS1 and G235H NRS2
  - Complete MAST SHA-256 receipts, per-detector clock audit, and mask/retention metadata

Usage (requires local MAST _x1dints.fits and _whtlt.ecsv directories):
  python extract_from_x1dints.py --x1d-dir <path> --whtlt-dir <path> --out-dir data
"""
from __future__ import annotations

import argparse
import hashlib
import math
import os
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import astropy.coordinates as coord
import astropy.units as u
import numpy as np
import pandas as pd
from astropy.io import fits
from astropy.table import Table
from astropy.time import Time
from scipy.ndimage import median_filter

EXTRACTOR_VERSION = "2.0.0"
PER_REF = 32.9399825
T0_REF = 2459965.469472
K218_COORD = coord.SkyCoord(172.560141 * u.deg, 7.5878315 * u.deg, frame="icrs")

# Complete MAST Stage-3 product inventory for all 9 public K2-18 b transits
VISIT_SPEC = [
    {
        "ep": 0, "obs_key": "jw02722-o001", "program": 2722, "obs_num": "001",
        "mode": "G395H", "inst": "NIRSPEC", "mast_obsid": "233647509",
        "release_utc": "2024-01-21T06:10:57Z",
        "base": "jw02722-o001_t001_nirspec_f290lp-g395h-s1600a1-sub2048",
        "exp_x1d_sha256": "e8f04094e1d324896e97cbe95d10d4bab541ac6c001d8a0cbdfa46e2af64f963",
        "trim_start_min": 12.0, "trim_end_hr": None,
    },
    {
        "ep": 4, "obs_key": "jw02722-o003", "program": 2722, "obs_num": "003",
        "mode": "SOSS", "inst": "NIRISS", "mast_obsid": "141454875",
        "release_utc": "2024-06-04T17:21:17Z",
        "base": "jw02722-o003_t001_niriss_clear-gr700xd-substrip256",
        "exp_x1d_sha256": "45c379b196bb11124408a71adf72473785ab82f57e51d94492f7999e3347f3dc",
        "trim_start_min": 12.0, "trim_end_hr": None,
    },
    {
        "ep": 11, "obs_key": "jw02372-o001", "program": 2372, "obs_num": "001",
        "mode": "G235H", "inst": "NIRSPEC", "mast_obsid": "233647234",
        "release_utc": "2025-01-18T14:36:26Z",
        "base": "jw02372-o001_t001_nirspec_f170lp-g235h-s1600a1-sub2048",
        "exp_x1d_sha256": "15b2d4f997bde467a429935b8033d3fc7e297d3df4ce5ded612f97246c83cc5d",
        "trim_start_min": 12.0, "trim_end_hr": 2.8,
    },
    {
        "ep": 14, "obs_key": "jw02722-o002", "program": 2722, "obs_num": "002",
        "mode": "MIRI_LRS", "inst": "MIRI", "mast_obsid": "213555326",
        "release_utc": "2025-04-26T19:45:12Z",
        "base": "jw02722-o002_t001_miri_p750l-slitlessprism",
        "exp_x1d_sha256": "31113bd0f1ec7ccdb75620a4942b643884578b8f568c63cd83e5a19c7e5616df",
        "trim_start_min": 40.0, "trim_end_hr": None,
    },
    {
        "ep": 15, "obs_key": "jw02372-o007", "program": 2372, "obs_num": "007",
        "mode": "G395H", "inst": "NIRSPEC", "mast_obsid": "233595537",
        "release_utc": "2025-05-29T09:44:24Z",
        "base": "jw02372-o007_t001_nirspec_f290lp-g395h-s1600a1-sub2048",
        "exp_x1d_sha256": "6f4d9b600b635c613f082336720f16430934c645141f9e32360e456d2b139622",
        "trim_start_min": 12.0, "trim_end_hr": None,
    },
    {
        "ep": 21, "obs_key": "jw02372-o004", "program": 2372, "obs_num": "004",
        "mode": "G395H", "inst": "NIRSPEC", "mast_obsid": "233644595",
        "release_utc": "2025-12-16T18:22:09Z",
        "base": "jw02372-o004_t001_nirspec_f290lp-g395h-s1600a1-sub2048",
        "exp_x1d_sha256": "943333108c289cb1f4a3d50ea507f0846ba736c3e109f034ea30b92247c5f888",
        "trim_start_min": 12.0, "trim_end_hr": None,
    },
    {
        "ep": 22, "obs_key": "jw02372-o002", "program": 2372, "obs_num": "002",
        "mode": "G235H", "inst": "NIRSPEC", "mast_obsid": "236587044",
        "release_utc": "2026-01-15T08:44:23Z",
        "base": "jw02372-o002_t001_nirspec_f170lp-g235h-s1600a1-sub2048",
        "exp_x1d_sha256": "014797fb9701cad7efb7ee83a3cf85bcf87c6242a35cfe7b457f2081b1646f3b",
        "trim_start_min": 12.0, "trim_end_hr": None,
    },
    {
        "ep": 26, "obs_key": "jw02372-o005", "program": 2372, "obs_num": "005",
        "mode": "G395H", "inst": "NIRSPEC", "mast_obsid": "266469228",
        "release_utc": "2026-05-26T21:33:04Z",
        "base": "jw02372-o005_t001_nirspec_f290lp-g395h-s1600a1-sub2048",
        "exp_x1d_sha256": "062a53b89431a560447d64dc709536f26994f7bab68c8361fc5cc4e487b0f8b1",
        "trim_start_min": 12.0, "trim_end_hr": None,
    },
    {
        "ep": 32, "obs_key": "jw02372-o006", "program": 2372, "obs_num": "006",
        "mode": "G395H", "inst": "NIRSPEC", "mast_obsid": "365789525",
        "release_utc": "2026-12-10T21:19:20Z",
        "base": "jw02372-o006_t001_nirspec_f290lp-g395h-s1600a1-sub2048",
        "exp_x1d_sha256": "f829423a4a29de54dc35da32f59bc34e8bd1b0d1cd1792604e909ea14a4d69ba",
        "trim_start_min": 12.0, "trim_end_hr": None,
    },
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def load_detector_cube(hdul: fits.HDUList, detector: str | None, sporder: int | None) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Concatenate all EXTRACT1D segments for a given detector/order sorted by INT_NUM."""
    int_nums, tdb_mids, mjd_avgs, wls, flxs, dqs = [], [], [], [], [], []
    for hdu in hdul:
        if hdu.name != "EXTRACT1D":
            continue
        if detector is not None and hdu.header.get("DETECTOR") != detector:
            continue
        if sporder is not None and hdu.header.get("SPORDER") != sporder:
            continue
        dat = hdu.data
        if dat is None or len(dat) == 0:
            continue
        int_nums.append(np.asarray(dat["INT_NUM"], dtype=int))
        tdb_mids.append(np.asarray(dat["TDB-MID"], dtype=float))
        mjd_avgs.append(np.asarray(dat["MJD-AVG"], dtype=float))
        wls.append(np.asarray(dat["WAVELENGTH"], dtype=float))
        flxs.append(np.asarray(dat["FLUX"], dtype=float))
        dqs.append(np.asarray(dat["DQ"], dtype=np.uint32))
    if not int_nums:
        raise RuntimeError(f"No EXTRACT1D rows found for detector={detector}, sporder={sporder}")
    int_num = np.concatenate(int_nums)
    tdb_mid = np.concatenate(tdb_mids)
    mjd_avg = np.concatenate(mjd_avgs)
    wl = np.vstack(wls)
    flx = np.vstack(flxs)
    dq = np.vstack(dqs)
    order = np.argsort(int_num)
    return int_num[order], tdb_mid[order], mjd_avg[order], wl[order], flx[order], dq[order]


def clean_spectral_cube(
    wl_2d: np.ndarray,
    flx_2d: np.ndarray,
    dq_2d: np.ndarray,
    wl_min: float,
    wl_max: float,
    mad_thresh: float = 0.06,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Clean a 2D (n_int, n_wl) spectral cube and return (wl_good, flx_clean_good, good_col_mask)."""
    wl_1d = np.nanmedian(wl_2d, axis=0)
    in_band = np.isfinite(wl_1d) & (wl_1d >= wl_min) & (wl_1d <= wl_max)
    bad = (~np.isfinite(flx_2d)) | (flx_2d <= 0.0) | ((dq_2d & 1) != 0)
    bad_frac = np.mean(bad, axis=0)

    flx_masked = np.where(bad, np.nan, flx_2d)
    # Column medians over valid samples (avoid RuntimeWarning on all-NaN columns)
    has_valid = np.sum(~bad, axis=0) >= max(5, int(0.5 * flx_2d.shape[0]))
    col_med = np.full(flx_2d.shape[1], np.nan, dtype=float)
    if np.any(has_valid):
        col_med[has_valid] = np.nanmedian(flx_masked[:, has_valid], axis=0)

    valid_meds = col_med[in_band & np.isfinite(col_med) & (col_med > 0.0)]
    typ_med = float(np.median(valid_meds)) if len(valid_meds) else 1.0
    col_mad = np.full(flx_2d.shape[1], np.inf, dtype=float)
    cand = in_band & (bad_frac < 0.01) & np.isfinite(col_med) & (col_med >= 0.1 * typ_med) & (col_med <= 4.0 * typ_med)
    if np.any(cand):
        diff = np.abs(flx_masked[:, cand] - col_med[None, cand])
        col_mad[cand] = 1.4826 * np.nanmedian(diff, axis=0) / col_med[cand]

    good_cols = cand & (col_mad <= mad_thresh)
    if int(np.sum(good_cols)) < 5:
        raise RuntimeError(f"Too few surviving columns ({int(np.sum(good_cols))}) in [{wl_min}, {wl_max}] um")

    wl_g = wl_1d[good_cols]
    flx_g = flx_masked[:, good_cols].copy()
    med_g = col_med[good_cols]
    mad_g = np.maximum(col_mad[good_cols] * med_g, 1e-12)

    # Integration common mode + 6-MAD outlier replacement
    ratio = flx_g / med_g[None, :]
    cm = np.nanmedian(ratio, axis=1)
    cm = np.where(np.isfinite(cm) & (cm > 0.0), cm, 1.0)
    expected = cm[:, None] * med_g[None, :]
    exc = (~np.isfinite(flx_g)) | (np.abs(flx_g - expected) > 6.0 * mad_g[None, :])
    flx_g[exc] = expected[exc]
    return wl_g, flx_g, good_cols


def clip_and_bin_lc(
    t_bjd: np.ndarray,
    flux_raw: np.ndarray,
    int_num: np.ndarray,
    activity_mask: np.ndarray,
    t_pred: float,
    trim_start_min: float,
    trim_end_hr: float | None,
    bin_sec: float = 60.0,
) -> tuple[pd.DataFrame, dict[str, int | float]]:
    """Trim settling ramp, perform 2x 5-MAD clipping, normalize OOT, and bin deterministically."""
    keep = np.isfinite(t_bjd) & np.isfinite(flux_raw) & (flux_raw > 0.0)
    t0_obs = float(np.min(t_bjd[keep]))
    keep &= t_bjd >= (t0_obs + trim_start_min / 1440.0)
    if trim_end_hr is not None:
        keep &= t_bjd <= (t_pred + trim_end_hr / 24.0)

    t = t_bjd[keep]
    f = flux_raw[keep]
    inum = int_num[keep]
    act = activity_mask[keep].astype(float)

    # Normalize by out-of-transit median (|t - t_pred| > 1.7 h)
    oot = np.abs(t - t_pred) > (1.7 / 24.0)
    norm = float(np.median(f[oot])) if int(np.sum(oot)) >= 10 else float(np.median(f))
    f = f / norm

    # Two 5-MAD temporal clipping passes vs 11-point running median
    for _ in range(2):
        if len(f) < 15:
            break
        p2p = float(np.median(np.abs(np.diff(f))) * 1.4826 / math.sqrt(2.0))
        med_run = median_filter(f, size=11, mode="nearest")
        ok = np.abs(f - med_run) <= 5.0 * max(p2p, 1e-6)
        t, f, inum, act = t[ok], f[ok], inum[ok], act[ok]

    p2p_final = float(np.median(np.abs(np.diff(f))) * 1.4826 / math.sqrt(2.0))

    # Fixed uniform bin grid anchored at first retained integration
    bin_d = bin_sec / 86400.0
    n_bins_grid = int(math.floor((t[-1] - t[0]) / bin_d)) + 1
    b_idx = np.clip(((t - t[0]) / bin_d).astype(int), 0, max(n_bins_grid - 1, 0))
    rows = []
    for b in np.unique(b_idx):
        m = b_idx == b
        cnt = int(np.sum(m))
        if cnt == 0:
            continue
        rows.append({
            "time_bjd_tdb": float(np.mean(t[m])),
            "flux": float(np.mean(f[m])),
            "err": float(p2p_final / math.sqrt(cnt)),
            "n_int_bin": cnt,
            "activity_frac": float(np.mean(act[m])),
        })
    df = pd.DataFrame(rows)
    stats = {
        "n_int_retained": int(len(t)),
        "n_bins": int(len(df)),
        "p2p_raw_ppm": float(p2p_final * 1e6),
        "t_start_rel_hr": float((t[0] - t_pred) * 24.0),
        "t_end_rel_hr": float((t[-1] - t_pred) * 24.0),
    }
    return df, stats


def main() -> None:
    ap = argparse.ArgumentParser(description="Extract K2-18 b light curves from Stage-3 _x1dints.fits.")
    ap.add_argument("--x1d-dir", type=Path, required=True)
    ap.add_argument("--whtlt-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    args = ap.parse_args()

    lc_dir = args.out_dir / "clean_lcs"
    lc_dir.mkdir(parents=True, exist_ok=True)

    receipts = []
    band_meta = []
    mask_rows = []

    for spec in VISIT_SPEC:
        ep = int(spec["ep"])
        obs_key = str(spec["obs_key"])
        mode = str(spec["mode"])
        inst = str(spec["inst"])
        base = str(spec["base"])
        x1d_path = args.x1d_dir / f"{base}_x1dints.fits"
        wht_path = args.whtlt_dir / f"{base}_whtlt.ecsv"
        if not x1d_path.exists():
            raise FileNotFoundError(f"Missing raw spectrum: {x1d_path}")
        if not wht_path.exists():
            raise FileNotFoundError(f"Missing WHTLT table: {wht_path}")

        x1d_sha = sha256_file(x1d_path)
        wht_sha = sha256_file(wht_path)
        if x1d_sha != spec["exp_x1d_sha256"]:
            raise RuntimeError(f"SHA-256 mismatch on E{ep} {x1d_path.name}: {x1d_sha} != {spec['exp_x1d_sha256']}")

        wtab = Table.read(wht_path, format="ascii.ecsv")
        t_pred = T0_REF + ep * PER_REF

        with fits.open(x1d_path, mode="readonly", memmap=True) as hdul:
            h0 = hdul[0].header
            cal_ver = str(h0.get("CAL_VER", ""))
            crds_ctx = str(h0.get("CRDS_CTX", ""))
            date_beg = str(h0.get("DATE-BEG", ""))
            effinttm = float(h0.get("EFFINTTM", float("nan")))

            it = hdul["INT_TIMES"].data
            n_int_raw = int(len(it))
            it_mjd = np.asarray(it["int_mid_MJD_UTC"], dtype=float)
            it_bjd_red = np.asarray(it["int_mid_BJD_TDB"], dtype=float)
            cadence_s = float(np.median(np.diff(it_mjd)) * 86400.0) if len(it_mjd) > 1 else float("nan")

            # Central integration clock verification against Astropy Earth barycentric LTT
            mid_i = n_int_raw // 2
            tm_utc = Time(float(it_mjd[mid_i]), format="mjd", scale="utc")
            ltt_earth = tm_utc.light_travel_time(
                K218_COORD, kind="barycentric",
                location=coord.EarthLocation.from_geocentric(0.0, 0.0, 0.0, unit=u.m),
            )
            bjd_earth = float((tm_utc.tdb + ltt_earth).jd)
            bjd_file = float(it_bjd_red[mid_i]) + 2400000.5
            delta_tdb_mjd_s = (float(it_bjd_red[mid_i]) - float(it_mjd[mid_i])) * 86400.0
            earth_ltt_offset_s = (bjd_file - bjd_earth) * 86400.0

            if inst == "NIRSPEC":
                in1, tdb1_red, mjd1, wl1, flx1, dq1 = load_detector_cube(hdul, "NRS1", None)
                in2, tdb2_red, mjd2, wl2, flx2, dq2 = load_detector_cube(hdul, "NRS2", None)
                t1_bjd = tdb1_red + 2400000.5
                t2_bjd = tdb2_red + 2400000.5

                # Exact per-detector clock offsets (JWST-STScI-009452)
                common_n = min(len(t1_bjd), len(t2_bjd))
                n1_minus_n2_s = (t1_bjd[:common_n] - t2_bjd[:common_n]) * 86400.0
                n12_med = float(np.median(n1_minus_n2_s))
                n12_min = float(np.min(n1_minus_n2_s))
                n12_max = float(np.max(n1_minus_n2_s))

                # Compare per-detector EXTRACT1D TDB-MID vs WHTLT BJD_TDB_NRS1 & BJD_TDB_NRS2
                w1 = np.asarray(wtab["BJD_TDB_NRS1"], dtype=float)
                w2 = np.asarray(wtab["BJD_TDB_NRS2"], dtype=float)
                if np.nanmedian(w1) < 2400000.0:
                    w1 = w1 + 2400000.5
                if np.nanmedian(w2) < 2400000.0:
                    w2 = w2 + 2400000.5
                max_diff_n1_ms = float(np.nanmax(np.abs(t1_bjd - w1[in1 - 1])) * 86400.0 * 1000.0)
                max_diff_n2_ms = float(np.nanmax(np.abs(t2_bjd - w2[in2 - 1])) * 86400.0 * 1000.0)

                # Wavelength ranges per grating
                if mode == "G395H":
                    r1, r2 = (2.85, 3.74), (3.80, 5.20)
                else:  # G235H
                    r1, r2 = (1.68, 2.24), (2.25, 3.09)

                # Known published activity windows (Hu+2025 B1 flare/tilt on E11)
                act1 = (in1 >= 498) & (in1 <= 591) if ep == 11 else np.zeros(len(in1), dtype=bool)
                act2 = (in2 >= 484) & (in2 <= 578) if ep == 11 else np.zeros(len(in2), dtype=bool)

                # Clean cubes for NRS1 & NRS2
                wlg1, flxg1, _ = clean_spectral_cube(wl1, flx1, dq1, r1[0], r1[1], mad_thresh=0.06)
                wlg2, flxg2, _ = clean_spectral_cube(wl2, flx2, dq2, r2[0], r2[1], mad_thresh=0.06)

                # Primary white light curves (60 s bins)
                df1, st1 = clip_and_bin_lc(t1_bjd, np.sum(flxg1, axis=1), in1, act1, t_pred, spec["trim_start_min"], spec["trim_end_hr"], bin_sec=60.0)
                df2, st2 = clip_and_bin_lc(t2_bjd, np.sum(flxg2, axis=1), in2, act2, t_pred, spec["trim_start_min"], spec["trim_end_hr"], bin_sec=60.0)
                df1.to_csv(lc_dir / f"ep{ep:02d}_NRS1.csv", index=False)
                df2.to_csv(lc_dir / f"ep{ep:02d}_NRS2.csv", index=False)

                for det_tag, wlg, st in [("NRS1", wlg1, st1), ("NRS2", wlg2, st2)]:
                    mask_rows.append({
                        "ep": ep, "obs_key": obs_key, "mode": mode, "stream": det_tag,
                        "wl_min_um": float(wlg.min()), "wl_max_um": float(wlg.max()),
                        "n_cols_good": int(len(wlg)), "n_int_raw": n_int_raw,
                        "n_int_retained": st["n_int_retained"], "n_bins": st["n_bins"],
                        "p2p_raw_ppm": st["p2p_raw_ppm"],
                        "t_start_rel_hr": st["t_start_rel_hr"], "t_end_rel_hr": st["t_end_rel_hr"],
                        "trim_start_min": spec["trim_start_min"],
                        "trim_end_hr": "" if spec["trim_end_hr"] is None else spec["trim_end_hr"],
                        "activity_mask_note": "Hu+2025 B1 flare/tilt (498-591/484-578)" if ep == 11 else "none",
                    })

                # 4-band color light curves (75 s bins) for ALL 7 NIRSpec visits (including E11!)
                for det_tag, tb, inu, act_m, wlg, flxg in [
                    ("NRS1", t1_bjd, in1, act1, wlg1, flxg1),
                    ("NRS2", t2_bjd, in2, act2, wlg2, flxg2),
                ]:
                    wmed = float(np.median(wlg))
                    for half_tag, mask_c in [("BLUE", wlg <= wmed), ("RED", wlg > wmed)]:
                        dfc, stc = clip_and_bin_lc(tb, np.sum(flxg[:, mask_c], axis=1), inu, act_m, t_pred, spec["trim_start_min"], spec["trim_end_hr"], bin_sec=75.0)
                        fname_c = f"ep{ep:02d}_{det_tag}_{half_tag}.csv"
                        dfc.to_csv(lc_dir / fname_c, index=False)
                        band_meta.append({
                            "ep": ep, "obs_key": obs_key, "mode": mode, "band": f"{det_tag}_{half_tag}",
                            "kind": "4band_color", "filename": fname_c,
                            "wl_min_um": float(wlg[mask_c].min()), "wl_max_um": float(wlg[mask_c].max()),
                            "wl_med_um": float(np.median(wlg[mask_c])),
                            "n_cols_good": int(np.sum(mask_c)),
                            "n_bins": stc["n_bins"], "p2p_raw_ppm": stc["p2p_raw_ppm"],
                        })

                # Common-wavelength 2.89 - 3.06 um passband across ALL 7 NIRSpec visits
                # (G395H uses NRS1; G235H uses NRS2!)
                if mode == "G395H":
                    det_cw, tb_cw, inu_cw, act_cw, wl_cw, flx_cw, dq_cw = ("NRS1", t1_bjd, in1, act1, wl1, flx1, dq1)
                else:
                    det_cw, tb_cw, inu_cw, act_cw, wl_cw, flx_cw, dq_cw = ("NRS2", t2_bjd, in2, act2, wl2, flx2, dq2)
                wlg_cw, flxg_cw, _ = clean_spectral_cube(wl_cw, flx_cw, dq_cw, 2.89, 3.06, mad_thresh=0.06)
                df_cw, st_cw = clip_and_bin_lc(tb_cw, np.sum(flxg_cw, axis=1), inu_cw, act_cw, t_pred, spec["trim_start_min"], spec["trim_end_hr"], bin_sec=60.0)
                fname_cw = f"ep{ep:02d}_COMMON_2p89_3p06.csv"
                df_cw.to_csv(lc_dir / fname_cw, index=False)
                band_meta.append({
                    "ep": ep, "obs_key": obs_key, "mode": mode, "band": f"COMMON_{det_cw}",
                    "kind": "common_2p89_3p06", "filename": fname_cw,
                    "wl_min_um": float(wlg_cw.min()), "wl_max_um": float(wlg_cw.max()),
                    "wl_med_um": float(np.median(wlg_cw)),
                    "n_cols_good": int(len(wlg_cw)),
                    "n_bins": st_cw["n_bins"], "p2p_raw_ppm": st_cw["p2p_raw_ppm"],
                })

                receipts.append({
                    "ep": ep, "obs_key": obs_key, "program": spec["program"], "obs_num": spec["obs_num"],
                    "mast_obsid": spec["mast_obsid"], "public_release_utc": spec["release_utc"],
                    "mode": mode, "cal_ver": cal_ver, "crds_ctx": crds_ctx, "date_beg_utc": date_beg,
                    "effinttm_s": effinttm, "cadence_s": cadence_s, "n_int_raw": n_int_raw,
                    "n_int_retained_s1": st1["n_int_retained"], "n_int_retained_s2": st2["n_int_retained"],
                    "n_bins_s1": st1["n_bins"], "n_bins_s2": st2["n_bins"],
                    "delta_tdb_minus_mjd_sec": delta_tdb_mjd_s,
                    "earth_ltt_offset_sec": earth_ltt_offset_s,
                    "nrs1_minus_nrs2_med_sec": n12_med,
                    "nrs1_minus_nrs2_min_sec": n12_min,
                    "nrs1_minus_nrs2_max_sec": n12_max,
                    "max_abs_x1d_minus_whtlt_n1_ms": max_diff_n1_ms,
                    "max_abs_x1d_minus_whtlt_n2_ms": max_diff_n2_ms,
                    "x1d_filename": x1d_path.name, "x1d_size_bytes": int(x1d_path.stat().st_size),
                    "x1d_sha256": x1d_sha,
                    "whtlt_filename": wht_path.name, "whtlt_size_bytes": int(wht_path.stat().st_size),
                    "whtlt_sha256": wht_sha,
                })
                print(
                    f"[E{ep:02d} {mode:8s}] N={n_int_raw} N1-N2={n12_med:+.3f}s "
                    f"dWHTLT=({max_diff_n1_ms:.4f},{max_diff_n2_ms:.4f})ms "
                    f"CW_cols={len(wlg_cw)} bins=({st1['n_bins']},{st2['n_bins']})",
                    flush=True,
                )

            elif inst == "NIRISS":
                in1, tdb1_red, mjd1, wl1, flx1, dq1 = load_detector_cube(hdul, None, sporder=1)
                t1_bjd = tdb1_red + 2400000.5
                # Find BJD column in WHTLT
                wcol = [c for c in wtab.colnames if "BJD" in c.upper() or "TDB" in c.upper()][0]
                w1 = np.asarray(wtab[wcol], dtype=float)
                if np.nanmedian(w1) < 2400000.0:
                    w1 = w1 + 2400000.5
                max_diff_ms = float(np.nanmax(np.abs(t1_bjd - w1[in1 - 1])) * 86400.0 * 1000.0) if len(w1) == len(t1_bjd) else float("nan")

                # Madhusudhan+2023 spot crossing integrations 231..356 (1-based inclusive)
                act1 = (in1 >= 231) & (in1 <= 356)
                wlg1, flxg1, _ = clean_spectral_cube(wl1, flx1, dq1, 0.87, 2.77, mad_thresh=0.06)
                df1, st1 = clip_and_bin_lc(t1_bjd, np.sum(flxg1, axis=1), in1, act1, t_pred, spec["trim_start_min"], spec["trim_end_hr"], bin_sec=60.0)
                df1.to_csv(lc_dir / f"ep{ep:02d}_SOSS_ORD1.csv", index=False)

                mask_rows.append({
                    "ep": ep, "obs_key": obs_key, "mode": mode, "stream": "SOSS_ORD1",
                    "wl_min_um": float(wlg1.min()), "wl_max_um": float(wlg1.max()),
                    "n_cols_good": int(len(wlg1)), "n_int_raw": n_int_raw,
                    "n_int_retained": st1["n_int_retained"], "n_bins": st1["n_bins"],
                    "p2p_raw_ppm": st1["p2p_raw_ppm"],
                    "t_start_rel_hr": st1["t_start_rel_hr"], "t_end_rel_hr": st1["t_end_rel_hr"],
                    "trim_start_min": spec["trim_start_min"], "trim_end_hr": "",
                    "activity_mask_note": "Madhusudhan+2023 SOSS spot (231-356)",
                })
                receipts.append({
                    "ep": ep, "obs_key": obs_key, "program": spec["program"], "obs_num": spec["obs_num"],
                    "mast_obsid": spec["mast_obsid"], "public_release_utc": spec["release_utc"],
                    "mode": mode, "cal_ver": cal_ver, "crds_ctx": crds_ctx, "date_beg_utc": date_beg,
                    "effinttm_s": effinttm, "cadence_s": cadence_s, "n_int_raw": n_int_raw,
                    "n_int_retained_s1": st1["n_int_retained"], "n_int_retained_s2": "",
                    "n_bins_s1": st1["n_bins"], "n_bins_s2": "",
                    "delta_tdb_minus_mjd_sec": delta_tdb_mjd_s,
                    "earth_ltt_offset_sec": earth_ltt_offset_s,
                    "nrs1_minus_nrs2_med_sec": "", "nrs1_minus_nrs2_min_sec": "", "nrs1_minus_nrs2_max_sec": "",
                    "max_abs_x1d_minus_whtlt_n1_ms": max_diff_ms,
                    "max_abs_x1d_minus_whtlt_n2_ms": "",
                    "x1d_filename": x1d_path.name, "x1d_size_bytes": int(x1d_path.stat().st_size),
                    "x1d_sha256": x1d_sha,
                    "whtlt_filename": wht_path.name, "whtlt_size_bytes": int(wht_path.stat().st_size),
                    "whtlt_sha256": wht_sha,
                })
                print(f"[E{ep:02d} {mode:8s}] N={n_int_raw} dWHTLT={max_diff_ms:.4f}ms cols={len(wlg1)} bins={st1['n_bins']}", flush=True)

            elif inst == "MIRI":
                in1, tdb1_red, mjd1, wl1, flx1, dq1 = load_detector_cube(hdul, None, sporder=None)
                t1_bjd = tdb1_red + 2400000.5
                wcol = [c for c in wtab.colnames if "BJD" in c.upper() or "TDB" in c.upper()][0]
                w1 = np.asarray(wtab[wcol], dtype=float)
                if np.nanmedian(w1) < 2400000.0:
                    w1 = w1 + 2400000.5
                max_diff_ms = float(np.nanmax(np.abs(t1_bjd - w1[in1 - 1])) * 86400.0 * 1000.0) if len(w1) == len(t1_bjd) else float("nan")

                act1 = np.zeros(len(in1), dtype=bool)
                wlg1, flxg1, _ = clean_spectral_cube(wl1, flx1, dq1, 5.00, 11.80, mad_thresh=0.35)
                df1, st1 = clip_and_bin_lc(t1_bjd, np.sum(flxg1, axis=1), in1, act1, t_pred, spec["trim_start_min"], spec["trim_end_hr"], bin_sec=60.0)
                df1.to_csv(lc_dir / f"ep{ep:02d}_MIRI.csv", index=False)

                mask_rows.append({
                    "ep": ep, "obs_key": obs_key, "mode": mode, "stream": "MIRI",
                    "wl_min_um": float(wlg1.min()), "wl_max_um": float(wlg1.max()),
                    "n_cols_good": int(len(wlg1)), "n_int_raw": n_int_raw,
                    "n_int_retained": st1["n_int_retained"], "n_bins": st1["n_bins"],
                    "p2p_raw_ppm": st1["p2p_raw_ppm"],
                    "t_start_rel_hr": st1["t_start_rel_hr"], "t_end_rel_hr": st1["t_end_rel_hr"],
                    "trim_start_min": spec["trim_start_min"], "trim_end_hr": "",
                    "activity_mask_note": "40 min MIRI settle ramp trimmed",
                })
                receipts.append({
                    "ep": ep, "obs_key": obs_key, "program": spec["program"], "obs_num": spec["obs_num"],
                    "mast_obsid": spec["mast_obsid"], "public_release_utc": spec["release_utc"],
                    "mode": mode, "cal_ver": cal_ver, "crds_ctx": crds_ctx, "date_beg_utc": date_beg,
                    "effinttm_s": effinttm, "cadence_s": cadence_s, "n_int_raw": n_int_raw,
                    "n_int_retained_s1": st1["n_int_retained"], "n_int_retained_s2": "",
                    "n_bins_s1": st1["n_bins"], "n_bins_s2": "",
                    "delta_tdb_minus_mjd_sec": delta_tdb_mjd_s,
                    "earth_ltt_offset_sec": earth_ltt_offset_s,
                    "nrs1_minus_nrs2_med_sec": "", "nrs1_minus_nrs2_min_sec": "", "nrs1_minus_nrs2_max_sec": "",
                    "max_abs_x1d_minus_whtlt_n1_ms": max_diff_ms,
                    "max_abs_x1d_minus_whtlt_n2_ms": "",
                    "x1d_filename": x1d_path.name, "x1d_size_bytes": int(x1d_path.stat().st_size),
                    "x1d_sha256": x1d_sha,
                    "whtlt_filename": wht_path.name, "whtlt_size_bytes": int(wht_path.stat().st_size),
                    "whtlt_sha256": wht_sha,
                })
                print(f"[E{ep:02d} {mode:8s}] N={n_int_raw} dWHTLT={max_diff_ms:.4f}ms cols={len(wlg1)} bins={st1['n_bins']}", flush=True)

    pd.DataFrame(receipts).to_csv(args.out_dir / "jwst_raw_receipts_and_clocks.csv", index=False)
    pd.DataFrame(band_meta).to_csv(args.out_dir / "jwst_band_metadata.csv", index=False)
    pd.DataFrame(mask_rows).to_csv(args.out_dir / "jwst_extraction_masks.csv", index=False)
    print(f"EXTRACTION COMPLETE (v{EXTRACTOR_VERSION}): 9 visits, 16 full LCs, {len(band_meta)} band/common LCs.", flush=True)


if __name__ == "__main__":
    main()
