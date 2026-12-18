# K2-18 b: Rapid JWST Transit-Timing Variability, 3D Dynamical Assessment of the 9.21 d Candidate K2-18 c, and Frozen 2027-2028 Prospective Test (p2_bundle_v6)

**Target:** K2-18 b / K2-18 c (`Host: K2-18`, `EPIC 201912552`, `TIC 388804061`, `Gaia DR3 3910747531814692736`, `RA 172.560141 deg`, `Dec +7.5878315 deg` ICRS)  
**Bundle Version:** `p2_bundle_v6` (programmatically rendered from `outputs/forensic_results_v6.json`; prior immutable archives `p2_bundle/`, `p2_bundle_v2/`, `p2_bundle_v3/`, `p2_bundle_v4/`, and `p2_bundle_v5/` preserved unmodified; all 2027-2028 frozen forecast values, covariances, and scoring equations unchanged from `p2_bundle_v5_frozen_2026-12-18`)  
**Bounded Pre-Seal Gate V0++ Receipt UTC:** `2026-12-18T22:28:55Z` (Zenodo 24445815 HTTP `200`, Zenodo `jw02372 o006` / `jw02372-o006` / `jw02372006001` HTTP `200/200/200` & hits `0/0/0`, local SkyDex FTS5 `OK`, upstream SkyDex GitHub HTTP `200` / PRs `200` with `0` K2-18 open PR matches). Known antecedents explicitly credited: Cloutier+2017 (`arXiv:1707.04292`), Cloutier+2019 (`arXiv:1810.04731`), Radica+2022 (`arXiv:2210.08078`), and public SciScape community listings (`7b67aef1...` 8-visit spectroscopy through `o005`; `4c323714...` HARPS RV noise-model comparison). The incremental scope here is the 9-visit synthesis including `E32` (`jw02372-o006`) and explicit common 3D dynamical & prospective tests.

## 1. Executive Summary and Separate Claim Grading

Every distinct scientific claim is graded separately under the Discovery Classification Scale (v1.0) at its exact defensible scope:

| Claim | Exact Scope | Honest Grade | Key Machine-Verified Metric |
|---|---|---|---|
| **Claim 1 (Primary)** | Rapid JWST transit-timing variability across all 9 full public visits (`E0..E32`, 2023-2025) | **`A . E2 . [PHYS]`** | 9-visit GP linear `chi2 = 374.57/7`; G395H-only `chi2 = 167.75/3`; `E21->E22 = +133.99 +/- 8.03 s` (`+135.33 +/- 6.54 s` 4-stream correlated `lambda=0.5`) |
| **Claim 2a (Restricted Dynamical Existence)** | Stable 10,000-orbit non-transiting 3D osculating `~9.21 d` companions fit 9 JWST times + 164 RVs + 5 G395H `T14` summaries and beat tested Cloutier (`8.962/8.997 d`), circular-`c`, and other single-period rivals (`12.2/24.25/47.0 d`). **Universal circular-`b` rejection withdrawn** (Row `91` `H5b` recovered) | **`A . E2 . [PHYS]`** | Recovered `H5b` (`b`-circ, row `133`, `P_c = 9.207270 d`): `BIC = 1028.37` (`chi2_J = 6.95`, `chi2_RV[fix 3/3.5] = 99.19`, `chi2_RV[fit jit] = 158.06`, `T14 = 2.83`), **but** opposing E21/E22 flux shape `b = 0.6685` (`Delta chi2 = +67.94`); shape-compatible `H1_alt` (`BIC = 1034.20`, `chi2_RV[fix 3/3.5] = 97.93`, `chi2_RV[fit jit] = 158.65`, flux `Delta chi2 = +7.95`) & `H1_opt` (`BIC = 1039.36`, flux `+3.66`) |
| **Claim 2b (Causal Attribution + 2027 Test)** | Gravitational attribution to `K2-18 c` and locally frozen 2027-2028 prospective test (`E44`, `E48`, backup `E55`) | **`S . E1 . [PHYS]`** | Leading physical hypothesis, **not `S . E2`**: `k=16` uncoupled-phase control `C4` sits at `Delta BIC = +12.77` vs `H5b` (`+6.93` vs `H1_alt`), `C2` at `+10.37` (`+4.54` vs `H1_alt`), shape/BIC conflict between `H5b` and eccentric modes, 7 HST visits disagree across all four external states (`chi2_HST7 = 118.0 to 167.2`, min `H1b`, max `H1_opt`), and `E44`/`E48`/`E55` are future unscheduled epochs |
| **Claim 3 (Residual Dip Null)** | Single-visit GP-covariance residual dip non-detection on K2-18 b (`3105` templates across 16 streams) | **`B . E2 . [NULL]`** | Max observed dip `SNR = 2.92 < 5.0` (`E21 NRS2`, no-300s-floor `2.92 < 5.0`); no general moon-radius exclusion claimed |
| **Withdrawn / Retired** | Universal superiority over all circular-`b` restrictions (`WITHDRAWN` - reversed by recovered Row `91` `H5b`); stacked `0.33 R_earth` bound (`WITHDRAWN`); 80-planet null census (`REMOVED_OUT_OF_SCOPE`) | **Retired** | Documented candidly; excluded from active claims |

## 2. Raw JWST Calibration Provenance, Photometry Approximation Scope, and 23/23 Convergence

All 51 binned light curves (16 broadband primary streams at 60 s, 7 common-wavelength `2.89-3.06 um` streams at 60 s, and 28 four-band color streams at 75 s across all 7 NIRSpec visits) are regenerated deterministically from the 9 MAST `x1dints.fits` products (`8,765,354,880` bytes, `cal_ver=3.0.0`, `jwst_1584.pmap`) using sealed `extract_from_x1dints.py` v2.0.0 with detector-specific `EXTRACT1D.TDB-MID + 2400000.5` clocks (respecting `JWST-STScI-009452`, e.g. `-5.002 s` median `NRS1 - NRS2` at `E15`). External pre-seal barycentric clock checks against JPL Horizons `-170` found residuals `< 1.94 ms` across 27 `INT_TIMES` checkpoints using FITS header sky coordinates, and `< 2.11 ms` across 48 WHTLT start/mid/end timestamps using the fixed ICRS target direction `(172.560141 deg, +7.5878315 deg)`.

**Explicit Photometry & Stellar-Parameter Conditioning Scope:**
1. **Median-cadence bin-width approximation (`supersample_factor=9`) & count weighting:** Every white-noise and GP model integrates `batman` using a single median cadence per light-curve series (`55-61 s` primary/common, `75 s` color, `90-92 s` count-weighted rebinned GP), diagonal white variance weights `median(n_int_bin) / n_int_bin`, and width-ratio white-noise transfer `sqrt(dt_GP / dt_orig)` back to the 60-s grid. Because archived light curves retain mean timestamps and counts rather than per-exposure membership lists, individual bin exposure spans vary (e.g. `45.1-121.9 s` at `E21` NRS1 and `53.3-125.7 s` at `E22` NRS1); independent direct per-exposure Gauss-Legendre integration and count-ratio transfer `sqrt[med(n_GP)/med(n_orig)]` shift the simultaneous `E21->E22` step by `< 0.3 s`.
2. **Centered scaled-coordinate GP optimization (`23/23` converged, `23/23` `status=0`):** Optimizing all `16` primary and `7` common-wavelength streams in centered scaled coordinates achieves **`23/23` `gp_success=True` (`status=0`)** across every primary and common-wavelength stream (`1` stream touches the `160 s` lower correlation-time bound, `E26 NRS1` `p4:LO`, logged in `outputs/jwst_optimizer_diagnostics.csv`).
3. **Fixed nominal stellar & planet parameters:** Dynamical impact parameters and transit durations hold `M* = 0.495 M_sun`, `R* = 0.4445 R_sun`, `M_b = 8.63 M_earth`, and `Rp/R* = 0.054` fixed. Holding the dynamical trajectory and Rp/R* fixed, varying R* across Benneke+2019's +/-0.0148 R_sun full span shifts H1_alt across b = 0.5772-0.6170 (full span 0.040) and mean G395H T14 = 151.95-167.62 min (full span 15.67 min), and shifts H5b across b = 0.6470-0.6916 (full span 0.045) and T14 = 150.85-168.67 min (full span 17.82 min); this fixed-trajectory check is distinct from propagating a joint stellar posterior.

### Table 1: 9-Visit JWST Transit Mid-Times, Correlated-Noise Errors, and External Comparisons

| E | Observation | Mode | Adopted GP `T0` (`BJD_TDB`) | `sigma` (s) | `O-C` (min) | `O-C` (`sigma`) | `NRS1-NRS2` (s) | `T14` (min) | Ours - Pub (s) |
|---:|---|---|---|---:|---:|---:|---:|---:|---:|
| 0 | `jw02722-o001` | `G395H` | `2459965.4694699` | 5.81 | -0.095 | -0.99 | -10.19 +/- 8.91 | 160.16 +/- 0.13 | -2.43 |
| 4 | `jw02722-o003` | `SOSS` | `2460097.2291783` | 11.38 | -0.420 | -2.22 | n/a | 160.68 +/- 0.24 | -16.39 |
| 11 | `jw02372-o001` | `G235H` | `2460327.8092069` | 6.85 | -0.213 | -1.87 | -9.14 +/- 10.25 | 159.39 +/- 0.11 | +2.58 |
| 14 | `jw02722-o002` | `MIRI_LRS` | `2460426.6290285` | 19.66 | -0.399 | -1.22 | n/a | 159.60 +/- 0.61 | +20.95 |
| 15 | `jw02372-o007` | `G395H` | `2460459.5698557` | 6.52 | +0.816 | +7.50 | +8.27 +/- 9.84 | 159.70 +/- 0.13 | +2.56 |
| 21 | `jw02372-o004` | `G395H` | `2460657.2084434` | 5.90 | -1.075 | -10.93 | -5.04 +/- 9.05 | 159.80 +/- 0.13 | -0.48 |
| 22 | `jw02372-o002` | `G235H` | `2460690.1499778` | 5.45 | +1.158 | +12.75 | +12.12 +/- 8.24 | 160.24 +/- 0.11 | +3.26 |
| 26 | `jw02372-o005` | `G395H` | `2460821.9087541` | 6.15 | -0.510 | -4.97 | +5.74 +/- 8.97 | 159.88 +/- 0.12 | n/a |
| 32 | `jw02372-o006` | `G395H` | `2461019.5489538` | 6.05 | -0.080 | -0.79 | -10.44 +/- 8.99 | 159.73 +/- 0.13 | n/a |

**Linear Ephemeris & External Cross-Checks:** Weighted linear fit on all 9 GP centers gives `T0 = 2459965.4695361 BJD_TDB`, `P = 32.939983530 +/- 0.000002571 d`, with **`chi2 = 374.57 / 7 dof`** (white+cyclic: `258.71/7`; G395H-only 5 visits: **`167.75/3`**; 4-mode separate intercepts: **`266.28/4`**; dropping activity-discussed `E0, E4, E11`: **`334.35/4`**; minimum leave-one-out reduced `chi2`: **`28.65`**; quadrature floor for linear `p=0.05`: **`30.21 s`**). Across the 7 published pre-`E26` JWST visits (with `E4` `64-microday = 5.5296 s` from Madhusudhan+2023 Table 1), linear `chi2 = 1403.90/5` and `Hu+2025` `C3->B2` gives **`+130.25 +/- 3.82 s`**. Against `Wu+2026` (`ExoEcho III` v0.1 GitHub `time.csv`, `E15` err `= 13.66 s`), our `E15` center differs by `+36.61 s` (`2.42 sigma` in quadrature; shared photons limit an independence interpretation); against `Exo-Spectra v2.0` (`Zenodo 24445815`, 22 Nov 2026), our `E26` agrees within `+4.15 s` (`0.14 sigma`). `E32` (`jw02372-o006`, public `2026-12-10T21:19:20Z`) has fitted-center difference `NRS1 - NRS2 = -10.44 +/- 8.99 s` (`1.16 sigma`).

## 3. Simultaneous 4-Stream Correlated-Detector Shared-Geometry Flux Fit (E21/E22) & Morphology

All four `E21`/`E22` broadband 60-s light curves (`2,092` points, `2,076` dof) are fit simultaneously with 9-subsample median-cadence bin integration, `median(n_int)/n_int` diagonal scaling, two transit centers, one shared `(a/R*, b)`, four detector `Rp/R*`, four GLS-profiled linear baselines, and block-correlated Matern-3/2 visit covariance with shared red-noise fraction `lambda in {0, 0.5, 0.9}`:

| Test Configuration | Shared `lambda` | `b` Fitted / Fixed | `E21->E22` Step (s) | `chi2 / dof` | `Delta chi2` vs Free `b` |
|---|---:|---|---:|---:|---:|
| Free `b` (4-stream simultaneous) | 0.0 | `0.61653 +/- 0.00655` | `+134.21 +/- 5.92` | `2185.18 / 2076` | `0.00` |
| Free `b` (4-stream simultaneous) | 0.5 | `0.61679 +/- 0.00670` | `+135.33 +/- 6.54` | `2194.72 / 2076` | `0.00` |
| Free `b` (4-stream simultaneous) | 0.9 | `0.61705 +/- 0.00677` | `+136.60 +/- 6.88` | `2264.66 / 2076` | `0.00` |
| Fixed `b`: H5b b-circ (b=0.6685) | 0.5 | `0.6685` (fixed) | `+135.44 +/- 7.21` | `2262.66 / 2077` | `+67.94` |
| Fixed `b`: H1_opt (b=0.6297) | 0.5 | `0.6297` (fixed) | `+135.37 +/- 6.69` | `2198.38 / 2077` | `+3.66` |
| Fixed `b`: H1_alt (b=0.5964) | 0.5 | `0.5964` (fixed) | `+135.13 +/- 6.33` | `2202.67 / 2077` | `+7.95` |
| Fixed `b`: H1b (b=0.6005) | 0.5 | `0.6005` (fixed) | `+135.17 +/- 6.37` | `2199.90 / 2077` | `+5.17` |
| Fixed `b`: Adopted phot (b=0.6060) | 0.5 | `0.6060` (fixed) | `+135.25 +/- 6.43` | `2197.03 / 2077` | `+2.31` |
| Fixed `b`: Benneke+19 (b=0.6410) | 0.5 | `0.6410` (fixed) | `+135.38 +/- 6.83` | `2208.09 / 2077` | `+13.37` |
| Fixed `b`: Retired R2 H1 (b=0.5640) | 0.5 | `0.5640` (fixed) | `+134.62 +/- 6.04` | `2241.88 / 2077` | `+47.15` |
| Limb-darkening shift `du1 = -0.04` | 0.5 | `0.62560 +/- 0.00630` | `+135.35 +/- 6.50` | `2210.80 / 2076` | n/a |
| Limb-darkening shift `du1 = +0.04` | 0.5 | `0.60791 +/- 0.00714` | `+135.28 +/- 6.60` | `2190.22 / 2076` | n/a |

**Opposing Photometric Geometry Evidence for Recovered `H5b`:** Across `lambda = 0 -> 0.9`, the simultaneous `E21 -> E22` jump holds tightly at **`+134.21` to `+136.60 s`** with free `b = 0.6168 +/- 0.0067` (`0.6079` to `0.6256` under `du1 = +/-0.04`). Crucially, while recovered circular-`b` `H5b` leads the `N = 178` timing+RV+T14 BIC (`1028.37`), its E21/E22 impact parameter `b = 0.6685` incurs **`Delta chi2 = +67.94`** (`2262.66` vs `2194.72`) in this conditional shared-shape flux check, whereas `H1_opt` (`+3.66`) and `H1_alt` (`+7.95`) remain far closer to the ingress shape. Because the summary `N = 178` BIC omits this flux-shape likelihood (and shares photons with the timings/durations), we neither silently veto `H5b` nor add an ad-hoc correlated penalty; both diagnostics are published side by side.

**Common-Wavelength (`2.89-3.06 um`) Grid Separation:** Default ~90-s rebinned GP fits across the 7 NIRSpec visits yield `E21 -> E22 = +143.71 +/- 14.53 s` and 7-visit linear **`chi2 = 125.77/5`** (`outputs/jwst_common_wavelength_2p89_3p06.csv`). On the un-rebinned original 60-s grid, per-detector GP fits yield broadband `E21 -> E22 = +133.52 +/- 8.13 s` and common-wavelength `E21 -> E22 = +145.17 +/- 14.53 s` with 7-visit linear **`chi2 = 127.82/5`**.

**Color & Half-Transit Checks:** Across all 7 NIRSpec visits (28 four-band light curves, 21 dof), intra-grating colors give `chi2 = 16.15/21` (`p = 0.7612` cyclic; `chi2 = 31.92/21`, `p = 0.0597` white; `E22` shortest minus longest `+13.73 +/- 17.11 s`). Measured ingress vs egress co-motion (conditioned on shared preferred detector, ephemeris, and transit shape) gives Pearson `r = +0.9906` (LOO `0.9816` to `0.9997`), with G395H mean `T14 = 159.85 min` (`sample SD = 0.18 min`, `pop SD = 0.16 min`).

## 4. Frequency Analysis, Local vs Blind-Search FAR, and Conditional Train-Only Holdout

At the exact pre-JWST Radica+2022 synodic frequency `f_Radica = 4 - P_ref / 9.2072 = 0.422367006256 cyc/orb`, a fixed-frequency sinusoid explains **`R^2 = 95.37%`** (`chi2 = 17.34/5`, semiamplitude `60.52 s`, `Delta BIC = 352.83` vs fixed-error linear fit, local nested `F` `p = 0.00046`, exact `9! = 362,880` permutation local `p = 0.00067`, `242/362880` hits). Across the blind 1,999-point frequency grid (`[0.01, 0.4995]`, peak `f = 0.423552`, `R^2 = 96.20%`, secondary peak `f = 0.299829`, `chi2 = 27.00`), 10,000 Monte Carlo trials yield blind search exceedance rates of **`3.22%`** (proportional Gaussian), **`6.71%`** (equal-jitter Gaussian), and **`4.16%`** (permuted linear residuals). These measure periodic-shape selection rates, not gravitational-causation probability.

### Table 2: Retrospective Holdout (`Train E0..E22 -> Test E26, E32`, Conditional Empirical Scope)

*Scope qualification:* Leakage-free verification applies strictly to conditional empirical frequency selection within the retrospectively motivated [0.25, 0.35] cyc/orb window; full 3D N-body family selection was not re-run on training epochs E0..E22 alone.

| Model | Frequency (cyc/orb) | Test Diff `E26, E32` (s) | Predictive Cov `C11, C12, C22` (`s^2`) | `chi2_pred` | `ln L_pred` (nats) |
|---|---:|---|---|---:|---:|
| Linear ephemeris | `n/a` | `-51.91, -33.34` | `59.57, 28.94, 76.18` | `46.299` | `-29.095` |
| Fixed Radica+2022 prior | `0.422367` | `+6.30, -15.57` | `88.70, 16.54, 90.58` | `3.652` | `-8.142` |
| Train-only rival (best in [0.25,0.35] on E0..E22) | `0.293000` | `-124.39, -15.71` | `203.66, 47.66, 81.16` | `78.533` | `-45.887` |
| Literal `f = 0.300000` | `0.300000` | `-42.68, -36.09` | `202.10, 105.86, 117.88` | `12.033` | `-12.576` |
| In-sample 9-visit secondary peak (contaminated diagnostic) | `0.299829` | `-44.70, -36.26` | `201.00, 104.36, 116.54` | `12.674` | `-12.893` |

## 5. Complete Sealed 3D/4-Body Dynamical Models (Row 91 Recovered), Independent-Phase Controls, and HST Tension

The sealed search driver (`search_3d_rivals_driver.py`, zero network imports) records `142` optimization runs (`142/142` `eval_ok=True`, with explicit separate `eval_fail_reason` column) across `17` 3-body and 4-body families, polishing top starts with consistent free-jitter IRLS weights on the exact `N = 178` Gaussian likelihood (`9` JWST + `164` HARPS/CARMENES RVs + `5` G395H `T14` summaries, no hidden `b`-prior in BIC) and verifying every winning state verbatim via exact `DOP853` (`rtol=1e-11, atol=1e-13`) and explicit front-conjunction bracketing (`n_front_minima_p`). **Recovery of Ledger Row `91`:** Under the `500k/600k` DOP853 cap, Stage-1 Row `91` (`H5b_c_9p21d_b_circular`, `e_b = 0`, `max_nfev_exhausted` at `20` evals) evaluates cleanly (`BIC = 1028.52`) and polishes in Stage 2 (Row `133`) to **`BIC = 1028.37`** (`-5.83` vs `H1_alt`), reversing R3's circular-`b` comparison on the `N = 178` objective while incurring the opposing E21/E22 flux-shape penalty (`Delta chi2 = +67.94`) shown in Section 3. Note also that several finite-budget TRF endpoints (`Conv = Cap`) can be refined locally by a few BIC units with extra evaluations (e.g. narrowing `H1_alt`/`H1_opt` vs `H8a`), so finite-budget rankings are reported candidly alongside both fixed-jitter (`3.0/3.5 m/s`) and fitted-jitter RV statistics.

### Table 3: Complete 3D & 4-Body Dynamical Comparison (`N = 178` Consistent Free-Jitter Gaussian BIC)

| Model | Row | Conv | `k` | `P_p` (d) | `M_p` (`M_E`) | `e_b / e_p` | `b_b` (`21/22`) | `min b_p` (`n`) | `chi2_J` | `chi2_RV` (fix 3/3.5) | `chi2_RV` (fit jit) | `T14` | `BIC` | `dBIC` vs `H5b` | `dBIC` vs `H1_alt` |
|---|---:|:---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `H1_opt_c_9p21d` | 110 | Yes | 16 | `9.209564` | 7.33 | `0.225/0.163` | 0.630 | 2.25 (115) | 9.89 | 97.60 | 156.05 | 2.58 | **`1039.36`** | `+10.99` | `+5.16` |
| `H1_alt_c_9p21d` | 108 | Yes | 16 | `9.207357` | 6.58 | `0.065/0.229` | 0.596 | 2.82 (114) | 5.15 | 97.93 | 158.65 | 2.63 | **`1034.20`** | `+5.83` | `+0.00` |
| `H1b_c_9p21d_free3Dnode` | 112 | Cap | 18 | `9.204986` | 7.60 | `0.069/0.218` | 0.600 | 3.52 (114) | 13.10 | 98.94 | 157.36 | 4.64 | **`1056.76`** | `+28.39` | `+22.56` |
| `H5b_c_9p21d_b_circular` | 133 | Yes | 14 | `9.207270` | 6.65 | `0.000/0.350` | 0.669 | 3.10 (114) | 6.95 | 99.19 | 158.06 | 2.83 | **`1028.37`** | `+0.00` | `-5.83` |
| `H5c_c_9p21d_c_circular` | 135 | Yes | 14 | `9.205311` | 5.71 | `0.103/0.000` | 0.746 | 2.29 (114) | 263.35 | 114.61 | 161.49 | 2.17 | **`1306.52`** | `+278.15` | `+272.31` |
| `H5_c_9p21d_both_circ` | 130 | Yes | 12 | `9.204499` | 7.10 | `0.000/0.000` | 0.669 | 2.29 (114) | 292.93 | 100.24 | 160.26 | 2.44 | **`1304.34`** | `+275.97` | `+270.14` |
| `H2_c_8p997d_fixed` | 30 | Cap | 15 | `8.997000` | 7.06 | `0.068/0.190` | 0.679 | 2.68 (117) | 276.01 | 121.59 | 168.06 | 1.42 | **`1332.32`** | `+303.95` | `+298.12` |
| `H2_c_8p970_9p025_range` | 114 | Yes | 16 | `9.002109` | 5.66 | `0.176/0.124` | 0.576 | 2.26 (117) | 261.46 | 113.00 | 170.15 | 2.14 | **`1309.76`** | `+281.39` | `+275.56` |
| `H3_c_8p962d_fixed` | 121 | Cap | 15 | `8.962000` | 6.88 | `0.102/0.168` | 0.611 | 2.35 (117) | 81.35 | 147.45 | 172.54 | 1.50 | **`1166.17`** | `+137.80` | `+131.97` |
| `H3_c_8p935_8p985_range` | 118 | Cap | 16 | `8.960444` | 6.13 | `0.152/0.221` | 0.536 | 1.84 (118) | 76.49 | 131.79 | 168.05 | 1.81 | **`1152.41`** | `+124.04` | `+118.21` |
| `H3b_alias_free3Dnode` | 122 | Cap | 18 | `8.955381` | 4.04 | `0.117/0.225` | 0.678 | 4.01 (118) | 158.84 | 145.41 | 166.28 | 0.89 | **`1261.31`** | `+232.94` | `+227.11` |
| `H4a_f0p300_inner_12p2d` | 124 | Yes | 16 | `12.177609` | 3.69 | `0.042/0.181` | 0.663 | 2.38 (87) | 13.22 | 151.71 | 166.91 | 1.57 | **`1110.89`** | `+82.52` | `+76.69` |
| `H4b_f0p300_outer_47p0d` | 127 | Cap | 16 | `46.853634` | 0.41 | `0.094/0.055` | 0.624 | 6.70 (22) | 62.73 | 147.01 | 168.42 | 2.59 | **`1155.96`** | `+127.59` | `+121.75` |
| `H4c_broad_24p25d` | 128 | Yes | 18 | `24.089588` | 0.74 | `0.049/0.121` | 0.713 | 3.87 (43) | 221.45 | 144.98 | 168.89 | 15.20 | **`1335.12`** | `+306.75` | `+300.92` |
| `H8a_4body_9p21d_plus_4p6d` | 139 | Yes | 19 | `9.205147` | 7.12 | `0.066/0.234` | 0.595 | 2.83 (114) | 3.65 | 95.87 | 157.27 | 2.24 | **`1044.85`** | `+16.48` | `+10.65` |
| `H8b_4body_9p21d_plus_14p3d` | 141 | Cap | 19 | `9.208124` | 6.48 | `0.069/0.217` | 0.591 | 2.78 (114) | 13.80 | 107.09 | 161.41 | 1.75 | **`1072.08`** | `+43.71` | `+37.88` |
| `H6_planet_b_only_timing_jitter` | analytic | Yes | 12 | `n/a` | 0.00 | `0.000/0.000` | 0.606 | n/a | 8.79 | 144.12 | 169.53 | 2.15 | **`1106.82`** | `+78.45` | `+72.62` |

### Table 4: Independent-Phase RV + TTV Causal Attribution Controls (`N = 178`, Identical Gaussian Likelihood)

| Control | `k` | `P_c` (d) | `f_TTV` (cyc/orb) | `chi2_J` | `chi2_RV` (fix 3/3.5) | `BIC` | `dBIC` vs `H5b` | `dBIC` vs `H1_alt` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `C1_fixed_9p2072_RV_plus_timing_jitter` | 14 | `9.207200` | `n/a` | 8.79 | 96.59 | **`1055.12`** | `+26.75` | `+20.92` |
| `C2_fixed_9p2072_RV_plus_Radica_indep_phase` | 15 | `9.207200` | `0.422367` | 17.34 | 96.59 | **`1038.74`** | `+10.37` | `+4.54` |
| `C3_fixed_9p2072_RV_plus_rival_indep_phase` | 15 | `9.207200` | `0.299829` | 27.00 | 96.59 | **`1048.40`** | `+20.03` | `+14.20` |
| `C4_fit_one_Pc_indep_phase` | 16 | `9.210003` | `0.423456` | 14.25 | 96.65 | **`1041.14`** | `+12.77` | `+6.93` |
| `C5_fit_Pc_and_f_indep` | 17 | `9.207145` | `0.423582` | 14.22 | 96.59 | **`1045.98`** | `+17.61` | `+11.78` |

**Why Claim 2b Remains `S . E1 . [PHYS]`:** While the `9.21 d` family (`H5b`, `H1_alt`, `H1_opt`, `H1b`) strongly outperforms tested Cloutier aliases (`8.997 / 8.962 d`), circular-`c` (`H5c`, `H5`), other single-period rivals (`12.2 / 24.25 / 47.0 d`), and `H6` timing-jitter null (`Delta BIC = +78.45` vs `H5b`), the 4-body extension `H8a` sits only `+5.49` behind `H1_opt` (`+16.48` behind `H5b`), the uncoupled-phase control `C4` (`k=16`) sits at `+12.77` vs `H5b` (`+6.93` vs `H1_alt`), and `H5b` itself conflicts with the E21/E22 flux shape (`Delta chi2 = +67.94`). Note also that `C3`'s secondary frequency `0.299829` was selected in-sample, so its `k = 15` is conditional. All four tested 3D `9.21 d` solutions (`H5b`, `H1_alt`, `H1_opt`, `H1b`) survive verified multi-thousand-orbit integration (exact span and method listed per receipt):

- **`H5b_5000_DOP853`**: `survived = True`, `5000` b-orbits (`450.9 yr`, `DOP853`), `min_sep = 18.53 R_H`, `max |dE/E| = 5.56e-07`.
- **`H5b_10000_VODE`**: `survived = True`, `10000` b-orbits (`901.8 yr`, `VODE`), `min_sep = 17.43 R_H`, `max |dE/E| = 7.23e-05`.
- **`H1_alt_5000_DOP853`**: `survived = True`, `5000` b-orbits (`450.9 yr`, `DOP853`), `min_sep = 18.29 R_H`, `max |dE/E| = 4.40e-07`.
- **`H1_alt_10000_VODE`**: `survived = True`, `10000` b-orbits (`901.8 yr`, `VODE`), `min_sep = 18.12 R_H`, `max |dE/E| = 3.42e-05`.
- **`H1_opt_5000_DOP853`**: `survived = True`, `5000` b-orbits (`450.9 yr`, `DOP853`), `min_sep = 18.34 R_H`, `max |dE/E| = 3.05e-07`.
- **`H1_opt_10000_VODE`**: `survived = True`, `10000` b-orbits (`901.8 yr`, `VODE`), `min_sep = 18.37 R_H`, `max |dE/E| = 7.58e-06`.
- **`H1b_10000_VODE`**: `survived = True`, `10000` b-orbits (`901.8 yr`, `VODE`), `min_sep = 15.23 R_H`, `max |dE/E| = 6.57e-05`.
- **Offline replay check (`stability_offline_1500orb_best_3d`)**: model `H5b_c_9p21d_b_circular` (ledger row `133`), `survived = True`, `1500` b-orbits (`135.3 yr`, `VODE`), `min_sep = 18.95 R_H`, `max |dE/E| = 1.24e-05`.

### Historical Archive Provenance, Distinct `N = 185` `H7` Objective, and Unresolved 7-Visit HST Tension

- **Tsiaras et al. (2019, arXiv:1909.05218, Supp. Table 3):** Row 5 (`2457758.490960`) duplicates `HJD_UTC` in the `BJD_TDB` column and is excluded. The 7 unambiguous `BJD_TDB` HST visits (`E = -79..-57`) yield local slope `P_HST7 = 32.94009519 d` (`+9.65 s/orb` vs JWST, linear `chi2 = 35.49/5`). Backward exact `DOP853` integration gives **`chi2_HST7 = 137.08`** (`H5b`), **`142.38`** (`H1_alt`), **`167.24`** (`H1_opt`), and **`118.04`** (`H1b`), spanning **`118.0 to 167.2`** across all four external states. On the distinct **`N = 185`** joint normalized Gaussian objective (9 JWST + 164 RV + 5 G395H `T14` + 7 HST; NOT directly comparable to `N = 178` BICs), `H7_c_9p21d_plus_HST7` (ledger row `137`, `k = 16`) reaches **`BIC_185 = 1201.11`** (`chi2_HST7 = 105.02`, `chi2_J = 11.04`, `chi2_RV[fix 3/3.5] = 98.49`, `chi2_RV[fit jit] = 159.71`, `T14 = 2.07`). This historical tension remains **unresolved** and requires fresh pixel-level HST WFC3 re-extraction.
- **Benneke et al. (2019, arXiv:1909.04642, Table 2, p. 4) Anchor Caveat:** Published global linear ephemeris anchor (`T0 = 2457725.551189 +67/-68 microdays BJD_UTC`, `P = 32.940045 +/- 0.000010 d`, `b = 0.641 +/- 0.015`; literal `BJD_TDB = 2457725.5519782`, `+69.6 s` vs Tsiaras visit 4) is a multi-facility global linear anchor, retained as reference-only (`include_primary_hst = 0`).

## 6. Conditional Multi-Mode MCMC Diagnostics & Frozen 2027-2028 `3x3` Prospective Protocol

**Explicit MCMC Conditioning & Non-Convergence Scope:** Conditional N=178 Gaussian posterior fixing each mode's MLE HARPS/CARMENES jitter pair (H1_opt: 0.876/2.212, H1_alt: 0.891/2.061, H1b: 0.833/2.260 m/s), profiling linear RV nuisances, subject to box parameter bounds and 0.45 <= b_b_mean <= 0.72 chord guard; non-converged finite-sample sensitivity draws. Diagnostics below use the exact **Vehtari et al. (2021) / ArviZ Geyer initial monotone sequence (IMS) rank-normalized bulk ESS** matching Vehtari et al. (2021) / ArviZ (including antithetic `ESS > M*N` handling and circular `(cos, sin)` split-`Rhat` for all angles and `H1b`'s `node_p_deg`, whose circular split-`Rhat = 1.833`). **None of the three modes is converged** (`max split-Rhat = 2.92-3.34`, `min bulk ESS = 5.12-5.23`). Equal weights across `H1_opt`, `H1_alt`, and `H1b` are a declared conditional sensitivity convention over the three shape-compatible eccentric-`b` modes, NOT calibrated posterior probabilities and NOT claiming mode completeness; recovered circular-`b` `H5b` is frozen separately as comparator `H5b_b_circ_3D`.

| Mode | Production Acc (4 chains) | Max Param Split-`Rhat` | Min Param Bulk `ESS` (IMS) | Derived `E44 / E48 / E55` Split-`Rhat` | Derived `E44 / E48 / E55` Bulk `ESS` (IMS) |
|---|---|---|---|---|---|
| `H1_opt_c_9p21d` | `29.0%, 37.7%, 24.0%, 19.7%` | `3.342` | `5.12` | `1.854 / 1.395 / 1.572` | `6.57 / 9.86 / 7.94` |
| `H1_alt_c_9p21d` | `35.0%, 27.7%, 15.3%, 31.7%` | `2.919` | `5.23` | `1.264 / 1.280 / 1.370` | `13.45 / 13.38 / 10.65` |
| `H1b_c_9p21d_free3Dnode` | `21.3%, 28.0%, 27.3%, 17.3%` | `3.037` | `5.18` | `1.242 / 1.230 / 1.256` | `13.64 / 13.74 / 12.85` |

### Table 5: Frozen 2027-2028 Key Epochs (`E44, E48, E50, E55`; Exact CSV & JPL Horizons `-170`)

| E | Approx Geo UTC | Elong Geo / JWST `-170` (deg) | JWST FOR | `H1` 3-Mode Mean (`BJD_TDB`) | 3-Mode `SD` (s) | `H5b` - 3-Mode (s) | `H1_mix` - Rival Peak (min) | `H1_mix` - Literal 0.300 (min) |
|---:|---|---|---:|---|---:|---:|---:|---:|
| **44** | `2027-01-09T07:48:10Z` | `118.19 / 117.94` | **YES** | **`2461414.8285987`** | `15.42` | `-4.11` | `+3.332` | `+3.299` |
| **48** | `2027-05-21T02:04:35Z` | `110.67 / 110.47` | **YES** | **`2461546.5893846`** | `15.75` | `-4.98` | `+3.263` | `+3.204` |
| **50** | `2027-07-25T23:20:03Z` | `47.89 / 48.19` | **NO** | **`2461612.4691214`** | `13.70` | `-14.63` | `+4.595` | `+4.616` |
| **55** | `2028-01-06T15:59:09Z` | `115.22 / 114.97` | **YES** | **`2461777.1692959`** | `19.56` | `-10.22` | `+3.094` | `+3.041` |

### Table 6: Full `3x3` `(E44, E48, E55)` Frozen Comparator Distributions (`outputs/prospective_scoring_protocol.json`)

**Matrix Rank & H6 Verification (`H6 tol = 1e-11 s^2`, measured max `abs(Delta C) = 1.82e-12 < 1e-11 s^2`):** `Timing_Jitter_Null_H6` uses `V = diag(sigma_i^2 + j^2)` (`j = 38.5496 s`) consistently in BOTH training and prediction (`C* = X* (X^T V^-1 X)^-1 X*^T + j^2 I`), giving `E44/E48` SDs **`55.32 / 59.10 s`**, correlation **`+0.543`**, and `E55` variance **`4390.23 s^2`**. **Exact Rank-2 Linear Covariance:** Because the two-parameter straight line `Linear_ephemeris` has exact null vector `n = (7, -11, 4)` over `(44, 48, 55)`, its `3x3` model covariance is verified symmetric PSD of exact rank 2 (`norm2(C n) = 1.27e-13 s^2`), while all other **`13/13`** full-rank `3x3` matrices (`10/11` comparators + `3/3` components), all **`42/42`** pairwise `2x2` distributions (`min eig = 0.04401 s^2`), and all **`14/14`** total observed `3x3` covariances are strictly positive definite. For `H1_multimode_3D_mixture`, the Gaussian approximation uses the pooled sample covariance (`denom = 719`, `[237.81, 234.48, 248.22] s^2`), while the exact Gaussian mixture moment covariance (`[237.72, 234.36, 248.12] s^2`) is archived alongside it.

| Comparator | `E44, E48` Means (`BJD_TDB`) | `sigma_44, 48, 55` (s) | Primary `(44, 48)` `[C11, C12, C22]` (`s^2`) | `corr(44,48)` | Backup `E55` `[C44_55, C48_55, C55_55]` (`s^2`) |
|---|---|---|---|---:|---|
| `H1_multimode_3D_mixture` | `2461414.8285987`, `2461546.5893846` | `15.42, 15.75, 19.56` | `237.81, 234.48, 248.22` | `+0.965` | `290.82, 305.00, 382.68` |
| `H5b_b_circ_3D` | `2461414.8285511`, `2461546.5893269` | `6.23, 7.84, 10.27` | `38.82, 39.87, 61.44` | `+0.816` | `46.06, 78.33, 105.53` |
| `H1_opt_3D_local` | `2461414.8284057`, `2461546.5891903` | `8.91, 6.98, 9.14` | `79.32, 48.62, 48.69` | `+0.782` | `68.42, 62.39, 83.46` |
| `H1_alt_3D_local` | `2461414.8286048`, `2461546.5893854` | `7.05, 7.92, 10.05` | `49.77, 52.17, 62.79` | `+0.933` | `62.33, 77.37, 100.95` |
| `H1b_3D_free_node_local` | `2461414.8287857`, `2461546.5895781` | `6.68, 8.45, 10.69` | `44.66, 52.12, 71.42` | `+0.923` | `65.36, 84.68, 114.31` |
| `Linear_ephemeris` | `2461414.8288115`, `2461546.5887456` | `6.25, 7.09, 8.58` | `39.07, 44.26, 50.24` | `+0.999` | `53.34, 60.70, 73.59` |
| `Timing_Jitter_Null_H6` | `2461414.8288139`, `2461546.5887565` | `55.32, 59.10, 66.26` | `3060.50, 1776.22, 3493.16` | `+0.543` | `2129.35, 2411.10, 4390.23` |
| `Fixed_Radica_sine` | `2461414.8283978`, `2461546.5890908` | `6.86, 7.86, 9.63` | `47.05, 34.94, 61.84` | `+0.648` | `42.66, 75.03, 92.66` |
| `Rival_data_peak_sine` | `2461414.8262845`, `2461546.5871183` | `13.28, 10.59, 11.06` | `176.36, 133.43, 112.15` | `+0.949` | `134.27, 115.26, 122.29` |
| `Rival_literal_0p300_sine` | `2461414.8263080`, `2461546.5871599` | `13.19, 10.45, 10.94` | `173.90, 130.58, 109.21` | `+0.948` | `131.63, 112.47, 119.77` |
| `H2_fixed_8p997d_3D` | `2461414.8284059`, `2461546.5889061` | `13.13, 11.61, 15.99` | `172.39, 129.21, 134.90` | `+0.847` | `200.20, 153.17, 255.56` |

**Operational Pre-Unblinding Protocol & Consistent `sigma_cal^2` Marginal Rule (`p2_bundle_v6_frozen_2026-12-18`):** No JWST observing program is currently scheduled or assigned for E44, E48, or E55, and no independent reduction team has been contracted or assigned yet. This protocol defines an open, pre-access test rule for future public or coordinated observations. If exactly one of E44 or E48 is obtained and passes usability criteria, immediately score the surviving epoch's 1D marginal LPD using S_ii = C_M,ii + sigma_obs,i^2 + sigma_cal^2 (including the 1D 3-component mixture marginal; any documented common calibration uncertainty sigma_cal applies to the surviving measurement) strictly as an INTERIM diagnostic (never double-counted). Once designated backup E55 (2028-01-06, JWST elong 114.97 deg) is observed and passes usability criteria, the pre-frozen bivariate pair (survivor, E55) - using the exact 2x2 submatrix archived in backup_pair_E44_E55 or backup_pair_E48_E55 of each comparator and mixture component - REPLACES (E44, E48) as the primary bivariate test statistic. If NEITHER E44 nor E48 is obtained or passes usability criteria, explicitly record that no pre-specified two-epoch prospective test exists within this freeze (if E55 alone is later obtained and usable, score it strictly as a single-epoch 1D marginal diagnostic only). All single-epoch marginals and survivor scores use **`S_ii = C_M,ii + sigma_obs,i^2 + sigma_cal^2`** consistently with the joint covariance `S = C_M + diag(sigma_obs^2) + sigma_cal^2 * ones(2,2)` (synthetic unit test at pooled mean `+(10, -10) s`, `sigma_obs=(8, 10) s` on `E44/E48`: at `sigma_cal=0 s`, exact mixture joint `-8.433119`, pooled marginal `-7.928444`, mixture marginal `-7.913828`; at `sigma_cal=5 s`, exact mixture joint `-8.451439`, pooled marginal `-7.980610`, mixture marginal `-7.972367`; all 3 pairs exercised with zero future data). Exact dynamically computed separations: `H1_multimode` minus `Rival_data_peak_sine` is **`+3.33 / +3.26 min`** (`E44 / E48`), minus `Rival_literal_0p300_sine` is **`+3.30 / +3.20 min`**, minus `Fixed_Radica_sine` is **`+17.36 / +25.38 s`**, and `H5b_b_circ_3D` minus `H1_multimode` is **`-4.11 / -4.98 / -10.22 s`** (`E44 / E48 / E55`). Full visit-usability (including single-detector eligibility & flagged out-of-transit interruption masking), time-standard, shared-calibration, and fixed-order reporting rules are sealed in `outputs/prospective_scoring_protocol.json`.

## 7. Residual Dip Non-Detection (`B . E2 . [NULL]`) and Restricted Synthetic Blind-Gate Benchmark

- **Single-Visit GP-Covariance Residual Dip Scan (`B . E2 . [NULL]`):** Across all 16 primary residual streams (`3105` eligible box templates, widths `0.75 / 1.50 / 2.40 h`, `|t_c| >= 0.25 h`), the maximum observed dip is **`SNR = 2.92 < 5.0`** (`E21 NRS2`), median 2-hr GP error `16.60 ppm`, nominal single-visit `5-sigma` scale `0.441 R_earth`. **Covariance Floor Disclosure:** `single_visit_dip_scan_and_completeness` applies lower guards `amp >= 0.20*sig_oot`, `sigw >= 0.65*sig_oot`, and `rho >= 300 s` (active on 4 streams: E11 NRS1 (fitted 166.0s -> 300.0s), E21 NRS1 (fitted 290.0s -> 300.0s), E26 NRS1 (fitted 160.0s -> 300.0s), E26 NRS2 (fitted 178.1s -> 300.0s)); removing the `300 s` `rho` floor yields **`SNR = 2.92 < 5.0`** (`E21 NRS2`). Empirical GLS-projected recovery across 120 prograde tangent-projected tracks gives `0.0%` at `0.33 R_earth` (stacked limit permanently withdrawn), `96.7%` (`>= 1` visit) at `0.65 R_earth`, and `99.2%` (`>= 2` visits) at `0.80 R_earth`.
- **Restricted Synthetic Fixed-Radica Blind Gate (`n = 24` trials/pop; injected truth = `H5b_c_9p21d_b_circular`):** Restricted controlled synthetic fixed-Radica blind gate (1 preferred stream/visit, median-cadence bin-integrated white refits at fixed a/R*, nominal errors, two proxy colors); NOT an end-to-end dual-detector GP replay and cannot calibrate that fuller pipeline.
  - **3D BIC leader (`H5b_c_9p21d_b_circular`) TTV + GP noise:** `24/24` passed (`95% Clopper-Pearson CI [85.8%, 100.0%]`; median `chi2_red_all = 55.7`, median `R^2_Radica = 97.3%`, median color `chi2_red = 0.84`).
  - **Null (0 TTV) + GP noise:** `0/24` passed (`95% Clopper-Pearson CI [0.0%, 14.2%]`; median `chi2_red_all = 1.1`, median `R^2_Radica = 25.5%`, median color `chi2_red = 0.63`).
  - **Unmodeled nonlinear instrumental drifts + GP noise:** `0/24` passed (`95% Clopper-Pearson CI [0.0%, 14.2%]`; median `chi2_red_all = 2.3`, median `R^2_Radica = 30.2%`, median color `chi2_red = 0.39`).
  - **Physically bounded chord-occulted starspots + GP noise:** `0/24` passed (`95% Clopper-Pearson CI [0.0%, 14.2%]`; median `chi2_red_all = 1.7`, median `R^2_Radica = 27.7%`, median color `chi2_red = 0.62`).

## 8. Publication Figures

- `figures/fig1_k218b_jwst_timing_and_3d_dynamics.png`: (a) 9-visit JWST `O-C` with recovered `H5b` BIC-leader trace and **conditional 3-mode 90% range (120 draws, 40/mode)**; (b) E21/E22 dual-detector & common `2.89-3.06 um` light curves; (c) frequency spectrum with all three blind-search FAR rates.
- `figures/fig2_passbands_morphology_and_controls.png`: (a) 7-visit 4-band wavelength consistency (visit-offset to eliminate error-bar overprinting); (b) measured ingress/egress co-motion with explicit shared-conditioning disclosure; (c) E21->E22 sensitivity & shared-geometry matrix.
- `figures/fig3_3d_joint_rivals_rv_and_2027_forecasts.png`: (a) Comparable `N = 178` `Delta BIC` referenced to recovered `H5b` (`1028.37`, annotated with its opposing flux `Delta chi2 = +68`), plus `C4` uncoupled-phase control and `H6` jitter null; (b) 164-RV fixed-jitter period scan labeling `H5b at joint BIC minimum`; (c) frozen `E42..E55` forecasts clearly labeling `E42`/`E43` as past context (Nov-Dec 2026) clear of the left spine and `+3 min` tick, showing JPL Horizons `-170` FOR windows and `H5b` offsets.
- `figures/fig4_dip_completeness_and_matched_injections.png`: (a) Empirical single-visit dip recovery (offset endpoints showing both CI bars); (b) 4-population restricted synthetic fixed-Radica blind gate (`H5b` injected; percentage ticks end at 100%, upper axis limit 130 for label clearance).
