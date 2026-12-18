# Red-Team Pre-Release Forensic Audit (K2-18 b / K2-18 c, p2_bundle_v6)

**Overall Internal Self-Audit Status:** `PASS (15/15 internal boxes passed; Box 16 EXTERNAL)`  
Programmatically rendered from `outputs/forensic_results_v6.json` and the bundle CSVs. Every internal opening disposition row AND every checklist status for Boxes 1-15 is strictly gated on ALL 15 live measured internal predicates (flipping ANY internal predicate to `False` withholds all affirmative opening pass labels and renders the actual measured values). Multi-archive custody, native PNG visual inspection, and Box 16 network-blocked dual cold replay are honestly attributed to `EXTERNAL` verification. Prior immutable archives `p2_bundle/` (R1), `p2_bundle_v2/` (R2), `p2_bundle_v3/` (R3), `p2_bundle_v4/` (R4), and `p2_bundle_v5/` (R5) remain 100% unmodified.

## 1. Conditional Disposition of Round 5 Audit Items (`ASTRA_AUDIT_K218B_TTV_R5.md` §9)

| R5 Item | Action Implemented | Status (Conditional) | Measured Evidence |
|---|---|:---:|---|
| **§9.1 Measured-value failure evidence & unanimous opening gating** | All 15 internal booleans govern opening disposition (zero affirmative opening pass labels if any Box 1-15 fails); measured values rendered dynamically for Gate V0++ hits, synthetic counts, HST extrema labels, controls & `H6` inequality | `VERIFIED` | `internal=15/15`, `o006_hits=0/0/0`, `synth=24/24,0/24,0/24,0/24`, `HST=118.0(H1b)..167.2(H1_opt)` |
| **§9.2 Predicates matched to claims (Boxes 1-15)** | Strict 64-hex SHA-256 & target IDs (Box 1); HTTP `200` on all 3 `o006` queries + GitHub PRs (Box 2); non-null finite `0.0 ms` NRS1/NRS2 clocks (Box 3); exact bound-hit stream ID (Box 4); unique control IDs & recomputed deltas (Box 11); exact 10k FAR draw counts (Box 8) | `VERIFIED` | `hex=9/9,9/9`, `o006_http=200/200/200`, `clocks_na=0/0`, `rho_lo=E26 NRS1 (primary)`, `ctrl_uniq=5/5`, `ctrl_err=0.00e+00` |
| **§9.3 GFM table cell integrity & R4 §11.1/§11.2 continuity** | Replaced unescaped vertical-bar norm notation with `norm2(C)` / `norm2(Cn)` + automated GFM cell-count check in renderer & `verify_offline.py`; preserved exact R5 frozen `3x3` covariances, rank-2 `Linear`, `H6` `1e-11` guard & `sigma_cal` rules | `VERIFIED` | `lin_rank2=True` (`norm2(Cn)=1.27e-13`), `fullPD=13/13`, `pairPD=42/42`, `obsPD=14/14`, `H6_err=1.82e-12 < 1e-11 s^2`, `unit_finite=True`, `diag_match=True` |
| **§9.4 Preserve all 5 prior seals, visual check & dual cold replay** | Prior `p2_bundle/`..`p2_bundle_v5/` untouched; frozen forecasts preserved in `p2_bundle_v6_frozen_2026-12-18`; fresh Gate V0++ `2026-12-18T22:28:55Z`; native PNG inspection & dual cold replay verified externally | `EXTERNAL` | Verified externally by `26_seal_and_dual_cold_replay_v6.py`, `verify_offline.py --check-manifest`, and native visual review |

## 2. 16-Box Pre-Release Forensic Checklist (Tightened Traceable Predicates)

| # | Check | Measured Status | Quantitative Evidence |
|---:|---|:---:|---|
| 1 | Exact target, unique 9 epochs & 64-hex raw SHA-256 receipts | `PASS` | `K2-18 b` (`K2-18`), `EPIC 201912552`, `TIC 388804061`, `Gaia DR3 3910747531814692736`; `9/9` unique epochs; hex64 `x1d=9/9`, `whtlt=9/9` |
| 2 | Archived pre-seal Gate V0++ receipt (offline check) & prior-art credit | `PASS` | Pre-seal `2026-12-18T22:28:55Z`: Zenodo `o006` HTTP `200/200/200` & hits `0/0/0`, arXiv/Wu/Zenodo24445815 HTTP `200/200/200`, SkyDex local `OK` & GitHub `200` / PRs `200` (`0` K2-18 PRs) |
| 3 | Per-detector BJD_TDB clocks (`JWST-STScI-009452`) | `PASS` | Offline: `9/9` finite TDB offsets, NRS1 max `0.0 ms` (`0` missing), NRS2 max `0.0 ms` (`0` missing of `7`); external Horizons `-170`: `< 1.94 ms` 27 INT_TIMES / `< 2.11 ms` 48 WHTLT |
| 4 | Median-cadence bin-integrated GP (`23/23` converged, `status=0`) | `PASS` | `23/23` `gp_success=True`, `23/23` `status=0`, `1` lower-bound hit(s): `E26 NRS1 (primary)` |
| 5 | Simultaneous 4-stream shared-geometry flux fit & `H5b` conflict | `PASS` | `E21/E22` `lambda=0.5`: `b=0.6168+/-0.0067`, `step=+135.33+/-6.54 s`; `H5b` `+67.94` vs `H1_opt` `+3.66` / `H1_alt` `+7.95` |
| 6 | Single-grating & separated 7-visit common-wavelength grids | `PASS` | G395H-only (5 vis) `167.75/3`; common-band rebinned (7 vis) `125.77/5` vs un-rebinned 60-s (7 vis) `127.82/5` |
| 7 | Intra-grating color & half-transit morphology | `PASS` | 7 visits x 4 bands `chi2=16.15/21` (`p=0.76`); ingress/egress `r=+0.991` (shared conditioning noted) |
| 8 | Local fixed-prior vs blind 3-family frequency-search FAR | `PASS` | Fixed Radica `R^2=95.37%`, `9!` perm `p=0.00067`; 1999-grid FARs (`10000/10000/10000` draws) `3.22% / 6.71% / 4.16%` |
| 9 | Conditional train-only retrospective holdout (`E0..E22 -> E26,E32`) | `PASS` | Empirical `[0.25,0.35]` window (`7` train): Radica `lnL=-8.14` vs train-only rival (`f=0.29300`) `-45.89` vs linear `-29.10` |
| 10 | Sealed 3D/4D search driver, Row 91 recovery & ledger match | `PASS` | `142/142` valid rows; Row `91` (`BIC=1028.52`) -> Row `133` (`BIC=1028.37`, global `N=178` min); `ledger_match=True` |
| 11 | Independent-phase causal controls (`C1..C5`, `k=14..17`) | `PASS` | `n=5` (`5` unique IDs, `k=[14,15,15,16,17]`, `max_dBIC_err=0.00e+00`); `C4` `dBIC=+12.77` vs `H5b` (`+6.93` vs `H1_alt`) -> Claim 2b **`S . E1 . [PHYS]`** |
| 12 | Verified multi-thousand-orbit dynamical stability (exact expected set) | `PASS` | `10,000`-orb VODE (4): `H1_alt_10000_VODE, H1_opt_10000_VODE, H1b_10000_VODE, H5b_10000_VODE`; `5,000`-orb DOP853 (3): `H1_alt_5000_DOP853, H1_opt_5000_DOP853, H5b_5000_DOP853`; offline `1,500`-orb `H5b_c_9p21d_b_circular` row `133` (`survived=True`) |
| 13 | Historical HST tension (all 4 external states) & distinct `N=185` `H7` | `PASS` | Unresolved tension across all 4 external states (`chi2_HST7=118.0 to 167.2`, min `H1b`, max `H1_opt`); distinct `N=185` `H7` `BIC_185=1201.11` |
| 14 | Rank-2 `Linear`, `H6` `1e-11` guard, `42/42` pairs & `sigma_cal` tests | `PASS` | `Linear` rank-2 PSD `=True` (`norm2(Cn)=1.27e-13`), `fullPD=13/13`, `pairPD=42/42`, `obsPD=14/14`, `H6 err=1.82e-12 < 1e-11 s^2`, `sigma_cal=(0,5)s` `finite=True`, `diag_match=True` |
| 15 | Residual dip null (`B.E2.[NULL]`) & all 4 synthetic populations | `PASS` | Max dip `SNR=2.92 < 5.0` (no-300s-floor `2.92 < 5.0`); synthetic gate: signal `24/24`, GP_NULL `0/24`, DRIFT_RAMP `0/24`, SPOT_REALISTIC `0/24` |
| 16 | Network-blocked dual cold replay & byte-exact seal | `EXTERNAL` | Verified externally by `verify_offline.py --check-manifest` and dual cold replay harness (`LIVE == coldA == coldB`); never self-asserted inside a single `reproduce_all.py` run |

## 3. Candid Remaining Limitations (Why Claim 2b Stays `S . E1 . [PHYS]`)

1. **BIC vs flux-shape conflict inside the `9.21 d` basin:** Recovered circular-`b` `H5b` (`BIC = 1028.37`) beats eccentric `H1_alt` (`1034.20`) on the `N = 178` summary objective while costing `Delta chi2 = +67.94` in the simultaneous E21/E22 flux shape test (`b = 0.6685` vs `0.6168`). Resolving this requires a joint pixel/flux + RV dynamical fit with stellar-radius uncertainty propagation.
2. **Dynamical phase-locking is not uniquely proven over an uncoupled `~9.21 d` coincidence:** Control `C4` (`k = 16`) remains competitive, and local optimization continuations from finite-budget TRF stops shift individual BICs by several units.
3. **Non-converged conditional MCMC:** The 12 chains condition on fixed per-mode MLE jitters and do not mix across curved 10-12D valleys (`max Rhat = 2.92-3.34`, `min IMS ESS = 5.12-5.23`); all forecast intervals are conditional finite-sample sensitivity summaries, not calibrated posterior probabilities.
4. **Unresolved 2015-2017 HST WFC3 timing tension:** Published Tsiaras+2019 timings disagree strongly with backward integrations of all tested 3D `9.21 d` states (`chi2_HST7 = 118.0 to 167.2`, min `H1b`, max `H1_opt`) and require independent pixel-level WFC3 re-extraction.
5. **Photometric, synthetic & observational scope:** Light-curve fits use a median-cadence bin-width approximation with fixed stellar parameters; the 4-population synthetic gate is a restricted 1-stream/visit white-refit benchmark; and `E44`/`E48`/`E55` are unscheduled future dates with no assigned independent reducer or third-party registration yet.
