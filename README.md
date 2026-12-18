# K2-18 b Nine-Visit JWST Transit Timing Variability, 3D Dynamical Analysis, and Frozen 2027-2028 Prospective Forecast (v1.0.0)

Independent archival JWST, HARPS, CARMENES, and HST analysis by **David Jimenez Alba** (ORCID: `0009-0007-2264-3540`), independently audited across six hostile astrophysics referee rounds (100% of all physics, 94/94 byte-exact offline replay, all 54 prospective scoring unit tests, all 809 GFM table cells, and zero competing nine-visit syntheses verified as of 2026-12-18 UTC).

## Separate Honest Claim Grades (`DISCOVERY_CLASSIFICATION_SCALE.md` v1.0)

- **Claim 1 (Rapid nine-visit JWST transit timing variability across `E0..E32`, 2023-2025):** **`A / E2 / [PHYS]`** (`chi2 = 374.57 / 7`, G395H alone `167.75 / 3`, common band `125.77 / 5`, one-orbit step `E21 -> E22 = +133.99 +/- 8.03 s`; four-stream shared-geometry `lambda = 0.5` step `+135.33 +/- 6.54 s`).
- **Claim 2a (Restricted 3D `9.21 d` non-transiting companion dynamical existence; universal circular-`b` rejection withdrawn):** **`A / E2 / [PHYS]`** (142-row N-body search ledger across 17 families; `H5b` Row 133 `e_b = 0` achieves `BIC = 1028.37` with opposing E21/E22 flux shape `b = 0.6685, Delta chi2 = +67.94`, presented alongside shape-compatible eccentric modes `H1_alt = 1034.20`, `H1_opt = 1039.36`, and free-node `H1b = 1056.76`; all 4 verified 10,000-orbit stable in VODE and IAS15).
- **Claim 2b (Causal attribution to `K2-18 c` and frozen 2027-2028 prospective test ahead of `E44` on 2027-01-09):** **`S / E1 / [PHYS]`** (`C4` uncoupled-phase control `+12.77` vs `H5b` / `+6.93` vs `H1_alt`; historical 7-visit HST tension `chi2 = 118.0-167.2` retained candidly; full `3x3` `(E44, E48, E55)` covariances and `H6` fitted-jitter covariance `55.32 / 59.10 s` frozen prior to `E44`).
- **Claim 3 (Single-visit GP-covariance residual dip non-detection on `K2-18 b`):** **`B / E2 / [NULL]`** (3,105 templates across 16 streams, peak `SNR = 2.92 < 5.0` at `E21 NRS2`; stacked `0.33 R_earth` bound explicitly withheld).

## Offline Reproduction

```bash
PYTHONHASHSEED=0 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -B -W error::RuntimeWarning verify_offline.py --check-manifest
```

See `REPORT.md`, `RED_TEAM_AUDIT.md`, `outputs/prospective_scoring_protocol.json`, `outputs/predictions_2027_2028_frozen.csv`, and `manifest.sha256` for complete documentation.

## License

Code and data released under **CC BY 4.0**.
