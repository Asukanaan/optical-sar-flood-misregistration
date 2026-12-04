# Changelog: Internal v1 Archive to Published v2 Evaluation Release

All results, tables, statistical tests, and figures reported in the manuscript were computed exclusively from the archived **v2** CSV hierarchy under `results/full_benchmark/paper_artifacts/` (`final_test_spatial/` and `final_test_temporal_2026/`).

## Summary of Changes Between Internal v1 and Published v2

Relative to an earlier internal v1 archive (retained offline and not distributed in this release), the v2 release incorporated a full code-audit remediation pass prior to re-running blind inference and aggregation:

1. **8-Connected Interior Boundary F1 (`src/mst_flood/metrics.py`)**: Replaced 4-connected contour extraction with 8-connected (`3 x 3`) interior erosion on both class masks and the valid interior (`valid_inner`), preventing diagonal nodata edges from entering `Perm_Boundary_F1_30m` and `Flood_Boundary_F1_30m`.
2. **Consistent Sub-Millimeter Distance Tolerance (`DISTANCE_TOL_M = 1e-4 m`)**: Guarded the 60 m nodata exclusion zone, 60 m shoreline mask, 7 distance bands, and 30 m Boundary F1 against floating-point roundoff on nominal 10 m UTM grids.
3. **Optical Resampling and Alignment Support (`src/mst_flood/shift_sim.py`, `src/mst_flood/alignment.py`)**: Enforced zero-filled bilinear resampling requiring all contributing source pixels to lie inside the tile and be optically valid (`mask > 0.5`), enforced 5 x 5 valid optical support for Sobel gradients in `PhaseCorrAlign`, and added explicit flat/all-cloud abstention.
4. **Common Valid Support and Half-Precision Safety (`src/mst_flood/data.py`)**: Standardized common pre-event and post-event dual-polarization SAR validity (`require_common_pre=True`) across all models on `GEOID-Flood` and guarded tensor caching against `float16` overflow/underflow.
5. **Pure Feb–Apr 2026 Temporal Holdout Filtering (`scripts/run_colab_account2_stress_transfer.py`)**: Filtered `final_test_temporal_2026` strictly to the `geoid-flood-heldout` tree with 2026 post-event SAR and delineation dates, removing four historical 2018 `EMSR277` tiles that had shared a connected component in v1 and retaining the four pure-2026 activations (`EMSR866`, `EMSR868`, `EMSR870`, `EMSR871`; 16 tiles, 7 snapshots).
6. **External `Sen1Floods11` Support and WGS84 Row-Integrated Area (`src/mst_flood/sen1.py`)**: Replaced nominal constant pixel areas with exact row-integrated WGS84 ellipsoidal pixel areas, enforced joint label + finite VV + finite VH support (88 valid chips; 85–86 nonempty-union IoU chips per seed), and recorded `n_tiles`, `n_valid_tiles`, and `n_iou_tiles`.
7. **Same-Mode 0 px Baseline for Newly Induced Commission**: Computed newly induced permanent-water false positives (`new_perm_fp_px`) relative to each alignment mode's own `0 px` baseline, ensuring strictly zero newly induced commission at `0 px` across all four `M1` modes.

## Provenance Note

Because items (2)–(4) above affect valid pixel support (`valid_px`) and optical resampling near tile edges and cloud gaps in addition to boundary scoring (item 1), the v2 release also changes valid support and some model predictions relative to v1 (including direction-level counts where valid support is unchanged). The archived v2 tables are the source of all reported estimates. The available records do not isolate the cause of each historical v1-to-v2 change. All published statistics and figures were computed exclusively from the self-consistent v2 CSV tables verified to `< 3e-14` maximum hierarchy reconciliation error.
