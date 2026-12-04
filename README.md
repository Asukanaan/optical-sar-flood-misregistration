# False Flood Detections Along Permanent-Water Margins Under Imposed Sentinel-2 Displacements

Official code, SHA-256-locked split manifest, unit tests, and archived v2 blind evaluation CSV tables accompanying the manuscript for *Journal of Applied Remote Sensing* (SPIE):

> **False flood detections along permanent-water margins under imposed Sentinel-2 displacements**
> Jie Lei, School of Electrical and Computer Engineering, Jilin Jianzhu University, Changchun 130118, China

---

## Repository Contents

- `src/mst_flood/` — Core PyTorch model configurations (`M0`–`M6`: post-SAR U-Net, bi-temporal SAR U-Net, gated dual-stream U-Net, early-fusion ResNet-34 U-Net), parameter-free whole-tile phase-correlation alignment (`PhaseCorrAlign`), zero-padded bilinear optical shift simulator (retaining pixels only when every contributing source pixel lies inside the tile and is optically valid), 8-connected boundary-$F_1$ and shoreline-distance metrics, `GEOID-Flood` v1.1 loader, and WGS84 ellipsoidal `Sen1Floods11` evaluator.
- `configs/clean_manifest.json` & `configs/clean_manifest.sha256` — Leakage-free, component-disjoint `GEOID-Flood` v1.1 benchmark split manifest (file SHA-256 `28f8800ed3f6f3eea385bdf719e291ef5c960bc09abce6524e450cd782ed83ff`; LF-normalized `8e77b597e43112576da15f217c4c689ea616ffcf2becb478cabe05c2e6df6ef8`).
- `results/full_benchmark/paper_artifacts/` — Complete archived **v2** blind evaluation CSV hierarchy (see [CHANGELOG_v2.md](CHANGELOG_v2.md)):
  - `final_test_spatial/` — 20 held-out spatial components, 32 EMSRs, 44 acquisition snapshots, 74 tiles × 7 model configurations × 3 seeds (`42, 1042, 2042`), plus `sen1floods11_total_water_appendix.csv` (`n_tiles = 90`, `n_valid_tiles = 88`, `n_iou_tiles = 85–86`, WGS84 ellipsoidal pixel area).
  - `final_test_temporal_2026/` — Pure February–April 2026 out-of-time holdout (4 components, 4 unseen activations `EMSR866`, `EMSR868`, `EMSR870`, `EMSR871`, 7 snapshots, 16 tiles).
- `scripts/` — Training, blind evaluation, statistical reconciliation, manifest construction, and vector figure generation:
  - `run_v2_final_stats.py` — Pure-CPU script that verifies all CSV hierarchy reconciliation invariants (max absolute diff `< 3 × 10^-14`), checks zero paired shift change for pure-SAR controls (`M0`, `M5`), and reproduces all Tables 1–5 paired 50,000-draw cluster-bootstrap CIs, exact conditional Wilcoxon $p$-values, and Holm-adjusted $q$-values.
  - `generate_jars_figures.py` — Regenerates manuscript vector figures directly from repository code and archived CSVs (Figures 1, 2, 3, 4, and 6). Replaying Figure 5 (`EMSR479-2-124`) additionally requires the trained `M1` seed-42 checkpoint, `results/full_benchmark/normalizer_s2_s1post.json`, and the source `EMSR479-2-124` GeoTIFF rasters (skipped gracefully when absent).
  - `run_colab_account1_benchmark.py` & `run_colab_account2_stress_transfer.py` — Multi-seed training and blind stress-test / external-transfer evaluation drivers.
  - `build_clean_manifest.py` & `fetch_metadata_and_subset.py` — Manifest construction and byte-range SHA-256-verified `GEOID-Flood` v1.1 metadata/tile downloader (pilot download mode in `fetch_metadata_and_subset.py` is retained for historical provenance only; always pass `--metadata-only` when rebuilding the frozen manifest).
- `tests/` — 25 pure-CPU regression tests validating zero split leakage, 8-connected boundary-$F_1$ nodata guards, sub-millimeter 60 m / 30 m distance tolerances, pure-2026 temporal filtering, `Sen1Floods11` common-valid support and WGS84 ellipsoidal areas, external appendix denominator/score validation, and phase-correlation edge cases. In a clean environment without local imagery fixtures, **24 pass and 1 fixture-dependent test is skipped**.

---

## Quick Reproduction (CPU)

On a clean CPU environment after installing dependencies, running the test suite, statistical audit, and five-figure regeneration (Figures 1–4 and 6) takes roughly 76 s in total (observed clean CPU replay; replaying Figure 5 also requires the case imagery, normalization parameters, and the seed-42 `M1` checkpoint):

```bash
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# 1. Run the regression test suite (25 collected; 24 passed, 1 skipped without local imagery)
pytest -v

# 2. Verify all CSV reconciliation invariants (< 3e-14) and recompute Tables 1-5 statistics
python scripts/run_v2_final_stats.py

# 3. Regenerate manuscript vector figures (Figures 1, 2, 3, 4, and 6 from code + archived CSVs)
python scripts/generate_jars_figures.py
```

Running `python scripts/run_v2_final_stats.py` writes `results/full_benchmark/v2_final_stats.json` and `results/full_benchmark/v2_final_stats.md` containing every reported component mean, acquisition sum, paired 95% bootstrap CI, exact Wilcoxon $p$-value, and Holm-adjusted $q$-value.

---

## Frozen Manifest Rebuild and Full Evaluation Drivers

Use the supplied manifest (`configs/clean_manifest.json`) for all reported experiments. A rebuild from raw `GEOID-Flood` v1.1 catalogs must reproduce the published LF-normalized SHA-256 (`8e77b597e43112576da15f217c4c689ea616ffcf2becb478cabe05c2e6df6ef8`) before training or evaluation:

```bash
# Single-step cold-start rebuild (downloads v1.1 catalogs, derives the historical pilot
# exclusion list automatically when absent, and verifies exact LF-normalized SHA-256)
python scripts/build_clean_manifest.py --verify-published
```

To run full blind evaluation with downloaded `GEOID-Flood` v1.1 tiles, trained checkpoints, and `Sen1Floods11` archive (`run_colab_account2_stress_transfer.py` defaults `--eval-split` to `gateway_dev` for legacy safety; pass the target blind split explicitly):

```bash
# Blind spatial holdout (20 components, 74 tiles) + external Sen1Floods11 appendix
python scripts/run_colab_account2_stress_transfer.py \
  --eval-split final_test_spatial \
  --data-dir /path/to/geoid_clean \
  --out-dir /path/to/checkpoints_and_normalizers \
  --sen1-tar /path/to/sen1floods11_v1_1.tar.gz

# Pure Feb-Apr 2026 out-of-time holdout (4 components, 16 tiles)
python scripts/run_colab_account2_stress_transfer.py \
  --eval-split final_test_temporal_2026 \
  --data-dir /path/to/geoid_clean \
  --out-dir /path/to/checkpoints_and_normalizers
```

---

## Public Datasets

All satellite imagery and reference labels are publicly distributed by their original authors:
- **GEOID-Flood v1.1** (CC BY 4.0): Chiriaco et al. (2026), arXiv:2608.02315, Hugging Face revision [`links-ads/geoid-flood` (tree/v1.1)](https://huggingface.co/datasets/links-ads/geoid-flood/tree/v1.1).
- **Sen1Floods11**: Bonafilia et al. (2020), IEEE/CVF CVPRW, pp. 835–845, DOI: `10.1109/CVPRW50498.2020.00113`.

## License

The [MIT License](LICENSE) covers the repository software. The source datasets retain their respective licenses (`GEOID-Flood` v1.1: CC BY 4.0; `Sen1Floods11`: original dataset license).
