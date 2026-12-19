# False Flood Detections Along Permanent-Water Margins Under Imposed Sentinel-2 Displacements

Official code, fixed split manifest, regression test suite, and archived evaluation CSV tables accompanying the manuscript:

> **False flood detections along permanent-water margins under imposed Sentinel-2 displacements**
> Jie Lei, School of Electrical and Computer Engineering, Jilin Jianzhu University, Changchun 130118, China

## Repository Contents

- `src/mst_flood/`: Core PyTorch model configurations (`M0`–`M6`: post-event SAR U-Net, bi-temporal SAR U-Net, gated dual-stream U-Net, and early-fusion ResNet-34 U-Net), whole-tile phase-correlation alignment with no learnable parameters (`PhaseCorrAlign`), zero-padded bilinear optical shift simulator (retaining an output pixel only when every contributing source pixel lies inside the tile and is optically valid), 8-connected boundary-$F_1$ and shoreline-distance metrics, `GEOID-Flood` v1.1 loader, and WGS84 ellipsoidal `Sen1Floods11` evaluator.
- `configs/clean_manifest.json` and `configs/clean_manifest.sha256`: Component-disjoint `GEOID-Flood` v1.1 split manifest (archive CRLF file SHA-256 `28f8800ed3f6f3eea385bdf719e291ef5c960bc09abce6524e450cd782ed83ff`; LF-normalised SHA-256 `8e77b597e43112576da15f217c4c689ea616ffcf2becb478cabe05c2e6df6ef8`). To keep both published checksums invariant, internal JSON keys (`retrospective_pilot` for excluded preliminary-development components, `gateway` for the small local development subset, `historically_exposed_emsrs`, and `role_summary`) are retained as archived. Note that `role_summary.n_emsr_events` counts unique `EMSR` activations across all component members prior to eligibility filtering, whereas Table S1 in the Supplemental Online Material counts unique `EMSR` activations represented by the eligible tiles in each pool.
- `results/full_benchmark/paper_artifacts/`: Archived per-tile evaluation CSV hierarchy (see [RELEASE_NOTES.md](RELEASE_NOTES.md)):
  - `final_test_spatial/`: 20 held-out spatial components, 32 `EMSR` activations, 44 acquisition groups, 74 tiles × 7 model configurations × 3 seeds (`42, 1042, 2042`), plus the external `Sen1Floods11` total-water evaluation table (`sen1floods11_total_water_appendix.csv`, filename preserved for archive compatibility; `n_tiles = 90`, `n_valid_tiles = 88`, `n_iou_tiles = 85–86`, WGS84 ellipsoidal pixel areas).
  - `final_test_temporal_2026/`: February–April 2026 out-of-time holdout (4 components, 4 unseen activations `EMSR866`, `EMSR868`, `EMSR870`, `EMSR871`, 7 acquisition groups, 16 tiles).
- `scripts/`: Training, evaluation, statistical analysis, manifest construction, and figure-generation scripts:
  - `compute_final_stats.py`: Pure-CPU script that checks CSV aggregation consistency (max absolute difference `< 3 × 10^-14`), checks zero paired shift change for SAR-only controls (`M0`, `M5`), validates external `Sen1Floods11` denominators (`90/88`, positive nonempty-union count for every finite IoU), and recomputes all paired 50,000-draw cluster-bootstrap CIs, exact conditional Wilcoxon $p$-values, and Holm-adjusted $q$-values reported in Tables 1–2 and Supplemental Tables S1–S3.
  - `generate_rsl_figures.py`: Generates all six *Remote Sensing Letters* figures (`fig1`–`fig5` and `fig6` -> Supplemental Figure S1) into `paper_rsl/figures/` and `paper_rsl/figures_separate/` tuned for 136 mm printed width. Figures 1–4 and Figure S1 render directly from repository code and archived CSVs; reproducing Figure 5 (`EMSR479-2-124`, native `520 × 520` raster maps with vector labels, scale bar, and north arrow) uses the openly available `EMSR479-2-124` tile from `GEOID-Flood` v1.1 on Hugging Face together with `M1_Dual_AlignOFF_JitterOFF_seed42.pt` (7.45 MB) and `normalizer_s2_s1post.json` (511 B) archived in GitHub Release [`v1.0-rsl`](https://github.com/Asukanaan/optical-sar-flood-misregistration/releases/tag/v1.0-rsl) (skipped gracefully when absent). (`generate_jars_figures.py` is retained for archive compatibility.)
  - `train_benchmark.py` and `evaluate_benchmark.py`: Multi-seed training and displacement-evaluation scripts for `GEOID-Flood` v1.1 and external `Sen1Floods11` total-water evaluation.
  - `build_clean_manifest.py` and `fetch_metadata_and_subset.py`: Manifest construction and byte-range SHA-256-verified `GEOID-Flood` v1.1 metadata/tile loader. The small subset-download mode in `fetch_metadata_and_subset.py` is not required to reproduce the paper; pass `--metadata-only` when fetching catalogues directly.
- `tests/`: 25 pure-CPU regression tests validating zero split leakage, 8-connected boundary-$F_1$ missing-data handling, sub-millimetre 60 m / 30 m distance tolerances, February–April 2026 temporal filtering, `Sen1Floods11` common-valid support and WGS84 ellipsoidal areas, external evaluation denominator/score checks, and phase-correlation edge cases. Without local development-subset imagery, 24 tests pass and 1 fixture-dependent test is skipped.

### Mapping Between Manuscript Labels and Code Identifiers

| Manuscript label | Code / archived identifier |
|---|---|
| `No-Warp` | `force_align_off` |
| `Est-Warp` | `force_align_on` |
| `Est-Warp (conf=1)` / `Est (c=1)` | `force_align_on_conf1` |
| `Known-Inverse` / `Known-Inv` | `known_inverse` |
| `M0` / `M5` | `M0_PostSAROnly` / `M5_BiTempSAROnly` |
| `M1` (`OFF`/`OFF`) | `M1_Dual_AlignOFF_JitterOFF` |
| `M2` (`Align-ON`/`Jitter-OFF`) | `M2_Dual_AlignON_JitterOFF` |
| `M3` (`Align-OFF`/`Jitter-ON`) | `M3_Dual_AlignOFF_JitterON` |
| `M4` (`Align-ON`/`Jitter-ON`) | `M4_Dual_AlignON_JitterON` |
| `M6` | `M6_ResNet34UNet` |
| Tables 1–2 / Tables S1–S3 | `final_stats.json` / `final_stats.md` |
| Figures 1–5 / Figure S1 | `fig1`–`fig5` / `fig6_temporal_and_sen1_transfer.pdf` |

## Quick Reproduction (CPU)

After installing dependencies in a CPU environment, running the test suite, statistical analysis, and figure regeneration takes roughly 1–2 minutes:

```bash
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# 1. Run the regression test suite (25 collected; 24 passed, 1 skipped without local imagery)
pytest -v

# 2. Check aggregation invariants (< 3e-14) and recompute Tables 1-2 and S1-S3 statistics
python scripts/compute_final_stats.py

# 3. Generate all RSL figures from code + archived CSVs (plus Fig. 5 when release assets + tile are placed locally)
python scripts/generate_rsl_figures.py
```

Running `python scripts/compute_final_stats.py` writes `results/full_benchmark/final_stats.json` and `results/full_benchmark/final_stats.md` containing every reported component mean, acquisition sum, paired 95% bootstrap CI, exact Wilcoxon $p$-value, and Holm-adjusted $q$-value.

## Rebuilding the Split Manifest and Running Full Evaluation

Use the supplied manifest (`configs/clean_manifest.json`) for all reported experiments. A fresh rebuild from `GEOID-Flood` v1.1 catalogues reproduces the published LF-normalised SHA-256 (`8e77b597e43112576da15f217c4c689ea616ffcf2becb478cabe05c2e6df6ef8`):

```bash
python scripts/build_clean_manifest.py --verify-published
```

To run inference with downloaded `GEOID-Flood` v1.1 tiles, trained checkpoints, and a `Sen1Floods11` archive, pass `--eval-split` explicitly (`--eval-split` is required):

```bash
# Spatial holdout (20 components, 74 tiles) + external Sen1Floods11 total-water evaluation
python scripts/evaluate_benchmark.py \
  --eval-split final_test_spatial \
  --data-dir /path/to/geoid_clean \
  --out-dir /path/to/checkpoints_and_normalizers \
  --sen1-tar /path/to/sen1floods11_v1_1.tar.gz

# February-April 2026 out-of-time holdout (4 components, 16 tiles)
python scripts/evaluate_benchmark.py \
  --eval-split final_test_temporal_2026 \
  --data-dir /path/to/geoid_clean \
  --out-dir /path/to/checkpoints_and_normalizers
```

## Public Datasets

All satellite imagery and reference labels are distributed by their original authors:
- **GEOID-Flood v1.1** (CC BY 4.0): Chiriaco et al. (2026), arXiv:2608.02315, Hugging Face revision [`links-ads/geoid-flood` (tree/v1.1)](https://huggingface.co/datasets/links-ads/geoid-flood/tree/v1.1).
- **Sen1Floods11**: Bonafilia et al. (2020), IEEE/CVF CVPRW, pp. 835–845, DOI: `10.1109/CVPRW50498.2020.00113`.

## License

The [MIT License](LICENSE) covers the repository software. The source datasets retain their respective licenses (`GEOID-Flood` v1.1: CC BY 4.0; `Sen1Floods11`: original dataset license).
