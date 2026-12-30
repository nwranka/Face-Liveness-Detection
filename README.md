# Face Liveness Detection with 3D-Mask Rejection (WMCA)

CSE425 / EEE474: Neural Networks Course Project — Department of Computer Science and Engineering, BRAC University.

## 1. Project Objective

This project implements a CNN-based **face presentation attack detection (PAD)** system that outputs a live score $s \in (0, 1)$ for each RGB face crop:

- $s$ closer to `1`: live (**bona fide**) presentation (`y = 1`).
- $s$ closer to `0`: spoof (**attack**) presentation (`y = 0`).
- Decision rule at a **frozen validation threshold** $\tau$: accept if $s \ge \tau$, reject if $s < \tau$.

The primary research goal is to evaluate whether a CNN trained for binary liveness detection rejects **3D-mask attacks** separately from 2D print and replay attacks, strictly following ISO/IEC 30107-3 reporting standards and identity-disjoint protocols.

### Research Questions Addressed
1. **RQ1:** On a held-out test set, what are the bona fide error (BPCER) and pooled attack error (APCER), and how do they move together as the threshold changes?
2. **RQ2:** When attacks are split by type, what fraction of 3D-mask presentations are still accepted as live ($\mathrm{APCER}_{\mathrm{3D}}$), compared with print and replay attacks from the same test set?
3. **RQ3:** After freezing the validation threshold, which failure mode dominates (live faces rejected vs. 3D masks accepted), and what visible cues appear behind actual error examples?

## 2. Dataset Source & Synthetic Augmented Benchmark

**Target Benchmark Taxonomy:** Wide Multi-Channel Presentation Attack (**WMCA** — A. George et al., *"Biometric Face Presentation Attack Detection with Multi-Channel Convolutional Neural Network,"* IEEE TIFS 15:42–55, 2019).

### Why This Run Uses a Procedural Augmented Synthetic Dataset
- Official Idiap WMCA access requires an institutional End-User License Agreement (EULA) signatory, which was unavailable for this course submission.
- To preserve full scientific transparency and strictly avoid recording private faces or fabricating numbers, `src/generate_synthetic_dataset.py` generates a deterministic, seeded **Synthetic-WMCA-RGB** benchmark (`seed = 42`) mirroring the exact WMCA attack taxonomy and 72-identity `grandtest` split:
  - **72 distinct synthetic subject identities** partitioned strictly disjointly: **24 `train` / 24 `val` / 24 `test`** (verified by `verify_identity_disjoint()` with zero overlap).
  - **720 multi-frame HDF5 clips (3,600 RGB frames at `112×112`)**: 240 clips / 1,200 frames per split (`300` bona fide, `900` attacks, including `380` 3D-mask frames per split across `rigidmask`, `flexiblemask`, and `papermask`).
  - Physically inspired RGB appearance cues with controlled overlap (3D Lambertian shading, skin pores, blur/glare on hard live samples, print halftone/flattening, screen moiré/glare, rigid/silicone mask specular sheen & eye-rim seams, folded paper facets, mannequin rigidity, and novelty glasses).
- The pipeline (`src/dataset.py`, `src/train.py`, `src/evaluate.py`, and `Face_Liveness_WMCA.ipynb`) remains **100% compatible** with the official Idiap WMCA RGB-only HDF5 release if access is later granted.

## 3. Dataset Protocol & Split Details

- **Official Protocol:** `grandtest` (known attack categories distributed across disjoint subject identities).
- **Published Benchmark Counts** (George et al., 2019 — **1,679 videos across 72 identities**):
  - `train`: 124 bona fide, 441 attacks (565 videos)
  - `dev` (validation): 108 bona fide, 449 attacks (557 videos)
  - `eval` (test): 115 bona fide, 442 attacks (557 videos)
  - Attack categories: `print` (200), `replay` (348), `rigidmask` (137), `flexiblemask` (379), `papermask` (71), `fakehead` (122), `glasses` (75).
- **Actual counts used in your run** are computed directly from the loaded WMCA files and verified by `verify_identity_disjoint()` in `src/dataset.py` (aborts immediately if any `subject_id` overlaps across train/val/test).
- **3D-Mask Definition:** Combined `APCER_3D` defaults to `{"rigidmask", "flexiblemask", "papermask"}`. `rigidmask`, `flexiblemask`, `papermask`, `fakehead` (mannequin heads), and `glasses` (partial disguise) are also reported individually so nothing is obscured.

## 4. How to Run the Project

### Option A: Reprint the Exact Frozen Test Results Table (No Re-scoring)
Reprint the exact test results table directly from `results/metrics.json`:

```bash
python -m src.evaluate --print-table --metrics-file results/metrics.json
```

### Option B: Reproduce the Full End-to-End Pipeline Locally
Regenerate the seeded synthetic dataset, train `LivenessCNN` from scratch, freeze the best validation threshold $\tau^*$, and run the single frozen test evaluation + all 8 plots:

```bash
pip install -r requirements.txt
python -m src.run_pipeline --data-root data/synthetic_wmca --frames-per-video 5 --max-epochs 35 --patience 8 --seed 42
```

### Option C: Google Colab
1. Open `Face_Liveness_WMCA.ipynb` in Google Colab (**Runtime → Change runtime type → GPU**).
2. Point `DATA_ROOT` to `data/synthetic_wmca` (after running `python -m src.generate_synthetic_dataset`) or to your licensed Idiap WMCA RGB directory.
3. Run all cells sequentially from Section 1 to Section 17.

## 5. Model Architecture (`src/model.py`)

Exact reference CNN trained strictly from scratch on binary liveness labels (no frozen face-recognition embeddings):

| Layer | Type | Output Shape | Trainable Params |
|---|---|---|---|
| Input | RGB Tensor `[0, 1]` | `(3, 112, 112)` | 0 |
| `conv1` + `relu1` + `pool1` | Conv2d(`3→16`, `3×3`, pad=1) + ReLU + MaxPool(`2×2`) | `(16, 56, 56)` | 448 |
| `conv2` + `relu2` + `pool2` | Conv2d(`16→32`, `3×3`, pad=1) + ReLU + MaxPool(`2×2`) | `(32, 28, 28)` | 4,640 |
| `conv3` + `relu3` + `pool3` | Conv2d(`32→64`, `3×3`, pad=1) + ReLU + MaxPool(`2×2`) | `(64, 14, 14)` | 18,496 |
| `flatten` | Flatten | `(12544,)` | 0 |
| `fc` | Linear(`12544→1`) + Sigmoid | `(1,)` | 12,545 (`w`: 12,544, `b`: 1) |
| **Total** | | | **36,129** |

## 6. Training Configuration (`src/train.py`)

- **Loss:** Binary Cross-Entropy `L(y, s) = -y log(s) - (1-y) log(1-s)` (computed via `BCEWithLogitsLoss` for numerical stability).
- **Optimizer:** Adam (starting learning rate `1e-3`, batch size `32`).
- **Schedule:** Maximum `50` epochs, early stopping patience `10` monitored on **validation ACER**.
- **Augmentation (train ONLY):** Random horizontal flip, small affine rotation/translation/scale, and mild color jitter. Zero augmentation on validation or test sets.

## 7. Threshold Selection & Freezing Protocol

1. After every epoch, validation scores are swept across 1,001 candidate thresholds $\tau \in [0, 1]$.
2. The threshold $\tau^*$ minimizing validation **ACER** is selected (ties broken by minimum $|\mathrm{BPCER} - \mathrm{APCER}|$).
3. The best epoch's weights and $\tau^*$ are saved to `checkpoints/best_model.pth` and **frozen**.
4. The test set is scored **once** at the frozen $\tau^*$ (enforced by a `test_already_scored` guard flag). A test threshold sweep is used **solely** to draw the descriptive BPCER-vs-APCER curve.

## 8. Evaluation Metrics (`src/metrics.py`)

- $\mathrm{BPCER} = \mathrm{FR} / N_{\mathrm{live}}$
- $\mathrm{APCER} = \mathrm{FA} / N_{\mathrm{attack}}$
- $\mathrm{ACER} = (\mathrm{APCER} + \mathrm{BPCER}) / 2$
- $\mathrm{APCER}_{\mathrm{3D}} = \mathrm{FA}_{\mathrm{3D}} / N_{\mathrm{3D}}$
- $\text{3D-mask rejection rate} = 1 - \mathrm{APCER}_{\mathrm{3D}}$
- Individual APCER rows for `print`, `replay`, `rigidmask`, `flexiblemask`, `papermask`, `fakehead`, and `glasses`.

## 9. Frozen Test Results (`results/metrics.json`)

Evaluated **once** on the held-out identity-disjoint test split (`24` unseen subjects, `1,200` frames: `300` bona fide, `900` attacks, `380` 3D-mask frames) using the frozen validation threshold **$\tau^* = 0.1470$** (best validation epoch `35`, validation `ACER = 11.33%`):

| Metric | Value | Percent | Errors / Total |
|---|---:|---:|---:|
| **BPCER** (Bona fide rejected) | `0.0933` | `9.33%` | `28 / 300` |
| **APCER** (Pooled attacks accepted) | `0.0967` | `9.67%` | `87 / 900` |
| **ACER** (`(APCER + BPCER) / 2`) | `0.0950` | `9.50%` | — |
| **$\mathrm{APCER}_{\mathrm{3D}}$** (`rigidmask`, `flexiblemask`, `papermask`) | `0.1658` | `16.58%` | `63 / 380` |
| **3D-mask rejection rate** (`1 - APCER3D`) | `0.8342` | `83.42%` | — |
| Print APCER | `0.0533` | `5.33%` | `8 / 150` |
| Replay APCER | `0.0190` | `1.90%` | `4 / 210` |
| Rigid-mask APCER | `0.0400` | `4.00%` | `4 / 100` |
| **Flexible-mask APCER** | **`0.2667`** | **`26.67%`** | **`56 / 210`** |
| Paper-mask APCER | `0.0429` | `4.29%` | `3 / 70` |
| Fake-head APCER | `0.1111` | `11.11%` | `10 / 90` |
| Glasses (partial) APCER | `0.0286` | `2.86%` | `2 / 70` |
| $\mathrm{APCER}_{\mathrm{3D}}$ (`rigid + flexible` only) | `0.1935` | `19.35%` | `n = 310` |

*Video-level mean-score aggregation (240 test clips): `BPCER = 1.67%`, `APCER = 11.11%`, `ACER = 6.39%`, `APCER_3D = 19.74%` (`flexiblemask = 30.95%`).*

## 10. Output Structure

```text
Face-Liveness-Detection/
├── Face_Liveness_WMCA.ipynb
├── requirements.txt
├── README.md
├── CONTRIBUTIONS.md
├── src/
│   ├── __init__.py
│   ├── config.py
│   ├── dataset.py
│   ├── generate_synthetic_dataset.py
│   ├── model.py
│   ├── metrics.py
│   ├── train.py
│   ├── evaluate.py
│   └── run_pipeline.py
├── checkpoints/
│   └── best_model.pth            # Frozen best model + frozen tau* = 0.1470
└── results/
    ├── metrics.json              # Exact frozen test results
    ├── training_history.json     # Per-epoch loss & validation PAD metrics
    ├── class_distribution.png
    ├── sample_categories.png
    ├── training_curves.png
    ├── val_threshold_curve.png
    ├── threshold_curve.png       # Descriptive test BPCER vs APCER with frozen τ
    ├── confusion_matrix.png
    ├── attack_comparison.png     # Attack-specific + 3D vs print/replay
    └── error_examples/
        ├── error_analysis_grid.png
        └── error_analysis_summary.json
```

> **Reproducibility Note:** All metrics, checkpoints, error examples, and plots in this repository were genuinely generated by `python -m src.run_pipeline` on the seeded `Synthetic-WMCA-RGB` dataset (`seed = 42`). Raw HDF5 dataset files are excluded via `.gitignore` and can be regenerated deterministically with `python -m src.generate_synthetic_dataset`.
