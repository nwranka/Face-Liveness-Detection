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

## 2. Dataset Source & Access Requirements

**Dataset:** Wide Multi-Channel Presentation Attack (**WMCA**)  
**Official Page:** https://www.idiap.ch/en/dataset/wide-multi-channel-presentation-attack-wmca  
**Primary Reference:** A. George et al., *"Biometric Face Presentation Attack Detection with Multi-Channel Convolutional Neural Network,"* IEEE TIFS 15:42–55, 2019.

### Licensing & Download Procedure
- WMCA is distributed under an **Idiap End-User License Agreement (EULA)** restricted to non-commercial research and educational use.
- **Anonymous automated downloading is NOT permitted.** Access must be requested through Idiap's portal using an institutional email address and an authorized academic signatory (e.g., permanent faculty member).
- Once approved, download the **officially provided RGB-only preprocessed version** (free online download) along with its README/protocol documentation.
- Upload and extract the archive into Google Drive (default expected path: `/content/drive/MyDrive/WMCA_RGB`).

> **Note on labels:** Because the exact integer `type_id`/`pai_id` lookup table is distributed inside Idiap's licensed archive README, `src/dataset.py` **never guesses** numeric attack codes. If your files use numeric WMCA stems (`<client>_<session>_<presenter>_<type>_<pai>.hdf5`), create `pai_map.json` from Idiap's README and set `cfg.pai_map_file`.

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

### Option A: Google Colab (Recommended)
1. Upload the `Face-Liveness-Detection/` folder (or clone your repository) into Google Drive at `/content/drive/MyDrive/Face-Liveness-Detection`.
2. Open `Face_Liveness_WMCA.ipynb` in Google Colab.
3. Select **Runtime → Change runtime type → GPU** (automatically falls back to CPU if unavailable).
4. Set `DATA_ROOT`, optional `PROTOCOL_FILE`, `PAI_MAP_FILE`, and `BBOX_FILE` in Section 3.
5. Run all cells sequentially from Section 1 to Section 17.

### Option B: Reprint the Test Results Table (No Re-scoring)
After running evaluation once, reprint the exact test table from `results/metrics.json`:

```bash
python -m src.evaluate --print-table --metrics-file results/metrics.json
```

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

## 9. Output Structure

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
│   ├── model.py
│   ├── metrics.py
│   ├── train.py
│   └── evaluate.py
├── checkpoints/
│   └── best_model.pth            # Created after training on WMCA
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

> **Reproducibility Note:** No experimental metrics or dataset files are pre-filled or fabricated in this repository. All JSON metrics, checkpoints, and plots are generated genuinely when executed on the licensed WMCA dataset.
