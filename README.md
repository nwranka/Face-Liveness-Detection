# Face liveness detection with CelebA-Spoof

BRAC University · CSE425 / EEE474 · Neural Networks

[Open in Colab](https://colab.research.google.com/github/nwranka/Face-Liveness-Detection/blob/dhrubo/src/Face_Liveness_CelebA_Spoof.ipynb) · [Notebook source](src/Face_Liveness_CelebA_Spoof.ipynb) · [Dataset audit](DATA_AUDIT.md) · [Contributions](CONTRIBUTIONS.md)

**Current status** — The notebook and command line use CelebA-Spoof. The Colab importer verified both label files and assigned 430,072 training, 62,095 validation and 67,170 reserved test images before crop checks. See the [subject and exclusion counts](DATA_AUDIT.md#project-importer-verification). Strict mode stopped on identical replay crops assigned to different training subjects. Use the documented quarantine option for this release. Final usable counts are pending. The data loader and image metrics have been checked with disposable fixtures. No CelebA-Spoof model has been trained or evaluated. All older results describe the simulation.

## Prepare the data

Use the [authors’ release](https://github.com/ZhangYuanhan-AI/CelebA-Spoof#dataset-downloads) and read the [dataset agreement](https://github.com/ZhangYuanhan-AI/CelebA-Spoof#dataset-agreement). Keep data, metadata, crops, example galleries and predictions private. Confirm that the storage and processing location complies with the agreement. Do not put face images or executed notebook outputs on GitHub.

Use one of these inputs as `RAW` in the notebook or as the first argument of the preparation command.

- A directory containing `Data/` and `metas/intra_test/`, optionally nested inside `CelebA_Spoof/`.
- The intact ZIP file, or a folder with all 74 official `CelebA_Spoof.zip.001` through `.074` parts. The reader opens these in place. A split archive must be complete.
- For the metadata audit alone, the JSON files in their original directory layout are sufficient. Required files are `train_label.json` and `test_label.json`. A supplied `val_label.json`, `validation_label.json` or `dev_label.json` is used if present.

The audit shows counts by split, including distinct subjects with type-10 masks. Preparation reads the face boxes, creates indexed 112 × 112 RGB crops and records exclusions and file digests. Reserve about 23.5 GB for cropped pixels at the published dataset size, plus metadata and the source archive. Verify usable counts before training.

## Run in Colab

Open the notebook above in a fresh runtime and run the first cell to load the code from `dhrubo`. Record the printed revision for reproducibility. For an offline copy of the project code, run `python prepare_colab.py` locally to regenerate the single upload file `runs/celeba-switch/Face_Liveness_CelebA_Spoof.ipynb`. This notebook bundles the local Python modules and tests. It contains no images, model weights or previous results. Open it in Colab with **File → Upload notebook**.

1. Start on CPU with **check**. Enable **CHECK_PIPELINE** to add two disposable training and evaluation tests.
2. Set **RAW** to the private source location. Set **WORK** to a persistent private working directory for data, results and the test marker. When authorized, an accessible mounted shortcut to the [official Drive folder](https://drive.google.com/drive/folders/1OW_1bawO79pRqdVEVmBzp8HSxdSwln_Z) can supply the parts. Mounting a shortcut does not remove Drive quotas.
3. For the audited release set **RAW** to `/content/drive/MyDrive/CelebA-Spoof-zips` and enable **EXCLUDE_FLAGGED_TRAIN** and **QUARANTINE_CONFLICTS**. Run **audit**, **prepare** and **inspect** separately. Check the [expected exclusion counts](DATA_AUDIT.md) before preparing. Preparation refuses to overwrite an existing dataset. The inspection gallery uses only training images. Leave **SHOW_IMAGES** disabled in any notebook that might be shared.
4. For the 74-part archive, enable **LOCAL_CACHE** in Colab with a persistent private **WORK** folder such as `/content/drive/MyDrive/FaceLiveness`. Allow roughly 102 GB of free runtime disk during preparation and about 23 GB during training. If a transfer is interrupted, rerun preparation in the same runtime to reuse completed parts. Once a verified dataset exists, skip preparation.
5. Switch to GPU for **train** with a unique run name. Review validation curves. Use the same prepared files and run name for **evaluate** once after choosing the final model. Use **review** thereafter. A new run name does not make the test set unseen again.

## Run locally

Use the project virtual environment. These commands assume the extracted data or archive parts are under `data/CelebA_Spoof`.

```bash
source .venv/bin/activate
python -m unittest -v test_protocol test_data_quality test_celeba_spoof test_colab_storage
python -m unittest -v test_pipeline
python -m src.celeba_spoof data/CelebA_Spoof --audit-only --exclude-flagged-train --quarantine-conflicts
python -m src.celeba_spoof data/CelebA_Spoof --exclude-flagged-train --quarantine-conflicts
python -m src.run_pipeline inspect
```

Run `python -m src.run_pipeline train` for the new baseline. After freezing, use `python -m src.run_pipeline evaluate` once. Reprint saved results with `python -m src.run_pipeline review`. The default output directory is `runs/celeba_spoof/baseline-01`. Supply the same `--run-dir` to every stage if changing it. No stage automatically substitutes simulation data.

## Study design

The 36,129-parameter CNN uses three convolution blocks with 16, 32 and 64 channels, ReLU, max pooling and a linear classifier. Train from scratch with binary cross-entropy on logits, Adam at 0.001, batches of 32, seed 42, up to 35 epochs and patience 8. Only training crops receive random geometric and colour changes.

| Source type at index 40 | Category | Project label |
| --- | --- | --- |
| 0 | Live | 1 |
| 1–3 | Print | 0 |
| 4–6 | Paper cut | 0 |
| 7–9 | Replay | 0 |
| 10 | 3D mask, material unspecified | 0 |

- **RQ1** Each image has one live probability. Accept if the score reaches the threshold. At each epoch minimize ACER over 1,001 validation thresholds, then minimize the BPCER–APCER gap and choose the middle remaining threshold. Keep the earliest best epoch. Report live rejections (BPCER), attack acceptances (APCER) and their average (ACER). The test curve only describes the trade-off.
- **RQ2** Report type-10 APCER and its complement, the mask rejection rate. Compare against print and replay. Report paper cutouts separately. The source does not distinguish rigid and flexible materials in this field.
- **RQ3** Privately review up to four rejected live images and four accepted 3D-mask images. Correct decisions nearest the boundary are explicitly marked when errors are scarce. Respect the source terms before including any examples in a report.

Preserve the official test assignments. Apply the documented training exclusions before selecting validation identities. If validation annotations are absent, hold out approximately one eighth of the official training identities using a fixed hash order. This is a project-specific validation split. For details, see the [audit](DATA_AUDIT.md).

Cite Zhang et al. (2020), [CelebA-Spoof: Large-Scale Face Anti-Spoofing Dataset with Rich Annotations](https://www.ecva.net/papers/eccv_2020/papers_ECCV/papers/123570069.pdf), ECCV.

## Historical simulations

Use explicit `--source simulation` or `--source simulation_v2` for historical work. WMCA and prepared augmented data still require explicit source and data root options. Never reuse a pilot checkpoint, threshold or performance claim for CelebA-Spoof.

## Clip-level validation on December 31

**Run `pilot-video-01`** used the procedural simulation, seed 42 and [revision 8aa3bbb](https://github.com/nwranka/Face-Liveness-Detection/tree/8aa3bbbc9645605454034788c86e0313921dde15). Colab trained the 36,129-parameter CNN on a Tesla T4 with PyTorch 2.14.1+cu130. The lowest validation ACER occurred at epoch 35 of 35. The frozen threshold was **0.323** on the mean of five frame probabilities per clip.

| Validation measure | Errors / clips | Rate |
| --- | ---: | ---: |
| Live clips rejected (BPCER) | 2 / 60 | 3.33% |
| Attacks accepted (APCER) | 13 / 180 | 7.22% |
| Mean of BPCER and APCER (ACER) | — | **5.28%** |
| Rigid and flexible masks accepted | 8 / 62 | 12.90% |
| Masks accepted including paper | 11 / 76 | 14.47% |

The eight primary mask errors came from seven flexible masks (7/42) and one rigid mask (1/20). The other five attack errors came from paper masks (3/14), fake heads (1/18) and glasses (1/14). All 30 print and 42 replay clips were rejected. These findings describe the simulation and may reflect the renderer's category-specific effects.

**The revised checkpoint has not scored the test split.** The same 240 validation clips guided model selection. Comparing these figures directly with the archived test rates would mix different splits and threshold-selection rules. The December 30 pilot also used seed 42, so its test identities are already known to the study.

The private archive `Face-Liveness-T4-pilot-video-01.zip` contains the checkpoint, training history, training and threshold curves and validation summary. Its verified SHA-256 is `320ca4215d886c22466ce73820ec1f519f6221072ada35f19680daf1afe12db7`. To resume in a fresh Colab runtime, use the default simulation settings and run `inspect` first. Extract the verified archive into `runs/simulation/pilot-video-01/` inside the checkout, keeping the `checkpoints/` and `results/` subfolders. Keep one persistent copy for evaluation. Re-extracting a pre-test archive would reset the local test guard.

## Archived pilot

[Metrics](https://github.com/nwranka/Face-Liveness-Detection/blob/d63275095b1e34263d1e36da5df427c0f84c0c51/results/metrics.json) · [Training history](https://github.com/nwranka/Face-Liveness-Detection/blob/d63275095b1e34263d1e36da5df427c0f84c0c51/results/training_history.json) · [Samples](https://github.com/nwranka/Face-Liveness-Detection/blob/d63275095b1e34263d1e36da5df427c0f84c0c51/results/sample_categories.png) · [Error gallery](https://github.com/nwranka/Face-Liveness-Detection/blob/d63275095b1e34263d1e36da5df427c0f84c0c51/results/error_examples/error_analysis_grid.png)

The December 30 simulation selected 0.147 on validation **frames** at epoch 35. Its secondary clip figures use the same frame-selected threshold. They are historical comparisons. The December 31 run above selects the threshold on clips.

| Pilot measure | Frames | Clips |
| --- | ---: | ---: |
| Live rejected | 28/300 (9.33%) | 1/60 (1.67%) |
| All attacks accepted | 87/900 (9.67%) | 20/180 (11.11%) |
| ACER | 9.50% | 6.39% |
| Rigid and flexible masks accepted | 60/310 (19.35%) | 14/62 (22.58%) |
| Masks accepted including paper | 63/380 (16.58%) | 15/76 (19.74%) |

At that threshold, flexible masks accounted for 13 of 14 accepted rigid or flexible mask clips. Print and replay produced 2/30 and 1/42 false accepts. The renderer deliberately makes flexible masks resemble the live class. The pilot cannot establish which cues the model used.

The [archived examples](https://github.com/nwranka/Face-Liveness-Detection/blob/d63275095b1e34263d1e36da5df427c0f84c0c51/results/error_examples/error_analysis_summary.json) contain four frames from three clips per group. Three rejected live frames share a subject and a magenta background. All four accepted attacks depict flexible masks, with visible eye outlines and smooth cheeks. These are observations from selected frames. Only one live clip was rejected overall. The original per-clip scores were not saved, so the exact clip gallery cannot be reconstructed from the summary.
