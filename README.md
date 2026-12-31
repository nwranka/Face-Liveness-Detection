# Face liveness detection with 3D-mask rejection

BRAC University · CSE425 / EEE474 · Neural Networks

[Open the notebook in Google Colab](https://colab.research.google.com/github/nwranka/Face-Liveness-Detection/blob/dhrubo-colab/src/Face_Liveness_WMCA.ipynb) · [Notebook source](src/Face_Liveness_WMCA.ipynb) · [Team contributions](CONTRIBUTIONS.md)

**WMCA access is pending.** The archived experiment uses computer-drawn RGB faces. It demonstrates the pipeline on one simulator. Its error rates cannot establish performance on physical masks or real faces.

## Run in Colab

The notebook loads [the shared Python modules and tests](https://github.com/nwranka/Face-Liveness-Detection/tree/8aa3bbbc9645605454034788c86e0313921dde15) at a fixed revision. If you change the modules later, update `REVISION` and restart the runtime. The command line uses the local checkout.

1. Run all cells with the defaults on CPU. Inspect the split counts and training previews. To exercise the whole workflow on temporary HDF5 fixtures, enable `CHECK_PIPELINE`. This runs one epoch in a separate CPU process.
2. Choose your data source. Check the manifest and labels before training. For a persistent run, select `SAVE_TO_DRIVE` and use a unique `RUN_NAME`. Without this setting, Colab runtime storage is temporary.
3. Select `train` and run all cells. A GPU is optional. Review the validation curves, selected epoch and frozen threshold.
4. Once all model and protocol choices are fixed, one teammate runs `evaluate` with the same settings and run directory. After that, use `review` to read the saved results. Select `pilot` to view the archived experiment.

Each run has its own directory. Training refuses to overwrite an existing model. Evaluation compares the manifest digest and protocol metadata with the saved checkpoint and writes `test.started` before scoring. If interrupted, inspect the run before deciding how to document recovery. The marker protects that directory only. Changing a run name does not create a new held-out dataset.

## Choose the data source

| Source | Required inputs | Checks |
| --- | --- | --- |
| `simulation` | Leave `DATA_ROOT` empty or supply a new empty folder. The renderer writes RGB HDF5 clips and `protocol.csv`. | 24 artificial identities per split, 60 live and 180 attack clips in each, 5 frames per clip by default. Cached seed and frame count must match. |
| `augmented` | Your own prepared, authorized pre-cropped RGB media and `protocol.csv`. | Unique presentations, disjoint subject IDs, live and 3D-mask examples in each split. No fixed WMCA counts. |
| `wmca` | Authorized preprocessed RGB and `grandtest.csv` with official split metadata. | Live/attack counts of 124/441, 108/449 and 115/442 for train, validation and test. Actual archive compatibility remains unverified. |

The CSV needs one row per presentation and the header `path,split,subject_id,category,label`. Paths are relative to the data root. Use `train`, `val` and `test`. Label `bona_fide` as 1. Label `print`, `replay`, `rigidmask`, `flexiblemask`, `papermask`, `fakehead` and `glasses` as 0. A clip contains all frames of one presentation. A still image counts as one presentation.

For augmented data, split the original identities first. Keep all derivatives of a person in the same split with the same ID. Record source, licensing, transformation parameters and parent IDs privately. The loader cannot identify copied files with different names or incorrectly assigned IDs. Check these before training. Random flips, colour jitter and affine transforms are confined to training. The augmented mode loads prepared media. A colour or blur transform alone cannot establish a genuine 3D-mask label.

See [Idiap's WMCA protocol](https://www.idiap.ch/en/dataset/wide-multi-channel-presentation-attack-wmca/) and [George et al., Biometric Face Presentation Attack Detection with Multi-Channel Convolutional Neural Network](https://publications.idiap.ch/index.php/publications/show/4077). The simulation borrows eight category names and a subject-disjoint design. The official grandtest contains 1,679 presentations with 50 sampled frames each. The simulation has 720 presentations and 3,600 frames by default. Its drawing rules control shading, texture, eye highlights and motion, so a model can learn rendering shortcuts.

## Experiment and research questions

The 36,129-parameter CNN uses 112 × 112 RGB inputs, three convolution blocks (16, 32 and 64 channels), ReLU, max pooling and a linear classifier. Training uses binary cross-entropy with logits, Adam at 0.001, batches of 32, seed 42, at most 35 epochs and patience 8.

- **RQ1 — Threshold trade-off.** Average frame probabilities after sigmoid within each clip. Accept a clip when its mean is at least the threshold. Each epoch searches 1,001 thresholds from 0 to 1 on validation clips. Minimize ACER, then minimize the gap between BPCER and APCER, then choose the middle remaining threshold. Keep the earliest best epoch. BPCER is the fraction of live clips rejected. APCER is the fraction of attacks accepted. ACER is their mean. The test sweep describes the trade-off after the threshold is frozen.
- **RQ2 — Attack types.** Compare print and replay with rigid and flexible masks pooled by clip count. These two categories represent the primary full-face mask group. Report folded paper separately because it has distinct material and construction. A second pooled rate includes paper for comparison with the pilot. Report fake heads and glasses separately.
- **RQ3 — Failure cases.** Compare counts and rates at the frozen threshold. The gallery shows up to four distinct clips per group, ordered by error severity, then clearly marked nearest correct clips when needed. Each preview is the frame closest to the clip mean. The prediction uses all sampled frames.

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

[Metrics](results/metrics.json) · [Training history](results/training_history.json) · [Samples](results/sample_categories.png) · [Error gallery](results/error_examples/error_analysis_grid.png)

The December 30 simulation selected 0.147 on validation **frames** at epoch 35. Its secondary clip figures use the same frame-selected threshold. They are historical comparisons. The December 31 run above selects the threshold on clips.

| Pilot measure | Frames | Clips |
| --- | ---: | ---: |
| Live rejected | 28/300 (9.33%) | 1/60 (1.67%) |
| All attacks accepted | 87/900 (9.67%) | 20/180 (11.11%) |
| ACER | 9.50% | 6.39% |
| Rigid and flexible masks accepted | 60/310 (19.35%) | 14/62 (22.58%) |
| Masks accepted including paper | 63/380 (16.58%) | 15/76 (19.74%) |

At that threshold, flexible masks accounted for 13 of 14 accepted rigid or flexible mask clips. Print and replay produced 2/30 and 1/42 false accepts. The renderer deliberately makes flexible masks resemble the live class. The pilot cannot establish which cues the model used.

The [archived examples](results/error_examples/error_analysis_summary.json) contain four frames from three clips per group. Three rejected live frames share a subject and a magenta background. All four accepted attacks depict flexible masks, with visible eye outlines and smooth cheeks. These are observations from selected frames. Only one live clip was rejected overall. The original per-clip scores were not saved, so the exact clip gallery cannot be reconstructed from the summary.

## Local checks

From the repository root with Python 3.10 or newer, run the desired stage separately.

```bash
python -m pip install -r requirements.txt
python -m unittest -v test_protocol test_pipeline
python -m src.run_pipeline inspect
python -m src.run_pipeline train
```

After freezing the protocol, run `python -m src.run_pipeline evaluate` once. Use `python -m src.run_pipeline review` for the new results or `python -m src.evaluate --print-table` for the pilot. Use `--source augmented --data-root PATH --run-dir runs/NAME` consistently for a prepared augmented dataset.

Keep data, predictions, example images and checkpoints private. Only share outputs allowed by the data terms. For the course report, record the dataset limitations, experimental protocol, research findings and both contributors' work. Reserve previously untouched identities for any final evaluation after changes motivated by pilot results.
