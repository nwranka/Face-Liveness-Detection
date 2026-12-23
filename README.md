# Face liveness detection with 3D-mask rejection

BRAC University · CSE425 / EEE474 · Neural Networks

**WMCA access is pending.** We can test the pipeline on random pixels now. No model performance or WMCA results are available yet.

[Run the Colab baseline](https://colab.research.google.com/github/nwranka/Face-Liveness-Detection/blob/7e73bb553e77444f873ffdb102ed3300581a5673/src/Face_Liveness_WMCA.ipynb) · [Project notebook](src/Face_Liveness_WMCA.ipynb) · [Team contributions](CONTRIBUTIONS.md)

## Run without WMCA

1. Open the notebook in Google Colab using your preferred account. Upload `src/Face_Liveness_WMCA.ipynb` using **File → Open notebook → Upload**, or select its GitHub URL in the GitHub tab.
2. Keep `MODE = "smoke"`. The standard Python runtime is enough. No Drive connection, repository clone, GPU or dataset download is needed.
3. Choose **Runtime → Run all**. The last cell should print **SMOKE TEST PASSED**.

The checks cover known error rates, a threshold tie, missing classes, identity overlap, duplicate presentations, RGB loading, a single training epoch, checkpoint reload, evaluation and repeat-scoring protection. The 18 dummy presentations are random arrays stored in temporary HDF5 files. Outputs are deleted when the check finishes.

All training, evaluation and tests live in the notebook. Clear outputs and reset the options to their defaults before saving changes back to GitHub. Coordinate edits so you do not overwrite a teammate's version.

## After dataset access

Use the [official WMCA protocol](https://www.idiap.ch/en/dataset/wide-multi-channel-presentation-attack-wmca) and [preprocessed RGB release](https://zenodo.org/records/4580313). Verify that the access terms cover your storage and compute environment. Keep the data, metadata, checkpoints, predictions and face images private.

Prepare one CSV row per presentation using the official split and category metadata. The columns are `path,split,subject_id,category`. Use the presented client ID, a path relative to the data root and the documented category. Section 4 explains numeric codes. The real archive layout still needs verification.

Set the data, protocol and private run paths in section 1. Use a persistent directory for each run. For approved Drive storage, set `MOUNT_DRIVE = True`. Restart the runtime and run all cells for each mode.

| Mode | What to verify |
| --- | --- |
| `inspect` | Review HDF5 structure, presentation counts, attack labels and disjoint client identities. |
| `train` | Use a fresh directory. Check the best epoch, frozen threshold, training curves and history. |
| `evaluate` | Use the same run directory. After all choices are frozen, one teammate sets `CONFIRM_FINAL_TEST = True` and scores the held-out split once. |
| `report` | Read the saved table without training or scoring again. |

The original RGB CNN has 36,129 trainable parameters. Training uses binary cross-entropy with logits, Adam at 0.001, batches of 32 and a maximum of 50 epochs with patience 10. Up to ten uniformly sampled frames per presentation are averaged **after sigmoid** for validation and test decisions. The threshold minimizes validation ACER. A score at or above the threshold counts as live.

Report pooled APCER, BPCER and ACER, plus separate attack rates and 3D-mask rejection. The proposed primary mask subset is rigid and flexible masks. We also retain the original grouping including paper masks as a sensitivity check. Confirm the mapping against the official metadata before fitting. The test curve is descriptive only.

## Reprint the final table

After evaluation, review and copy the run's aggregate `results/metrics.json` to the same path in the repository. From the repository root, run the following command with Python 3. It needs no model, data or third-party packages.

```sh
python3 -c 'import json, pathlib; d = json.loads(pathlib.Path("results/metrics.json").read_text()); print("Frozen threshold", d["frozen_threshold"]); print(d["table"])'
```

For submission, add the 8–12 page report at `report/report.pdf`, verify its values against the saved table and update both contribution entries. Include only material permitted by the dataset terms.

Dataset reference — George et al., [Biometric Face Presentation Attack Detection with Multi-Channel Convolutional Neural Network](https://publications.idiap.ch/index.php/publications/show/4077), IEEE Transactions on Information Forensics and Security.
