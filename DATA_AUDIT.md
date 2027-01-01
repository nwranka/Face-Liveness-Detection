# CelebA-Spoof · Data readiness

**Archive and annotations checked on December 31, 2026. Crops and the private Drive copy were verified on January 1, 2027.** The [authors’ repository](https://github.com/ZhangYuanhan-AI/CelebA-Spoof) describes 625,537 images from 10,177 subjects. These figures describe the publication. The downloaded and usable counts must come from the local audit. In [issue 22](https://github.com/ZhangYuanhan-AI/CelebA-Spoof/issues/22), the authors explain that some test data were withheld.

## Read-only Colab audit

The Drive shortcut exposed 74 nonempty archive parts. The combined ZIP64 directory listed 1,150,436 entries. Both intra-test JSON files were readable. Every labeled path and its companion bounding-box filename appeared in the index. This check did not decode pixels, validate box contents or measure model performance.

| Official partition | Label rows | Subject IDs | Type-10 rows | Type-10 subject IDs |
| --- | ---: | ---: | ---: | ---: |
| Train | 494,405 | 8,192 | 40,616 | 811 |
| Test | 67,170 | 1,004 | 3,610 | 100 |

All rows contained 44 fields. The audit found 2,022 training paths under `live` with attack flag 1 and type 7 (replay). Three subject IDs appeared in both partitions, affecting another 216 training rows and 114 test rows. No test label conflicts were found.

Strict mode stops on these discrepancies. For this release, enable `EXCLUDE_FLAGGED_TRAIN` in Colab or pass `--exclude-flagged-train` on the command line. This project-specific filter removes the 2,022 conflicting training annotations and the 216 training rows belonging to test subjects. It preserves every official test assignment, never relabels a sample and leaves the source files unchanged. That gives 492,167 training and validation candidates before crop checks. The filter records aggregate counts during audit and writes the excluded paths and reasons to the private `excluded.csv` during preparation. Review any differences in counts before proceeding. Never add the private log to Git.

## Project importer verification

On January 1, 2027 the project importer read both official annotation files from the shared archive in Colab. Its training-only exclusions matched the independent audit. After exclusions, 8,189 distinct training identities remained available for the fixed validation holdout. The three resulting subject sets were disjoint.

| Split before crop checks | Images | Subject IDs | IDs with 3D-mask examples |
| --- | ---: | ---: | ---: |
| Training | 430,072 | 7,165 | 728 |
| Validation | 62,095 | 1,024 | 82 |
| Reserved test | 67,170 | 1,004 | 100 |

### Identical crops

The first strict conversion stopped after 9,722 accepted crops. Two different training subject IDs had identical RGB pixels for a type-7 replay. Enable `QUARANTINE_CONFLICTS` in Colab or add `--quarantine-conflicts` on the command line. The filter compares SHA-256 digests of the final 112 × 112 crops before assigning image indices.

- Remove every development copy that matches a test crop. A unique test assignment takes priority.
- Within development or within test, exclude all copies if the subject, split or attack type differs. Keep the first copy of an unambiguous repeat.
- Log the removed paths and reasons privately. Report counts separately. This check detects exact matches only. It cannot detect near duplicates.

### Verified prepared data

The Colab run checked 559,337 candidates with [the quarantine importer](https://github.com/nwranka/Face-Liveness-Detection/commit/188f4c8cdeece6aeb135d00be539842a83c282a4). The table counts images after the annotation exclusions above. Repeats are redundant copies within an unambiguous group. Conflicts include every member of an ambiguous group.

| Split | Candidates | Repeats | Conflicts | Unusable image or box | Retained | Subjects | Mask subjects |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Train | 430,072 | 1,374 | 1,098 | 1 | 427,599 | 7,165 | 728 |
| Validation | 62,095 | 395 | 173 | 0 | 61,527 | 1,024 | 82 |
| Test | 67,170 | 7 | 0 | 0 | 67,163 | 1,004 | 100 |
| Total | 559,337 | 1,776 | 1,271 | 1 | 556,289 | 9,193 | 910 |

No development crop matched a test crop. Seven repeated test images were removed, so the evaluation denominator differs from the full release. Every subject remained in the same split. Colab reloaded the private Drive copy, verified file hashes and checked image indices, category counts and disjoint subject IDs before accepting it. No test predictions were generated.


## Import rules

The [official annotation table](https://github.com/ZhangYuanhan-AI/CelebA-Spoof#annotation-detail) and [reference client](https://github.com/ZhangYuanhan-AI/CelebA-Spoof/blob/master/intra_dataset_code/client.py) determine the import rules.

1. Read the JSON in `metas/intra_test`. Cross-check the live/spoof directory, type at index 40 and source binary flag at index 43. Reverse the binary convention for the CNN so higher scores favour live. Preserve the original subtype for auditing. Count only type 10 as a 3D mask.
2. Keep the released test membership. Use published validation assignments when supplied. Otherwise order numeric training identities by SHA-256 of `celeba-v1/<ID>` and reserve approximately one in eight for validation. Require disjoint identities after any training exclusions and reject repeated image paths. This split is independent of the model seed.
3. Scale each companion `_BB.txt` rectangle from the 224 × 224 coordinate system to the source dimensions. Clip to the image, resize to 112 × 112 RGB, then store one record per usable image. The [authors documented empty boxes](https://github.com/ZhangYuanhan-AI/CelebA-Spoof/issues/56). Record unusable images, missing test images and repeated identical crops in the private exclusion log. Missing training or validation images stop preparation. Strict mode stops on conflicting duplicates. Inspect exclusions for systematic bias.
4. Require both binary classes in every split and type 10, print and replay in test. Review the number of distinct mask subjects before interpreting any percentages. The sample size is the number of labeled images. Do not interpret repeated photographs as independent physical attacks. The code cannot establish near-duplicate identity or mask material from pixels.
5. Record both annotated and usable counts, any missing categories, exclusion totals and split policy. Verify the frozen image protocol and content digests before evaluating once. Keep raw and derived images private.

The [preparation command](README.md#run-locally) produces the private audit in `data/celeba_prepared/dataset_metadata.json`. No counts from fixtures belong in the report.

---

# Historical simulation audit

## What WMCA provides

[Idiap’s description and tables 1.2–1.4](https://www.idiap.ch/en/dataset/wide-multi-channel-presentation-attack-wmca/) and [George et al.](https://publications.idiap.ch/downloads/papers/2019/George_TIFS_2019.pdf) describe 1,941 recordings from 72 identities, multiple capture channels and sessions, uniform and complex backgrounds, and office, daylight and side lighting. The reference evaluation excludes wig and makeup presentations. It samples 50 frames per recording and separates client IDs and attack instruments across splits.

Our 112 × 112 RGB simulation has no depth, infrared, thermal, pulse or measured material properties. It uses five frames for inexpensive iteration. Matching category totals does not reproduce WMCA, its sessions, its attack instruments or its sampling protocol.

### Local presentation counts

| Presentation | Train | Validation | Reserved test | Total |
| --- | ---: | ---: | ---: | ---: |
| Live | 124 | 108 | 115 | 347 |
| Print | 66 | 68 | 66 | 200 |
| Replay | 115 | 117 | 116 | 348 |
| Rigid mask | 45 | 46 | 46 | 137 |
| Flexible mask | 126 | 128 | 125 | 379 |
| Paper mask | 24 | 24 | 23 | 71 |
| Fake head | 40 | 41 | 41 | 122 |
| Disguise glasses | 25 | 25 | 25 | 75 |
| **All attacks** | **441** | **449** | **442** | **1,332** |
| **All presentations** | **565** | **557** | **557** | **1,679** |

Only the global category totals and the live and pooled attack counts per split come from the reference tables. The allocation by attack within each split is ours. There are 171 simulated rigid or flexible masks in the reserved test set. No test predictions were made.

## Quality checks

The first simulator gives each subject a fixed wall colour. It changes motion, lighting and image-wide effects by category. For example, simulated paper edges and replay patterns can appear outside the face.

The [second generator](src/simulation_v2.py) gives each clip its own background, exposure, lighting direction, colour balance, focus, motion, surface variation and noise. Camera, scene and presentation effects use independent random streams. Effects specific to a presentation are confined to the face before the common camera blur. A paired test holds the scene fixed and checks that changing only the category leaves the outer columns identical. Category-specific drawing rules still exist inside the face. They can make the task artificially easy or hard.

Each split contains 24 fresh artificial profiles. The data seed is fixed at 20261231, independent of optimizer randomness. Every profile appears in every category, with counts differing by at most one within a category. No pilot profile was reused. The manifest associates each clip with a unique relative path, identity, label and SHA-256 digest. All 1,679 files passed assignment, duplicate, format, count and checksum checks. Test access during this audit was limited to integrity checks and metadata.

### Can the edges predict the label?

The [edge diagnostic](src/audit_dataset.py) uses only the outer 12 columns on each side of each frame. It computes RGB means, standard deviations and mean absolute differences along both spatial axes over the clip. A class-balanced linear ridge model uses training-only standardization, a fixed penalty of 0.01 and a decision boundary of zero. Balanced accuracy averages the correct rates for live and attack clips. Chance is 50%.

| Simulation | Train clips | Live correct on validation | Attacks correct on validation | Balanced accuracy |
| --- | ---: | ---: | ---: | ---: |
| Original | 240 | 52/60 | 93/180 | 69.17% |
| Second | 565 | 48/108 | 250/449 | 50.06% |

The second result is close to chance for these features. The two simulations differ in identity, sample size and class mix. This comparison cannot isolate which change reduced the signal. It measures a potential shortcut, not CNN accuracy or mask rejection.

### Did the pilot CNN use the edges?

An independent NumPy forward pass using the eight saved float32 tensors of the private pilot-video-01 checkpoint reproduced 2 live rejections and 13 attack acceptances at the original threshold of 0.323 across 240 validation clips. Replacing the outer columns using training clips from the opposite class changed 2 decisions. The same-category control changed 3. The opposite donor was a replay for live clips and a live clip for attacks. This check gives little evidence of stronger sensitivity to class-specific edge information. It does not establish which facial cues the CNN used.

### Reproduction

Run these commands from the repository root with NumPy. Generate only into a fresh directory. For this local audit, Python 3.12 and NumPy 1.26.2 produced 8,395 frames. The SHA-256 over ordered file digest bytes was `808b50e170ff5880997418b5ba309d12ab81bf651af3c2ae002cd51fa635e77f`. NumPy versions and hardware can affect rounding. Preserve the original files for checkpoint reuse.

```bash
python -m unittest -v test_protocol test_data_quality
python -m src.simulation_v2
python -m src.audit_dataset
```

Skip generation if the data already exist. To repeat the CNN check in the full PyTorch environment, add `--pilot-checkpoint runs/simulation/pilot-video-01/checkpoints/best_model.pth` to the audit command. This option only uses pilot training and validation data.
