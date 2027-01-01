# Team contributions

CSE425 / EEE474 · Face liveness detection with 3D-mask rejection

| Team member | Work completed | Evidence |
| --- | --- | --- |
| [@nwranka](https://github.com/nwranka) | Created the initial project, WMCA loading and identity checks, RGB CNN, training and validation loop, evaluation plots, error analysis and first Colab notebook. | [Initial implementation · e6be3aa](https://github.com/nwranka/Face-Liveness-Detection/commit/e6be3aa2fad419d93659405f1906077a20494218) |
| [Dhrubo Imtiaz](https://github.com/DhruboImtiaz) | Consolidated the pipeline into one notebook. Prepared inspection code for licensed WMCA training frames, aligned validation and evaluation at the video level, separated paper masks, added run safeguards and revised the instructions. | [WMCA inspection · baa35ac](https://github.com/nwranka/Face-Liveness-Detection/commit/baa35ac28a6fa12e456b7aad9de45351dc21ea6f) · [Initial consolidation · 7e73bb5](https://github.com/nwranka/Face-Liveness-Detection/commit/7e73bb553e77444f873ffdb102ed3300581a5673) |

## Work after the initial notebook

| Contributor | Completed work | Evidence |
| --- | --- | --- |
| [@nwranka](https://github.com/nwranka) | Built the procedural RGB simulator and Python runner. Trained the 35-epoch pilot, saved the checkpoint and published frame-based evaluation, secondary clip metrics, plots and error examples. | [Pilot implementation](https://github.com/nwranka/Face-Liveness-Detection/commit/b930f4f84582a5838184ec886f042024fbdad954) · [Pilot metrics](https://github.com/nwranka/Face-Liveness-Detection/blob/d63275095b1e34263d1e36da5df427c0f84c0c51/results/metrics.json) |
| [Dhrubo Imtiaz](https://github.com/DhruboImtiaz) | Integrated the shared pipeline into Colab, separated dataset checks, aligned validation and testing by clip, separated paper masks, added unique-clip error analysis, protected saved runs and updated the documentation and tests. | [Pipeline changes](https://github.com/nwranka/Face-Liveness-Detection/commit/1ac219738970fa99691597c10714cceccaceda3d) · [Tests](https://github.com/nwranka/Face-Liveness-Detection/commit/8aa3bbbc9645605454034788c86e0313921dde15) · [Notebook](src/Face_Liveness_CelebA_Spoof.ipynb) |

## December 31 · GPU validation

[Dhrubo Imtiaz](https://github.com/DhruboImtiaz) ran the revised workflow in Colab on a Tesla T4, checked the saved checkpoint against the 35-epoch history and verified the private archive checksum. The [validation record for `pilot-video-01`](README.md#clip-level-validation-on-december-31) reports the frozen threshold of 0.323 and 5.28% validation ACER across 240 simulated clips. The [code and tests](https://github.com/nwranka/Face-Liveness-Detection/tree/8aa3bbbc9645605454034788c86e0313921dde15) use the simulator and CNN developed by [@nwranka](https://github.com/nwranka).

## Dataset audit

The [dataset audit](DATA_AUDIT.md) builds on [@nwranka](https://github.com/nwranka)’s original profile generator, rendering functions and pilot. [Dhrubo Imtiaz](https://github.com/DhruboImtiaz) compared published dataset protocols, checked the pilot for background cues, added a separate simulation with new subjects and variable capture conditions, and checked file integrity and split assignments. The new test split remains reserved.

## CelebA-Spoof

[Dhrubo Imtiaz](https://github.com/DhruboImtiaz) adapted the [notebook](src/Face_Liveness_CelebA_Spoof.ipynb), [importer](src/celeba_spoof.py), metrics and tests for single-image data. This work reuses [@nwranka](https://github.com/nwranka)’s original CNN and training loop. Dhrubo verified the Drive archive index and labels in Colab, recorded the [audit findings](DATA_AUDIT.md), and added optional training exclusions with regression tests. Dhrubo also verified the subject-disjoint split against the official annotations in Colab and added local caching and integrity checks for the private dataset. Dhrubo traced the first conflicting crop to two training identities and added optional duplicate quarantine with tests for split isolation, test priority and corrected image indices. Dhrubo verified the [556,289 retained images](DATA_AUDIT.md#verified-prepared-data) after conversion and transfer to private storage and added GPU checks to Colab. The test set remains reserved.

## Experiment status

The archived metrics belong to the December 30 simulation. Access to licensed WMCA is pending. The December 31 checkpoint has completed training and validation only. It has not scored the test set. The temporary test fixtures never enter the project dataset.

Add the run ID, evidence and responsible teammate when a new experiment or report section is complete. Keep private files out of Git.
