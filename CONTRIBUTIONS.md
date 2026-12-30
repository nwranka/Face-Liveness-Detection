# Team contributions

CSE425 / EEE474 · Face liveness detection with 3D-mask rejection

| Team member | Work completed | Evidence |
| --- | --- | --- |
| [@nwranka](https://github.com/nwranka) | Created the initial project, WMCA loading and identity checks, RGB CNN, training and validation loop, evaluation plots, error analysis and first Colab notebook. | [Initial implementation · e6be3aa](https://github.com/nwranka/Face-Liveness-Detection/commit/e6be3aa2fad419d93659405f1906077a20494218) |
| [Dhrubo Imtiaz](https://github.com/DhruboImtiaz) | Consolidated the pipeline into one notebook with AI assistance. Set up inspection using real WMCA training frames, aligned validation and evaluation at the video level, separated paper masks, added run safeguards and revised the instructions. | [WMCA inspection · baa35ac](https://github.com/nwranka/Face-Liveness-Detection/commit/baa35ac28a6fa12e456b7aad9de45351dc21ea6f) · [Initial consolidation · 7e73bb5](https://github.com/nwranka/Face-Liveness-Detection/commit/7e73bb553e77444f873ffdb102ed3300581a5673) |

## Work after the initial notebook

| Contributor | Completed work | Evidence |
| --- | --- | --- |
| [@nwranka](https://github.com/nwranka) | Built the procedural RGB simulator and Python runner. Trained the 35-epoch pilot, saved the checkpoint and published frame-based evaluation, secondary clip metrics, plots and error examples. | [Pilot implementation](https://github.com/nwranka/Face-Liveness-Detection/commit/b930f4f84582a5838184ec886f042024fbdad954) · [Pilot metrics](results/metrics.json) |
| [Dhrubo Imtiaz](https://github.com/DhruboImtiaz) | With AI assistance, integrated the shared pipeline into Colab, separated dataset checks, aligned validation and testing by clip, separated paper masks, added unique-clip error analysis, protected saved runs and updated the documentation and tests. | [Pipeline changes](https://github.com/nwranka/Face-Liveness-Detection/commit/1ac219738970fa99691597c10714cceccaceda3d) · [Tests](https://github.com/nwranka/Face-Liveness-Detection/commit/8aa3bbbc9645605454034788c86e0313921dde15) · [Notebook](src/Face_Liveness_WMCA.ipynb) |

## Experiment status

The archived metrics belong to the December 30 simulation. Access to licensed WMCA is pending. The revised clip-level workflow has no new reported research results yet. The temporary test fixtures never enter the project dataset.

Add the run ID, evidence and responsible teammate when a new experiment or report section is complete. Keep private files out of Git.
