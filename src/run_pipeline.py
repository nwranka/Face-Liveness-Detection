"""Shared entry points for Colab and the command line."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader

from src import celeba_spoof, simulation_v2
from src.data_checks import verify_media
from src.config import ProjectConfig, get_device, set_global_seed
from src.dataset import FaceCropper, WMCAFrameDataset, build_frame_manifest, build_transforms
from src.evaluate import (
    evaluate_frozen_test, plot_class_distribution, plot_sample_categories,
    plot_training_curves, plot_val_threshold_curve, print_metrics_table,
)
from src.generate_synthetic_dataset import generate_synthetic_dataset
from src.metrics import CELEBA_MASKS, validation_operating_point
from src.model import LivenessCNN, format_model_summary
from src.protocol import validate_protocol
from src.train import load_frozen_checkpoint, predict_loader, train_and_freeze

SOURCES = {
    "celeba_spoof": ("CelebA-Spoof", celeba_spoof.PROTOCOL),
    "simulation": ("Procedural RGB simulation", "simulation_72"),
    "simulation_v2": ("Procedural RGB simulation v2", "simulation_v2"),
    "augmented": ("User-supplied augmented RGB", "custom_split"),
    "wmca": ("WMCA", "grandtest"),
}


def prepare(source="celeba_spoof", data_root=None, run_dir="runs/celeba_spoof/baseline-01", seed=42,
            frames_per_video=5, max_epochs=35, patience=8):
    """Only simulation modes can create data. Always check the selected manifest."""
    if source not in SOURCES or min(frames_per_video, max_epochs, patience) < 1:
        raise ValueError("Check the source, frame count, epochs and patience.")
    if source == "celeba_spoof":
        root = Path(data_root or celeba_spoof.DEFAULT).resolve()
        frames, report = celeba_spoof.load_prepared(root)
        cfg = ProjectConfig(
            seed=seed, dataset_name="CelebA-Spoof", protocol=celeba_spoof.PROTOCOL,
            data_root=str(root), protocol_file=str(root/"protocol.csv"),
            frames_per_video=1, eval_aggregation="image", mask_3d_categories=list(CELEBA_MASKS),
            bbox_margin=0, max_epochs=max_epochs, early_stopping_patience=patience,
            num_workers=0, project_dir=str(Path(run_dir).resolve()),
        )
        details = dict(dataset_source=cfg.dataset_name, threshold_unit="image", seed=seed,
                       mask_categories=list(CELEBA_MASKS), manifest_sha256=report["sha256"]["protocol.csv"],
                       dataset_report=report)
        print(cfg.dataset_name, report["validation"])
        print(frames.groupby(["category", "split"]).size().unstack(fill_value=0))
        print("Excluded images", report["exclusions"])
        return cfg, frames, details
    if not data_root and source not in {"simulation", "simulation_v2"}:
        raise ValueError("Specify a data root for your own files.")
    default = "data/simulation_v2" if source == "simulation_v2" else "data/synthetic_wmca"
    root = Path(data_root or default).resolve()
    manifest = root / ("grandtest.csv" if source == "wmca" else "protocol.csv")
    metadata = root / "dataset_metadata.json"
    if source == "simulation":
        if not manifest.exists():
            if root.exists() and any(root.iterdir()):
                raise FileExistsError("Use an empty directory for new simulated data.")
            generate_synthetic_dataset(root, frames_per_video=frames_per_video, seed=seed)
        info = json.loads(metadata.read_text(encoding="utf-8"))
        if info["seed"] != seed or info["frames_per_video"] != frames_per_video:
            raise ValueError("Cached simulation differs. Choose a new data directory.")
    elif source == "simulation_v2":
        if not manifest.exists():
            simulation_v2.generate(root, frames_per_video)
        info = json.loads(metadata.read_text(encoding="utf-8"))
        if (info.get("dataset_name") != source or info.get("seed") != simulation_v2.DATA_SEED
                or info.get("frames_per_video") != frames_per_video):
            raise ValueError("Select the matching simulation version and frame count.")
    elif metadata.exists() and any(tag in metadata.read_text(encoding="utf-8")
                                   for tag in ("Synthetic-WMCA", "simulation_v2")):
        raise ValueError("Select simulation for the generated dataset.")
    if not manifest.is_file():
        raise FileNotFoundError(manifest)

    required = {"path", "split", "subject_id", "category", "label"}
    with manifest.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if not required.issubset(reader.fieldnames or []):
            raise ValueError(f"Manifest requires columns {sorted(required)}")
        rows = list(reader)
        for line, row in enumerate(rows, start=2):
            if not all((row.get(key) or "").strip() for key in required) or row["label"] not in {"0", "1"}:
                raise ValueError(f"Incomplete row or invalid label on line {line}")
            if not (root / row["path"]).resolve().is_relative_to(root):
                raise ValueError("Media must remain under the dataset root.")

    # Preserve the original pilot checkpoint metadata for exact replay.
    if source != "simulation":
        media_sha256 = verify_media(root, rows, source)
    name, protocol = SOURCES[source]
    cfg = ProjectConfig(
        seed=seed, dataset_name=name, protocol=protocol, data_root=str(root),
        protocol_file=str(manifest), frames_per_video=frames_per_video,
        max_epochs=max_epochs, early_stopping_patience=patience, num_workers=0,
        project_dir=str(Path(run_dir).resolve()),
    )
    videos, frames, subjects = build_frame_manifest(cfg, verbose=False)
    counts = validate_protocol(source, videos.to_dict("records"), frames["video_id"].tolist(),
                               frames_per_video)
    details = {
        "dataset_source": name, "subject_stats": subjects, "clip_counts": counts,
        "manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest(),
        "frames_per_video": frames_per_video, "seed": seed,
        "threshold_unit": "video", "mask_categories": list(cfg.mask_3d_categories),
    }
    if source != "simulation":
        details["media_sha256"] = media_sha256
    if source == "simulation_v2":
        details["data_seed"] = simulation_v2.DATA_SEED
    print(name, subjects)
    print(videos.groupby(["category", "split"]).size().unstack(fill_value=0))
    return cfg, frames, details


def inspect(cfg, frames, details):
    folder = Path(cfg.project_dir) / "inspection"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "protocol.json").write_text(json.dumps(details, indent=2), encoding="utf-8")
    plot_class_distribution(frames, save_path=folder / "class_distribution.png")
    plt.close()
    training = frames[frames.split == "train"].drop_duplicates("video_id")
    plot_sample_categories(training, save_path=folder / "sample_categories.png")
    plt.close()


def loader(cfg, frames, split):
    training = split == "train"
    train_tf, eval_tf = build_transforms(cfg.image_size)
    rows = frames[frames.split == split].reset_index(drop=True)
    dataset = WMCAFrameDataset(rows, transform=train_tf if training else eval_tf,
                               cropper=FaceCropper(assume_precropped=True))
    return DataLoader(dataset, batch_size=cfg.batch_size, shuffle=training,
                      num_workers=cfg.num_workers, pin_memory=get_device().type == "cuda")


def train(cfg, frames, details):
    output = cfg.history_path().parent
    if any(p.exists() for p in (cfg.checkpoint_path(), cfg.history_path(), cfg.metrics_path(),
                               Path(cfg.project_dir) / "test.started")):
        raise FileExistsError("This run already has artifacts. Choose a new run directory.")
    set_global_seed(cfg.seed, cfg.deterministic)
    device = get_device()
    model = LivenessCNN(in_channels=3, image_size=cfg.image_size,
                        conv_channels=tuple(cfg.conv_channels), kernel_size=cfg.kernel_size,
                        conv_padding=cfg.conv_padding)
    print(format_model_summary(model))
    val_loader = loader(cfg, frames, "val")
    history = train_and_freeze(model, loader(cfg, frames, "train"), val_loader,
                               cfg, protocol_info=details, device=device)
    plot_training_curves(history, save_path=output / "training_curves.png")
    plt.close()
    best, tau, _ = load_frozen_checkpoint(cfg.checkpoint_path(), device)
    predictions = predict_loader(best, val_loader, device)
    _, _, sweep, _ = validation_operating_point(predictions, cfg)
    plot_val_threshold_curve(sweep, tau, save_path=output / "val_threshold_curve.png")
    plt.close()
    return history


def evaluate(cfg, frames, details):
    if not cfg.history_path().exists():
        raise FileNotFoundError("Complete training before evaluating.")
    return evaluate_frozen_test(cfg, loader(cfg, frames, "test"), protocol_info=details)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", nargs="?", default="inspect",
                        choices=["inspect", "train", "evaluate", "review"])
    parser.add_argument("--source", choices=SOURCES, default="celeba_spoof")
    parser.add_argument("--data-root")
    parser.add_argument("--run-dir")
    parser.add_argument("--frames-per-video", type=int, default=5)
    parser.add_argument("--max-epochs", type=int, default=35)
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    args = vars(parser.parse_args())
    stage = args.pop("stage")
    if not args["run_dir"]:
        args["run_dir"] = str(Path("runs") / args["source"] / "baseline-01")
    if stage == "review":
        print_metrics_table(Path(args["run_dir"]) / "results/metrics.json")
        return
    action = {"inspect": inspect, "train": train, "evaluate": evaluate}[stage]
    action(*prepare(**args))


if __name__ == "__main__":
    main()
