"""End-to-end reproducible runner for Face Liveness Detection (Algorithms 1–3).

Runs:
  1. Synthetic WMCA-format dataset generation (if missing).
  2. Directory inspection & identity-disjoint manifest verification.
  3. Exploratory plots (class distribution + sample face crops).
  4. Exact reference LivenessCNN (36,129 params) trained from scratch on train only.
  5. Per-epoch validation threshold selection & freezing (best val ACER).
  6. Single frozen test evaluation at tau* + all 8 plots + error analysis + metrics.json.

Usage:
    python -m src.run_pipeline
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader

from src.config import ProjectConfig, get_device, set_global_seed
from src.dataset import (
    FaceCropper,
    WMCAFrameDataset,
    build_frame_manifest,
    build_transforms,
    inspect_directory,
    print_directory_inspection,
)
from src.evaluate import (
    evaluate_frozen_test,
    plot_class_distribution,
    plot_sample_categories,
    plot_training_curves,
)
from src.generate_synthetic_dataset import generate_synthetic_dataset
from src.metrics import sweep_thresholds
from src.model import LivenessCNN, format_model_summary
from src.train import load_frozen_checkpoint, predict_loader, train_and_freeze


def run_all(
    data_root: str = "data/synthetic_wmca",
    frames_per_video: int = 5,
    max_epochs: int = 35,
    patience: int = 8,
    seed: int = 42,
    regenerate_data: bool = False,
) -> None:
    data_path = Path(data_root)
    protocol_csv = data_path / "protocol.csv"

    if regenerate_data or not protocol_csv.exists():
        print("=== Step 1: Generating Procedural Augmented Synthetic Dataset ===")
        generate_synthetic_dataset(
            out_dir=data_path,
            frames_per_video=frames_per_video,
            seed=seed,
        )

    cfg = ProjectConfig(
        seed=seed,
        deterministic=True,
        dataset_name="Synthetic-WMCA-RGB (Procedural Augmented)",
        protocol="synthetic_grandtest_72subj",
        data_root=str(data_path),
        protocol_file=str(protocol_csv),
        image_size=112,
        frames_per_video=frames_per_video,
        frame_sampling="uniform",
        assume_precropped=True,
        batch_size=32,
        learning_rate=1e-3,
        max_epochs=max_epochs,
        early_stopping_patience=patience,
        num_workers=0,  # Reliable across Windows/Linux/Colab
        project_dir=".",
    )

    set_global_seed(cfg.seed, cfg.deterministic)
    device = get_device(prefer_cuda=True)
    print(f"Running on device: {device}")

    print("\n=== Step 2: Inspecting Dataset & Verifying Identity Disjointness ===")
    dir_info = inspect_directory(cfg.data_root)
    print_directory_inspection(dir_info)

    video_df, frame_df, subject_stats = build_frame_manifest(cfg, verbose=True)

    results_dir = Path(cfg.project_dir) / cfg.results_dir
    results_dir.mkdir(parents=True, exist_ok=True)

    print("\n=== Step 3: Generating EDA Plots ===")
    plot_class_distribution(frame_df, save_path=results_dir / "class_distribution.png")
    plt.close()
    plot_sample_categories(
        frame_df,
        cropper=FaceCropper(assume_precropped=True),
        image_size=cfg.image_size,
        save_path=results_dir / "sample_categories.png",
    )
    plt.close()

    train_df = frame_df[frame_df["split"] == "train"].reset_index(drop=True)
    val_df = frame_df[frame_df["split"] == "val"].reset_index(drop=True)
    test_df = frame_df[frame_df["split"] == "test"].reset_index(drop=True)

    train_tf, eval_tf = build_transforms(cfg.image_size)
    cropper = FaceCropper(assume_precropped=cfg.assume_precropped, bbox_margin=cfg.bbox_margin)

    train_ds = WMCAFrameDataset(train_df, transform=train_tf, cropper=cropper)
    val_ds = WMCAFrameDataset(val_df, transform=eval_tf, cropper=cropper)
    test_ds = WMCAFrameDataset(test_df, transform=eval_tf, cropper=cropper)

    train_loader = DataLoader(train_ds, batch_size=cfg.batch_size, shuffle=True, num_workers=cfg.num_workers)
    val_loader = DataLoader(val_ds, batch_size=cfg.batch_size, shuffle=False, num_workers=cfg.num_workers)
    test_loader = DataLoader(test_ds, batch_size=cfg.batch_size, shuffle=False, num_workers=cfg.num_workers)

    print("\n=== Step 4: Building Reference LivenessCNN (Algorithm 1) ===")
    model = LivenessCNN(
        in_channels=3,
        image_size=cfg.image_size,
        conv_channels=tuple(cfg.conv_channels),
        kernel_size=cfg.kernel_size,
        conv_padding=cfg.conv_padding,
    )
    print(format_model_summary(model))

    protocol_info = {
        "dataset_source": "Procedural Augmented Synthetic RGB Face-PAD (WMCA taxonomy)",
        "reason_for_synthetic": "Official Idiap WMCA EULA signatory access unavailable",
        "subject_stats": subject_stats,
        "video_counts_by_split": {k: int(v) for k, v in video_df["split"].value_counts().items()},
        "frame_counts_by_split": {k: int(v) for k, v in frame_df["split"].value_counts().items()},
        "test_counts_by_category": {
            k: int(v) for k, v in test_df["category"].value_counts().items()
        },
        "test_3d_mask_frames": int(test_df["category"].isin(cfg.mask_3d_categories).sum()),
    }

    print("\n=== Step 5: Training CNN & Freezing Best Validation Threshold (Algorithm 2) ===")
    history_payload = train_and_freeze(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        cfg=cfg,
        protocol_info=protocol_info,
        device=device,
    )
    plot_training_curves(history_payload, save_path=results_dir / "training_curves.png")
    plt.close()

    # Compute validation sweep at frozen checkpoint for val_threshold_curve.png
    frozen_model, _, _ = load_frozen_checkpoint(cfg.checkpoint_path(), device=device)
    val_out = predict_loader(frozen_model, val_loader, device, criterion=None)
    val_sweep = sweep_thresholds(
        val_out["labels"],
        val_out["scores"],
        num_points=cfg.threshold_grid_points,
        t_min=cfg.threshold_min,
        t_max=cfg.threshold_max,
    )

    print("\n=== Step 6: Single Frozen Test Evaluation & Error Analysis (Algorithm 3) ===")
    evaluate_frozen_test(
        cfg=cfg,
        test_loader=test_loader,
        val_sweep=val_sweep,
        device=device,
        allow_rescore=False,
    )


def _main() -> None:
    parser = argparse.ArgumentParser(description="Run full Face Liveness Detection pipeline.")
    parser.add_argument("--data-root", default="data/synthetic_wmca")
    parser.add_argument("--frames-per-video", type=int, default=5)
    parser.add_argument("--max-epochs", type=int, default=35)
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--regenerate-data", action="store_true")
    args = parser.parse_args()
    run_all(
        data_root=args.data_root,
        frames_per_video=args.frames_per_video,
        max_epochs=args.max_epochs,
        patience=args.patience,
        seed=args.seed,
        regenerate_data=args.regenerate_data,
    )


if __name__ == "__main__":
    _main()
