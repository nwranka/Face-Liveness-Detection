"""Training loop and validation threshold freezing (Algorithm 2).

Key integrity guarantees:
1. Trains on the training split ONLY.
2. Uses binary cross-entropy loss: L(y, s) = -y log(s) - (1-y) log(1-s)
   implemented via BCEWithLogitsLoss on raw logits for numerical stability.
3. After EVERY epoch, runs a threshold grid search on the validation split ONLY
   to find tau* minimizing validation ACER.
4. Applies early stopping based on validation ACER (NOT training loss alone).
5. Saves the best model parameters AND best validation threshold tau* into
   `checkpoints/best_model.pth`, then freezes both.
6. NEVER accesses the test split during training or threshold selection.
"""

from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from src.config import ProjectConfig, get_device, set_global_seed
from src.metrics import compute_all_pad_metrics, select_best_threshold
from src.model import LivenessCNN


def _build_optimizer(model: nn.Module, cfg: ProjectConfig) -> torch.optim.Optimizer:
    name = cfg.optimizer.strip().lower()
    if name == "adam":
        return torch.optim.Adam(
            model.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay
        )
    if name == "adamw":
        return torch.optim.AdamW(
            model.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay
        )
    if name == "sgd":
        return torch.optim.SGD(
            model.parameters(),
            lr=cfg.learning_rate,
            momentum=0.9,
            weight_decay=cfg.weight_decay,
        )
    raise ValueError(f"Unsupported optimizer: {cfg.optimizer!r}")


@torch.no_grad()
def predict_loader(
    model: LivenessCNN,
    loader: DataLoader,
    device: torch.device,
    criterion: Optional[nn.Module] = None,
) -> Dict[str, object]:
    """Run inference over a DataLoader, returning live scores and metadata."""
    model.eval()
    total_loss = 0.0
    total_samples = 0
    scores: List[float] = []
    labels: List[int] = []
    categories: List[str] = []
    video_ids: List[str] = []
    subject_ids: List[str] = []
    paths: List[str] = []
    frame_idxs: List[int] = []
    bboxes: List[List[int]] = []

    for batch in loader:
        x = batch["image"].to(device, non_blocking=True)
        y = batch["label"].to(device, non_blocking=True)
        logits = model.forward_logits(x)
        if criterion is not None:
            loss = criterion(logits, y)
            bs = int(y.shape[0])
            total_loss += float(loss.item()) * bs
            total_samples += bs
        probs = torch.sigmoid(logits).detach().cpu().numpy()
        scores.extend(float(v) for v in probs)
        labels.extend(int(round(float(v))) for v in y.detach().cpu().numpy())
        categories.extend(list(batch["category"]))
        video_ids.extend(list(batch["video_id"]))
        subject_ids.extend(list(batch["subject_id"]))
        paths.extend(list(batch["path"]))
        frame_idxs.extend(int(v) for v in batch["frame_idx"])
        if "bbox" in batch:
            bboxes.extend(b.tolist() for b in batch["bbox"].detach().cpu())
        else:
            bboxes.extend([[-1, -1, -1, -1]] * int(y.shape[0]))

    avg_loss = float(total_loss / total_samples) if (criterion is not None and total_samples > 0) else None
    return {
        "loss": avg_loss,
        "labels": np.asarray(labels, dtype=np.int64),
        "scores": np.asarray(scores, dtype=np.float64),
        "categories": categories,
        "video_ids": video_ids,
        "subject_ids": subject_ids,
        "paths": paths,
        "frame_idxs": frame_idxs,
        "bboxes": bboxes,
    }


def train_and_freeze(
    model: LivenessCNN,
    train_loader: DataLoader,
    val_loader: DataLoader,
    cfg: ProjectConfig,
    protocol_info: Optional[Dict[str, object]] = None,
    device: Optional[torch.device] = None,
) -> Dict[str, object]:
    """Execute Algorithm 2: train CNN, select val threshold per epoch, freeze best."""
    set_global_seed(cfg.seed, cfg.deterministic)
    dev = device or get_device(prefer_cuda=True)
    model = model.to(dev)

    criterion = nn.BCEWithLogitsLoss()
    optimizer = _build_optimizer(model, cfg)
    scaler = torch.cuda.amp.GradScaler(enabled=(cfg.use_amp and dev.type == "cuda"))

    ckpt_path = cfg.checkpoint_path()
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    history_path = cfg.history_path()
    history_path.parent.mkdir(parents=True, exist_ok=True)

    best_val_acer = float("inf")
    best_epoch = 0
    best_threshold = 0.5
    best_val_metrics: Dict[str, object] = {}
    epochs_without_improvement = 0
    stop_reason = "max_epochs_reached"

    history: Dict[str, List[float]] = {
        "epoch": [],
        "train_loss": [],
        "val_loss": [],
        "val_threshold": [],
        "val_bpcer": [],
        "val_apcer": [],
        "val_acer": [],
        "val_apcer_3d": [],
        "epoch_seconds": [],
    }

    print(
        f"Starting training on {dev} | optimizer={cfg.optimizer} lr={cfg.learning_rate} "
        f"batch_size={cfg.batch_size} max_epochs={cfg.max_epochs} "
        f"early_stopping_patience={cfg.early_stopping_patience}"
    )

    for epoch in range(1, cfg.max_epochs + 1):
        t0 = time.time()
        model.train()
        running_loss = 0.0
        seen = 0

        pbar = tqdm(train_loader, desc=f"Epoch {epoch:02d}/{cfg.max_epochs}", leave=False)
        for batch in pbar:
            x = batch["image"].to(dev, non_blocking=True)
            y = batch["label"].to(dev, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast(enabled=(cfg.use_amp and dev.type == "cuda")):
                logits = model.forward_logits(x)
                loss = criterion(logits, y)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            bs = int(y.shape[0])
            running_loss += float(loss.item()) * bs
            seen += bs
            pbar.set_postfix(loss=f"{loss.item():.4f}")

        train_loss = running_loss / max(1, seen)

        # Validation pass (Algorithm 3 on validation split)
        val_out = predict_loader(model, val_loader, dev, criterion=criterion)
        tau_star, val_tau_summary, _ = select_best_threshold(
            val_labels=val_out["labels"],
            val_scores=val_out["scores"],
            num_points=cfg.threshold_grid_points,
            t_min=cfg.threshold_min,
            t_max=cfg.threshold_max,
        )
        val_detailed = compute_all_pad_metrics(
            labels=val_out["labels"],
            scores=val_out["scores"],
            categories=val_out["categories"],
            threshold=tau_star,
            mask_3d_categories=cfg.mask_3d_categories,
        )
        elapsed = time.time() - t0

        history["epoch"].append(epoch)
        history["train_loss"].append(float(train_loss))
        history["val_loss"].append(float(val_out["loss"]))
        history["val_threshold"].append(float(tau_star))
        history["val_bpcer"].append(float(val_tau_summary["bpcer"]))
        history["val_apcer"].append(float(val_tau_summary["apcer"]))
        history["val_acer"].append(float(val_tau_summary["acer"]))
        history["val_apcer_3d"].append(
            float(val_detailed["apcer_3d"]) if val_detailed["apcer_3d"] is not None else float("nan")
        )
        history["epoch_seconds"].append(float(elapsed))

        val_acer = float(val_tau_summary["acer"])
        improved = val_acer < (best_val_acer - 1e-12)
        marker = " *BEST*" if improved else ""

        apcer3d_str = (
            f"{val_detailed['apcer_3d']:.4f}"
            if val_detailed["apcer_3d"] is not None
            else "N/A"
        )
        print(
            f"Epoch {epoch:02d}/{cfg.max_epochs} ({elapsed:5.1f}s) | "
            f"train_loss={train_loss:.4f} val_loss={val_out['loss']:.4f} | "
            f"tau*={tau_star:.3f} val_BPCER={val_tau_summary['bpcer']:.4f} "
            f"val_APCER={val_tau_summary['apcer']:.4f} val_ACER={val_acer:.4f} "
            f"val_APCER3D={apcer3d_str}{marker}"
        )

        if improved:
            best_val_acer = val_acer
            best_epoch = epoch
            best_threshold = float(tau_star)
            best_val_metrics = val_detailed
            epochs_without_improvement = 0

            checkpoint = {
                "model_state_dict": model.state_dict(),
                "model_spec": {
                    "in_channels": model.in_channels,
                    "image_size": model.image_size,
                    "conv_channels": list(model.conv_channels),
                    "kernel_size": model.kernel_size,
                    "conv_padding": model.conv_padding,
                    "parameter_breakdown": model.parameter_breakdown(),
                },
                "frozen_threshold": best_threshold,
                "best_epoch": best_epoch,
                "best_val_metrics": best_val_metrics,
                "config": cfg.to_dict(),
                "protocol_info": protocol_info or {},
                "seed": cfg.seed,
                "saved_at_utc": datetime.now(timezone.utc).isoformat(),
                "frozen": True,
                "test_already_scored": False,
            }
            torch.save(checkpoint, ckpt_path)
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= cfg.early_stopping_patience:
                stop_reason = f"early_stopping_patience_{cfg.early_stopping_patience}"
                print(
                    f"\nEarly stopping triggered at epoch {epoch} "
                    f"(no val ACER improvement for {cfg.early_stopping_patience} epochs)."
                )
                break

    # Save complete training history JSON
    history_payload = {
        "best_epoch": best_epoch,
        "stopped_epoch": int(history["epoch"][-1]),
        "stop_reason": stop_reason,
        "frozen_threshold": best_threshold,
        "best_val_acer": best_val_acer,
        "history": history,
    }
    with history_path.open("w", encoding="utf-8") as f:
        json.dump(history_payload, f, indent=2)

    print("\n" + "=" * 68)
    print("TRAINING COMPLETE — MODEL & THRESHOLD FROZEN")
    print("=" * 68)
    print(f"Best epoch          : {best_epoch} (stopped at epoch {history['epoch'][-1]})")
    print(f"Stop reason         : {stop_reason}")
    print(f"Frozen threshold tau: {best_threshold:.4f}")
    print(f"Val BPCER           : {best_val_metrics.get('bpcer')}")
    print(f"Val APCER           : {best_val_metrics.get('apcer')}")
    print(f"Val ACER            : {best_val_metrics.get('acer')}")
    print(f"Checkpoint saved to : {ckpt_path}")
    print(f"History saved to    : {history_path}")
    print("=" * 68)

    return history_payload


def load_frozen_checkpoint(
    ckpt_path: str | Path,
    device: Optional[torch.device] = None,
) -> Tuple[LivenessCNN, float, Dict[str, object]]:
    """Load the frozen best model and its frozen validation threshold."""
    p = Path(ckpt_path)
    if not p.exists():
        raise FileNotFoundError(f"Frozen checkpoint not found: {p}")

    dev = device or get_device(prefer_cuda=True)
    ckpt = torch.load(p, map_location=dev, weights_only=False)
    spec = ckpt["model_spec"]
    model = LivenessCNN(
        in_channels=int(spec["in_channels"]),
        image_size=int(spec["image_size"]),
        conv_channels=tuple(spec["conv_channels"]),
        kernel_size=int(spec["kernel_size"]),
        conv_padding=int(spec["conv_padding"]),
    ).to(dev)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    for param in model.parameters():
        param.requires_grad = False

    frozen_tau = float(ckpt["frozen_threshold"])
    return model, frozen_tau, ckpt
