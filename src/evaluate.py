"""Frozen test evaluation, visualizations, error analysis, and CLI table reprinter.

Implements Algorithm 3 of the project specification:
- Scores the held-out test set at the FROZEN validation threshold ONLY.
- Computes pooled BPCER, APCER, ACER, combined APCER_3D, 3D-mask rejection rate,
  and separate APCER rows for print, replay, rigidmask, flexiblemask, papermask,
  fakehead, and glasses.
- Generates all 8 publication-quality visualizations.
- Saves up to 4 bona fide false rejects and up to 4 3D-mask false accepts
  (honestly reporting if fewer than 4 exist, plus nearest errors when empty).
- Writes `results/metrics.json`.
- Supports `python -m src.evaluate --print-table` to reprint the exact test
  table from `results/metrics.json` without re-scoring test data.
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
from PIL import Image
from torch.utils.data import DataLoader

from src.config import ProjectConfig, get_device
from src.dataset import FaceCropper, load_rgb_frame
from src.metrics import (
    aggregate_scores_by_video,
    compute_all_pad_metrics,
    sweep_thresholds,
)
from src.model import LivenessCNN
from src.train import load_frozen_checkpoint, predict_loader


def _fmt_rate(val: Optional[float], pct: bool = False) -> str:
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return "N/A"
    return f"{val * 100:.2f}%" if pct else f"{val:.4f}"


def build_results_table_df(metrics: Dict[str, object]) -> pd.DataFrame:
    """Create the standardized test results table required by the assignment."""
    pc: Dict[str, Dict[str, Optional[float]]] = metrics["per_category"]  # type: ignore[assignment]
    rows = [
        ("BPCER (Bona fide rejected)", _fmt_rate(metrics.get("bpcer")), _fmt_rate(metrics.get("bpcer"), True), f"{metrics.get('fn_live_rejected', 0)} / {metrics.get('n_live', 0)}"),
        ("APCER (Pooled attacks accepted)", _fmt_rate(metrics.get("apcer")), _fmt_rate(metrics.get("apcer"), True), f"{metrics.get('fp_attack_accepted', 0)} / {metrics.get('n_attack', 0)}"),
        ("ACER ((APCER + BPCER) / 2)", _fmt_rate(metrics.get("acer")), _fmt_rate(metrics.get("acer"), True), "—"),
        (f"APCER3D ({', '.join(metrics.get('mask_3d_definition', []))})", _fmt_rate(metrics.get("apcer_3d")), _fmt_rate(metrics.get("apcer_3d"), True), f"{metrics.get('fa_3d_mask', 0)} / {metrics.get('n_3d_mask', 0)}"),
        ("3D-mask rejection rate (1 - APCER3D)", _fmt_rate(metrics.get("mask_3d_rejection_rate")), _fmt_rate(metrics.get("mask_3d_rejection_rate"), True), "—"),
        ("Print APCER", _fmt_rate(pc["print"]["apcer"]), _fmt_rate(pc["print"]["apcer"], True), f"{pc['print']['n_accepted']} / {pc['print']['n_samples']}"),
        ("Replay APCER", _fmt_rate(pc["replay"]["apcer"]), _fmt_rate(pc["replay"]["apcer"], True), f"{pc['replay']['n_accepted']} / {pc['replay']['n_samples']}"),
        ("Rigid-mask APCER", _fmt_rate(pc["rigidmask"]["apcer"]), _fmt_rate(pc["rigidmask"]["apcer"], True), f"{pc['rigidmask']['n_accepted']} / {pc['rigidmask']['n_samples']}"),
        ("Flexible-mask APCER", _fmt_rate(pc["flexiblemask"]["apcer"]), _fmt_rate(pc["flexiblemask"]["apcer"], True), f"{pc['flexiblemask']['n_accepted']} / {pc['flexiblemask']['n_samples']}"),
        ("Paper-mask APCER", _fmt_rate(pc["papermask"]["apcer"]), _fmt_rate(pc["papermask"]["apcer"], True), f"{pc['papermask']['n_accepted']} / {pc['papermask']['n_samples']}"),
        ("Fake-head APCER", _fmt_rate(pc["fakehead"]["apcer"]), _fmt_rate(pc["fakehead"]["apcer"], True), f"{pc['fakehead']['n_accepted']} / {pc['fakehead']['n_samples']}"),
        ("Glasses (partial) APCER", _fmt_rate(pc["glasses"]["apcer"]), _fmt_rate(pc["glasses"]["apcer"], True), f"{pc['glasses']['n_accepted']} / {pc['glasses']['n_samples']}"),
        ("APCER3D (rigid + flexible only)", _fmt_rate(metrics.get("apcer_3d_rigid_flexible_only")), _fmt_rate(metrics.get("apcer_3d_rigid_flexible_only"), True), f"n={metrics.get('n_3d_rigid_flexible', 0)}"),
    ]
    return pd.DataFrame(rows, columns=["Metric", "Value", "Percent", "Errors / Total"])


def print_metrics_table(metrics_json_path: str | Path) -> None:
    """Read `results/metrics.json` and print the exact test results table."""
    p = Path(metrics_json_path)
    if not p.exists():
        raise FileNotFoundError(
            f"Metrics file not found: {p}. Run training and frozen test evaluation first."
        )
    with p.open("r", encoding="utf-8") as f:
        payload = json.load(f)

    test_m = payload["test_metrics"]
    print("=" * 78)
    print("WMCA FACE LIVENESS DETECTION — FROZEN TEST RESULTS (from metrics.json)")
    print("=" * 78)
    print(f"Protocol          : {payload.get('protocol', 'grandtest')}")
    print(f"Frozen threshold  : {payload['frozen_threshold']:.4f} (selected on validation split ONLY)")
    print(f"Best val epoch    : {payload.get('best_epoch')}")
    print(f"Aggregation level : {payload.get('eval_aggregation', 'frame')}")
    print(f"3D-mask set       : {test_m.get('mask_3d_definition')}")
    print(f"Evaluated at (UTC): {payload.get('evaluated_at_utc')}")
    print("-" * 78)
    df = build_results_table_df(test_m)
    print(df.to_string(index=False))
    print("=" * 78)


# ---------------------------------------------------------------------------
# Visualizations (8 publication-quality plots)
# ---------------------------------------------------------------------------

def plot_class_distribution(frame_df: pd.DataFrame, save_path: Optional[str | Path] = None) -> plt.Figure:
    """Plot 1: Class distribution across train, validation, and test splits."""
    ct = pd.crosstab(frame_df["category"], frame_df["split"])
    order_cols = [c for c in ("train", "val", "test") if c in ct.columns]
    ct = ct[order_cols]

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    ct.plot(kind="bar", ax=axes[0], colormap="Set2", edgecolor="black", linewidth=0.5)
    axes[0].set_title("Presentation Category Distribution by Split (Frames)")
    axes[0].set_xlabel("Category")
    axes[0].set_ylabel("Number of Frames")
    axes[0].tick_params(axis="x", rotation=35)
    axes[0].grid(axis="y", alpha=0.3)

    bin_ct = pd.crosstab(frame_df["split"], frame_df["binary_label"]).rename(
        columns={0: "Attack (0)", 1: "Bona fide (1)"}
    )
    bin_ct = bin_ct.reindex([c for c in ("train", "val", "test") if c in bin_ct.index])
    bin_ct.plot(kind="bar", stacked=True, ax=axes[1], color=["#d95f02", "#1b9e77"], edgecolor="black", linewidth=0.5)
    axes[1].set_title("Binary Class Balance by Split (Frames)")
    axes[1].set_xlabel("Split")
    axes[1].set_ylabel("Number of Frames")
    axes[1].tick_params(axis="x", rotation=0)
    axes[1].grid(axis="y", alpha=0.3)

    plt.tight_layout()
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=180, bbox_inches="tight")
    return fig


def plot_sample_categories(
    frame_df: pd.DataFrame,
    categories: Sequence[str] = ("bona_fide", "print", "replay", "rigidmask", "flexiblemask", "papermask", "fakehead", "glasses"),
    samples_per_cat: int = 3,
    cropper: Optional[FaceCropper] = None,
    image_size: int = 112,
    save_path: Optional[str | Path] = None,
) -> plt.Figure:
    """Plot 2: Sample face crops from each available attack category."""
    available = [c for c in categories if (frame_df["category"] == c).any()]
    n_rows = max(1, len(available))
    fig, axes = plt.subplots(n_rows, samples_per_cat, figsize=(samples_per_cat * 2.6, n_rows * 2.4))
    if n_rows == 1:
        axes = np.expand_dims(axes, axis=0)

    crop = cropper or FaceCropper(assume_precropped=True)
    for r, cat in enumerate(available):
        sub = frame_df[frame_df["category"] == cat]
        pick = sub.iloc[np.linspace(0, len(sub) - 1, min(samples_per_cat, len(sub)), dtype=int)]
        for c in range(samples_per_cat):
            ax = axes[r, c]
            if c < len(pick):
                row = pick.iloc[c]
                img = load_rgb_frame(row["path"], int(row["frame_idx"]))
                bbox = None
                if int(row["bbox_x2"]) > int(row["bbox_x1"]) and int(row["bbox_y2"]) > int(row["bbox_y1"]):
                    bbox = (int(row["bbox_x1"]), int(row["bbox_y1"]), int(row["bbox_x2"]), int(row["bbox_y2"]))
                face = Image.fromarray(crop.crop(img, bbox)).resize((image_size, image_size))
                ax.imshow(face)
                if c == 0:
                    ax.set_ylabel(cat, fontsize=10, fontweight="bold")
                ax.set_title(f"{row['split']} | subj {row['subject_id']}", fontsize=8)
            ax.set_xticks([])
            ax.set_yticks([])

    fig.suptitle("WMCA Sample Face Crops (112×112 RGB) by Category", fontsize=13, y=1.01)
    plt.tight_layout()
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=180, bbox_inches="tight")
    return fig


def plot_training_curves(history_payload: Dict[str, object], save_path: Optional[str | Path] = None) -> plt.Figure:
    """Plot 3: Training & validation loss + validation PAD metrics across epochs."""
    h = history_payload["history"]
    epochs = h["epoch"]  # type: ignore[index]
    best_ep = int(history_payload["best_epoch"])  # type: ignore[arg-type]

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    axes[0].plot(epochs, h["train_loss"], label="Train BCE Loss", marker="o", markersize=3)
    axes[0].plot(epochs, h["val_loss"], label="Validation BCE Loss", marker="s", markersize=3)
    axes[0].axvline(best_ep, color="green", linestyle="--", label=f"Best Val ACER (ep {best_ep})")
    axes[0].set_title("Training and Validation BCE Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Binary Cross-Entropy Loss")
    axes[0].grid(alpha=0.3)
    axes[0].legend()

    axes[1].plot(epochs, h["val_bpcer"], label="Val BPCER", linewidth=1.8)
    axes[1].plot(epochs, h["val_apcer"], label="Val APCER", linewidth=1.8)
    axes[1].plot(epochs, h["val_acer"], label="Val ACER", linewidth=2.2, color="black")
    if "val_apcer_3d" in h and not all(np.isnan(v) for v in h["val_apcer_3d"]):
        axes[1].plot(epochs, h["val_apcer_3d"], label="Val APCER3D", linestyle=":", linewidth=1.8)
    axes[1].axvline(best_ep, color="green", linestyle="--", label=f"Frozen Epoch ({best_ep})")
    axes[1].set_title("Validation PAD Error Rates per Epoch")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Error Rate")
    axes[1].set_ylim(-0.02, 1.02)
    axes[1].grid(alpha=0.3)
    axes[1].legend()

    plt.tight_layout()
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=180, bbox_inches="tight")
    return fig


def plot_val_threshold_curve(
    val_sweep: Dict[str, np.ndarray],
    frozen_tau: float,
    save_path: Optional[str | Path] = None,
) -> plt.Figure:
    """Plot 4: Validation BPCER, APCER, and ACER across candidate thresholds."""
    t = val_sweep["thresholds"]
    fig, ax = plt.subplots(figsize=(8.5, 5.2))
    ax.plot(t, val_sweep["bpcer"], label="Validation BPCER", linewidth=2)
    ax.plot(t, val_sweep["apcer"], label="Validation APCER", linewidth=2)
    ax.plot(t, val_sweep["acer"], label="Validation ACER", linewidth=2.4, color="black")
    ax.axvline(frozen_tau, color="crimson", linestyle="--", linewidth=1.8, label=f"Selected & Frozen τ = {frozen_tau:.3f}")
    ax.set_title("Validation Threshold Selection (Minimum ACER Rule)")
    ax.set_xlabel("Decision Threshold (τ)")
    ax.set_ylabel("Error Rate")
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(-0.02, 1.02)
    ax.grid(alpha=0.3)
    ax.legend()

    plt.tight_layout()
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=180, bbox_inches="tight")
    return fig


def plot_test_bpcer_vs_apcer(
    test_sweep: Dict[str, np.ndarray],
    frozen_tau: float,
    frozen_bpcer: float,
    frozen_apcer: float,
    save_path: Optional[str | Path] = None,
) -> plt.Figure:
    """Plot 5: Descriptive test BPCER vs APCER curve with frozen τ marked."""
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2))

    # Left: DET-style BPCER vs APCER tradeoff curve
    axes[0].plot(test_sweep["apcer"], test_sweep["bpcer"], linewidth=2.2, color="#2c7fb8", label="Test sweep (descriptive only)")
    axes[0].scatter(
        [frozen_apcer],
        [frozen_bpcer],
        color="crimson",
        s=110,
        zorder=5,
        label=f"Frozen τ={frozen_tau:.3f} (APCER={frozen_apcer:.3f}, BPCER={frozen_bpcer:.3f})",
    )
    axes[0].set_title("Test BPCER vs APCER Trade-off (Descriptive)")
    axes[0].set_xlabel("APCER (Attacks accepted as live)")
    axes[0].set_ylabel("BPCER (Bona fide rejected)")
    axes[0].set_xlim(-0.02, 1.02)
    axes[0].set_ylim(-0.02, 1.02)
    axes[0].grid(alpha=0.3)
    axes[0].legend(fontsize=8.5)

    # Right: Error rates vs threshold with frozen tau marked
    t = test_sweep["thresholds"]
    axes[1].plot(t, test_sweep["bpcer"], label="Test BPCER", linewidth=1.9)
    axes[1].plot(t, test_sweep["apcer"], label="Test APCER", linewidth=1.9)
    axes[1].plot(t, test_sweep["acer"], label="Test ACER", linewidth=2.1, color="black")
    axes[1].axvline(frozen_tau, color="crimson", linestyle="--", linewidth=1.8, label=f"Frozen τ = {frozen_tau:.3f}")
    axes[1].set_title("Test Error Rates vs Threshold (Descriptive Only)")
    axes[1].set_xlabel("Decision Threshold (τ)")
    axes[1].set_ylabel("Error Rate")
    axes[1].set_xlim(0.0, 1.0)
    axes[1].set_ylim(-0.02, 1.02)
    axes[1].grid(alpha=0.3)
    axes[1].legend(fontsize=8.5)

    plt.tight_layout()
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=180, bbox_inches="tight")
    return fig


def plot_confusion_matrix(test_metrics: Dict[str, object], save_path: Optional[str | Path] = None) -> plt.Figure:
    """Plot 6: Confusion matrix at the frozen validation threshold."""
    tn = int(test_metrics["tn_attack_rejected"])  # type: ignore[arg-type]
    fp = int(test_metrics["fp_attack_accepted"])  # type: ignore[arg-type]
    fn = int(test_metrics["fn_live_rejected"])    # type: ignore[arg-type]
    tp = int(test_metrics["tp_live_accepted"])    # type: ignore[arg-type]
    cm = np.array([[tn, fp], [fn, tp]])

    row_sums = cm.sum(axis=1, keepdims=True)
    pct = np.divide(cm, row_sums, out=np.zeros_like(cm, dtype=float), where=row_sums > 0) * 100.0
    annot = np.array([[f"{cm[i, j]}\n({pct[i, j]:.1f}%)" for j in range(2)] for i in range(2)])

    fig, ax = plt.subplots(figsize=(6.2, 5.2))
    sns.heatmap(
        cm,
        annot=annot,
        fmt="",
        cmap="Blues",
        cbar=True,
        xticklabels=["Pred: Attack (Reject)", "Pred: Live (Accept)"],
        yticklabels=["True: Attack (0)", "True: Bona fide (1)"],
        ax=ax,
    )
    tau = float(test_metrics["threshold"])  # type: ignore[arg-type]
    ax.set_title(f"Test Confusion Matrix at Frozen Threshold τ = {tau:.3f}")
    plt.tight_layout()
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=180, bbox_inches="tight")
    return fig


def plot_attack_comparisons(test_metrics: Dict[str, object], save_path: Optional[str | Path] = None) -> plt.Figure:
    """Plots 7 & 8: Attack-specific APCER chart + 3D-mask vs print/replay chart."""
    pc: Dict[str, Dict[str, Optional[float]]] = test_metrics["per_category"]  # type: ignore[assignment]
    cats_order = ["print", "replay", "rigidmask", "flexiblemask", "papermask", "fakehead", "glasses"]
    labels_p7, vals_p7 = [], []
    for c in cats_order:
        if c in pc and pc[c]["apcer"] is not None:
            labels_p7.append(c)
            vals_p7.append(float(pc[c]["apcer"]) * 100.0)

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2))

    colors_p7 = ["#4daf4a" if c in ("print", "replay") else ("#e41a1c" if c in test_metrics["mask_3d_definition"] else "#984ea3") for c in labels_p7]
    bars1 = axes[0].bar(labels_p7, vals_p7, color=colors_p7, edgecolor="black", linewidth=0.6)
    for b, v in zip(bars1, vals_p7):
        axes[0].text(b.get_x() + b.get_width() / 2, v + 1.2, f"{v:.1f}%", ha="center", va="bottom", fontsize=9)
    axes[0].set_title("Attack-Specific APCER (% Accepted as Live)")
    axes[0].set_xlabel("Attack Category")
    axes[0].set_ylabel("APCER (%)")
    axes[0].set_ylim(0, max(105.0, (max(vals_p7) + 15.0) if vals_p7 else 100.0))
    axes[0].tick_params(axis="x", rotation=30)
    axes[0].grid(axis="y", alpha=0.3)

    # Plot 8: 3D-mask APCER vs Print & Replay APCER (+ pooled APCER reference)
    comp_items = [
        ("Print\n(2D)", pc["print"]["apcer"], "#4daf4a"),
        ("Replay\n(2D)", pc["replay"]["apcer"], "#377eb8"),
        ("3D Masks\n(combined)", test_metrics.get("apcer_3d"), "#e41a1c"),
        ("Pooled\nAttacks", test_metrics.get("apcer"), "#737373"),
    ]
    comp_labels = [lbl for lbl, v, _ in comp_items if v is not None]
    comp_vals = [float(v) * 100.0 for _, v, _ in comp_items if v is not None]
    comp_colors = [col for _, v, col in comp_items if v is not None]
    bars2 = axes[1].bar(comp_labels, comp_vals, color=comp_colors, edgecolor="black", linewidth=0.6)
    for b, v in zip(bars2, comp_vals):
        axes[1].text(b.get_x() + b.get_width() / 2, v + 1.2, f"{v:.1f}%", ha="center", va="bottom", fontsize=9.5, fontweight="bold")
    axes[1].set_title("3D-Mask APCER vs Print & Replay APCER")
    axes[1].set_ylabel("APCER (%) — Lower is Better")
    axes[1].set_ylim(0, max(105.0, (max(comp_vals) + 15.0) if comp_vals else 100.0))
    axes[1].grid(axis="y", alpha=0.3)

    plt.tight_layout()
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=180, bbox_inches="tight")
    return fig


# ---------------------------------------------------------------------------
# Error analysis (RQ3): 4 rejected bona fide + 4 accepted 3D masks
# ---------------------------------------------------------------------------

def collect_and_save_error_examples(
    test_out: Dict[str, object],
    frozen_tau: float,
    mask_3d_categories: Sequence[str],
    out_dir: str | Path,
    num_examples: int = 4,
    cropper: Optional[FaceCropper] = None,
    image_size: int = 112,
) -> Tuple[Dict[str, object], plt.Figure]:
    """Extract, save, and plot actual model errors on the test split (RQ3).

    If fewer than `num_examples` actual errors exist for a group, shows all
    available errors and explicitly fills remaining context with nearest
    borderline examples labeled as CORRECT (nearest to threshold).
    """
    save_dir = Path(out_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    mask_set = {c.lower() for c in mask_3d_categories}

    df = pd.DataFrame(
        {
            "path": test_out["paths"],
            "frame_idx": test_out["frame_idxs"],
            "bbox": test_out.get("bboxes", [[-1, -1, -1, -1]] * len(test_out["paths"])),
            "video_id": test_out["video_ids"],
            "subject_id": test_out["subject_ids"],
            "category": test_out["categories"],
            "label": test_out["labels"],
            "score": test_out["scores"],
        }
    )
    df["pred"] = (df["score"] >= frozen_tau).astype(int)
    df["is_3d_mask"] = df["category"].str.lower().isin(mask_set)

    # 1. Bona fide rejected as attack (label=1, pred=0), worst errors first (lowest score)
    bf_errors = df[(df["label"] == 1) & (df["pred"] == 0)].sort_values("score", ascending=True)
    bf_nearest = df[(df["label"] == 1) & (df["pred"] == 1)].sort_values("score", ascending=True)

    # 2. 3D masks accepted as live (is_3d_mask, pred=1), worst errors first (highest score)
    m3d_errors = df[df["is_3d_mask"] & (df["pred"] == 1)].sort_values("score", ascending=False)
    m3d_nearest = df[df["is_3d_mask"] & (df["pred"] == 0)].sort_values("score", ascending=False)

    def _select_rows(err_df: pd.DataFrame, near_df: pd.DataFrame) -> Tuple[List[Dict[str, object]], int]:
        chosen: List[Dict[str, object]] = []
        n_actual = len(err_df)
        for _, r in err_df.head(num_examples).iterrows():
            chosen.append({**r.to_dict(), "is_error": True})
        if len(chosen) < num_examples and len(near_df) > 0:
            need = num_examples - len(chosen)
            for _, r in near_df.head(need).iterrows():
                chosen.append({**r.to_dict(), "is_error": False})
        return chosen, n_actual

    bf_chosen, n_bf_err = _select_rows(bf_errors, bf_nearest)
    m3d_chosen, n_m3d_err = _select_rows(m3d_errors, m3d_nearest)

    crop = cropper or FaceCropper(assume_precropped=True)
    fig, axes = plt.subplots(2, num_examples, figsize=(num_examples * 3.4, 7.6))

    summary_records: Dict[str, List[Dict[str, object]]] = {
        "bona_fide_rejected": [],
        "mask_3d_accepted": [],
    }

    groups = [
        (0, bf_chosen, "bona_fide_rejected", f"Bona fide REJECTED (found {n_bf_err} actual errors)"),
        (1, m3d_chosen, "mask_3d_accepted", f"3D-mask ACCEPTED (found {n_m3d_err} actual errors)"),
    ]

    for row_idx, chosen, key_name, row_title in groups:
        for col_idx in range(num_examples):
            ax = axes[row_idx, col_idx]
            if col_idx < len(chosen):
                item = chosen[col_idx]
                img = load_rgb_frame(item["path"], int(item["frame_idx"]))
                raw_bbox = item.get("bbox", [-1, -1, -1, -1])
                bbox = None
                if len(raw_bbox) == 4 and int(raw_bbox[2]) > int(raw_bbox[0]) and int(raw_bbox[3]) > int(raw_bbox[1]):
                    bbox = (int(raw_bbox[0]), int(raw_bbox[1]), int(raw_bbox[2]), int(raw_bbox[3]))
                face = Image.fromarray(crop.crop(img, bbox=bbox)).resize((image_size, image_size))
                ax.imshow(face)

                status_tag = "ERROR" if item["is_error"] else "NEAREST CORRECT"
                pred_str = "Accept (Live)" if int(item["pred"]) == 1 else "Reject (Attack)"
                title_color = "crimson" if item["is_error"] else "#555555"
                ax.set_title(
                    f"[{status_tag}]\n"
                    f"True: {item['category']} (y={item['label']})\n"
                    f"Score={item['score']:.3f} | τ={frozen_tau:.3f}\n"
                    f"Pred: {pred_str}",
                    fontsize=8.5,
                    color=title_color,
                    fontweight="bold" if item["is_error"] else "normal",
                )

                # Save individual PNG copy
                fname = f"{key_name}_{col_idx + 1}_{'err' if item['is_error'] else 'nearest'}.png"
                face.save(save_dir / fname)
                summary_records[key_name].append(
                    {
                        "saved_image": str(save_dir / fname),
                        "is_actual_error": bool(item["is_error"]),
                        "true_label": int(item["label"]),
                        "category": str(item["category"]),
                        "subject_id": str(item["subject_id"]),
                        "video_id": str(item["video_id"]),
                        "frame_idx": int(item["frame_idx"]),
                        "predicted_score": float(item["score"]),
                        "frozen_threshold": float(frozen_tau),
                        "prediction": pred_str,
                    }
                )
            else:
                ax.text(0.5, 0.5, "No sample\navailable", ha="center", va="center", fontsize=9)
                ax.set_facecolor("#f0f0f0")
            ax.set_xticks([])
            ax.set_yticks([])
            if col_idx == 0:
                ax.set_ylabel(row_title, fontsize=9.5, fontweight="bold")

    fig.suptitle(
        f"Error Analysis on Held-Out Test Set (Frozen Threshold τ = {frozen_tau:.3f})",
        fontsize=13,
        y=1.01,
    )
    plt.tight_layout()
    grid_path = save_dir / "error_analysis_grid.png"
    fig.savefig(grid_path, dpi=180, bbox_inches="tight")

    report = {
        "frozen_threshold": float(frozen_tau),
        "total_bona_fide_rejected_errors": n_bf_err,
        "total_3d_mask_accepted_errors": n_m3d_err,
        "grid_image": str(grid_path),
        "examples": summary_records,
    }
    with (save_dir / "error_analysis_summary.json").open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    return report, fig


# ---------------------------------------------------------------------------
# Full frozen test evaluation (Algorithm 3)
# ---------------------------------------------------------------------------

def evaluate_frozen_test(
    cfg: ProjectConfig,
    test_loader: DataLoader,
    val_sweep: Optional[Dict[str, np.ndarray]] = None,
    device: Optional[torch.device] = None,
    allow_rescore: bool = False,
) -> Dict[str, object]:
    """Run Algorithm 3 once on the test split using the frozen checkpoint & threshold."""
    dev = device or get_device(prefer_cuda=True)
    ckpt_path = cfg.checkpoint_path()
    model, frozen_tau, ckpt = load_frozen_checkpoint(ckpt_path, device=dev)

    if ckpt.get("test_already_scored", False) and not allow_rescore:
        raise RuntimeError(
            "TEST-ONCE GUARD TRIGGERED: This frozen checkpoint was already scored on the "
            "test split. Use `python -m src.evaluate --print-table` to view saved results "
            "from results/metrics.json without re-scoring, or pass allow_rescore=True ONLY "
            "for documented diagnostic reproduction (not primary reporting)."
        )

    print(f"Loaded frozen model from: {ckpt_path}")
    print(f"Best validation epoch   : {ckpt.get('best_epoch')}")
    print(f"FROZEN threshold τ      : {frozen_tau:.4f}")

    # Score test set at frozen checkpoint
    test_out = predict_loader(model, test_loader, dev, criterion=None)

    # Frame-level metrics (primary, matching Algorithm 1–3)
    frame_metrics = compute_all_pad_metrics(
        labels=test_out["labels"],
        scores=test_out["scores"],
        categories=test_out["categories"],
        threshold=frozen_tau,
        mask_3d_categories=cfg.mask_3d_categories,
    )

    # Complementary video-level mean-score aggregation
    _, vid_labels, vid_scores, vid_cats = aggregate_scores_by_video(
        video_ids=test_out["video_ids"],
        labels=test_out["labels"],
        scores=test_out["scores"],
        categories=test_out["categories"],
        reducer="mean",
    )
    video_metrics = compute_all_pad_metrics(
        labels=vid_labels,
        scores=vid_scores,
        categories=vid_cats,
        threshold=frozen_tau,
        mask_3d_categories=cfg.mask_3d_categories,
    )

    primary_metrics = video_metrics if cfg.eval_aggregation == "video" else frame_metrics

    # Descriptive test threshold sweep ONLY for plotting (NEVER changes frozen_tau!)
    sweep_labels = vid_labels if cfg.eval_aggregation == "video" else test_out["labels"]
    sweep_scores = vid_scores if cfg.eval_aggregation == "video" else test_out["scores"]
    test_sweep = sweep_thresholds(
        sweep_labels,
        sweep_scores,
        num_points=cfg.threshold_grid_points,
        t_min=cfg.threshold_min,
        t_max=cfg.threshold_max,
    )

    results_dir = Path(cfg.project_dir) / cfg.results_dir
    results_dir.mkdir(parents=True, exist_ok=True)

    # Generate required evaluation plots
    if val_sweep is not None:
        plot_val_threshold_curve(
            val_sweep, frozen_tau, save_path=results_dir / "val_threshold_curve.png"
        )
        plt.close()

    plot_test_bpcer_vs_apcer(
        test_sweep,
        frozen_tau=frozen_tau,
        frozen_bpcer=float(primary_metrics["bpcer"]),
        frozen_apcer=float(primary_metrics["apcer"]),
        save_path=results_dir / "threshold_curve.png",
    )
    plt.close()

    plot_confusion_matrix(
        primary_metrics, save_path=results_dir / "confusion_matrix.png"
    )
    plt.close()

    plot_attack_comparisons(
        primary_metrics, save_path=results_dir / "attack_comparison.png"
    )
    plt.close()

    # Error analysis (RQ3)
    error_report, _ = collect_and_save_error_examples(
        test_out=test_out,
        frozen_tau=frozen_tau,
        mask_3d_categories=cfg.mask_3d_categories,
        out_dir=Path(cfg.project_dir) / cfg.error_examples_dir,
        num_examples=cfg.num_error_examples,
        cropper=FaceCropper(assume_precropped=cfg.assume_precropped, bbox_margin=cfg.bbox_margin),
        image_size=cfg.image_size,
    )
    plt.close()

    # Persist results/metrics.json
    payload = {
        "project": "Face Liveness Detection with 3D-Mask Rejection",
        "dataset": cfg.dataset_name,
        "protocol": cfg.protocol,
        "protocol_info": ckpt.get("protocol_info", {}),
        "seed": ckpt.get("seed", cfg.seed),
        "model_spec": ckpt.get("model_spec", {}),
        "best_epoch": ckpt.get("best_epoch"),
        "frozen_threshold": frozen_tau,
        "threshold_selection_split": "validation_only",
        "threshold_selection_rule": "minimize validation ACER",
        "eval_aggregation": cfg.eval_aggregation,
        "test_scored_once": not ckpt.get("test_already_scored", False),
        "validation_metrics_at_frozen_tau": ckpt.get("best_val_metrics", {}),
        "test_metrics": primary_metrics,
        "test_metrics_frame_level": frame_metrics,
        "test_metrics_video_level_mean": video_metrics,
        "error_analysis_summary": {
            "total_bona_fide_rejected_errors": error_report["total_bona_fide_rejected_errors"],
            "total_3d_mask_accepted_errors": error_report["total_3d_mask_accepted_errors"],
            "grid_image": error_report["grid_image"],
        },
        "evaluated_at_utc": datetime.now(timezone.utc).isoformat(),
    }

    metrics_path = cfg.metrics_path()
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    with metrics_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    # Mark checkpoint as scored so test set is protected against accidental re-tuning
    ckpt["test_already_scored"] = True
    torch.save(ckpt, ckpt_path)

    print_metrics_table(metrics_path)
    return {
        "payload": payload,
        "test_out": test_out,
        "test_sweep": test_sweep,
        "error_report": error_report,
    }


def _main() -> None:
    parser = argparse.ArgumentParser(
        description="WMCA Face Liveness Detection Evaluation & Table Reprinter"
    )
    parser.add_argument(
        "--metrics-file",
        default="results/metrics.json",
        help="Path to results/metrics.json",
    )
    parser.add_argument(
        "--print-table",
        action="store_true",
        help="Reprint the exact frozen test results table from results/metrics.json.",
    )
    args = parser.parse_args()
    if args.print_table:
        print_metrics_table(args.metrics_file)
    else:
        parser.print_help()


if __name__ == "__main__":
    _main()
