"""ISO/IEC 30107-3 PAD evaluation metrics and validation threshold selection.

Definitions (matching Section 4.2 & Algorithm 3 of the project specification):
    Decision rule at threshold tau:
        accept as live if score s >= tau
        reject as attack if score s < tau

    Labels:
        bona fide (live) = 1
        attack (spoof)   = 0

    BPCER = FR / N_live
        where FR = number of bona fide presentations rejected (s < tau)

    APCER = FA / N_attack
        where FA = number of attack presentations accepted (s >= tau)

    ACER  = (APCER + BPCER) / 2

    APCER_cat = FA_cat / N_cat
        computed separately for print, replay, rigidmask, flexiblemask,
        papermask, fakehead, glasses, and combined 3D-mask set.

    3D-mask rejection rate = 1 - APCER_3D
"""

from __future__ import annotations

from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

MASK_TYPES = ("rigidmask", "flexiblemask")
CELEBA_MASKS = ("mask3d",)


def _to_1d_arrays(
    labels: Sequence[int],
    scores: Sequence[float],
    categories: Optional[Sequence[str]] = None,
) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray]]:
    y = np.asarray(labels, dtype=np.int64).reshape(-1)
    s = np.asarray(scores, dtype=np.float64).reshape(-1)
    if y.shape[0] != s.shape[0]:
        raise ValueError(
            f"Length mismatch: labels has {y.shape[0]} items, scores has {s.shape[0]}."
        )
    if y.shape[0] == 0:
        raise ValueError("Cannot compute metrics on an empty array.")
    if not np.isin(y, [0, 1]).all() or not np.isfinite(s).all() or np.any((s < 0) | (s > 1)):
        raise ValueError("Expected binary labels and finite probabilities in [0, 1].")
    cats = None
    if categories is not None:
        cats = np.asarray(list(categories), dtype=object).reshape(-1)
        if cats.shape[0] != y.shape[0]:
            raise ValueError(
                f"Length mismatch: categories has {cats.shape[0]} items, labels has {y.shape[0]}."
            )
    return y, s, cats


def compute_binary_pad_metrics(
    labels: Sequence[int],
    scores: Sequence[float],
    threshold: float,
) -> Dict[str, Optional[float]]:
    """Compute BPCER, APCER, ACER, and confusion counts at a single threshold."""
    y, s, _ = _to_1d_arrays(labels, scores)
    preds = (s >= float(threshold)).astype(np.int64)

    live_mask = y == 1
    attack_mask = y == 0

    n_live = int(live_mask.sum())
    n_attack = int(attack_mask.sum())

    # FR = live rejected (true=1, pred=0); TA = live accepted (true=1, pred=1)
    fr = int((live_mask & (preds == 0)).sum())
    ta = int((live_mask & (preds == 1)).sum())
    # FA = attack accepted (true=0, pred=1); TR = attack rejected (true=0, pred=0)
    fa = int((attack_mask & (preds == 1)).sum())
    tr = int((attack_mask & (preds == 0)).sum())

    bpcer = float(fr / n_live) if n_live > 0 else None
    apcer = float(fa / n_attack) if n_attack > 0 else None
    acer = (
        float(0.5 * (bpcer + apcer))
        if (bpcer is not None and apcer is not None)
        else None
    )

    return {
        "threshold": float(threshold),
        "n_total": int(y.shape[0]),
        "n_live": n_live,
        "n_attack": n_attack,
        "tp_live_accepted": ta,
        "fn_live_rejected": fr,
        "fp_attack_accepted": fa,
        "tn_attack_rejected": tr,
        "bpcer": bpcer,
        "apcer": apcer,
        "acer": acer,
    }


def compute_subset_apcer(
    categories: Sequence[str],
    scores: Sequence[float],
    threshold: float,
    target_categories: Iterable[str],
) -> Dict[str, Optional[float]]:
    """Compute APCER and rejection rate for a specific subset of attack categories."""
    target_set = {str(c).strip().lower() for c in target_categories}
    cats = np.asarray([str(c).strip().lower() for c in categories], dtype=object)
    s = np.asarray(scores, dtype=np.float64).reshape(-1)
    if cats.shape[0] != s.shape[0]:
        raise ValueError("categories and scores must have the same length.")

    mask = np.isin(cats, list(target_set))
    n = int(mask.sum())
    if n == 0:
        return {
            "n_samples": 0,
            "n_accepted": 0,
            "n_rejected": 0,
            "apcer": None,
            "rejection_rate": None,
            "included_categories": sorted(target_set),
        }

    accepted = int((s[mask] >= float(threshold)).sum())
    rejected = n - accepted
    apcer = float(accepted / n)
    return {
        "n_samples": n,
        "n_accepted": accepted,
        "n_rejected": rejected,
        "apcer": apcer,
        "rejection_rate": float(1.0 - apcer),
        "included_categories": sorted(target_set),
    }


def compute_all_pad_metrics(
    labels: Sequence[int],
    scores: Sequence[float],
    categories: Sequence[str],
    threshold: float,
    mask_3d_categories: Iterable[str] = MASK_TYPES,
) -> Dict[str, object]:
    """Compute pooled and attack-specific PAD metrics at a single threshold."""
    y, s, cats = _to_1d_arrays(labels, scores, categories)
    assert cats is not None

    pooled = compute_binary_pad_metrics(y, s, threshold)

    masks = tuple(mask_3d_categories)
    if set(masks) not in (set(MASK_TYPES), set(CELEBA_MASKS)):
        raise ValueError("Unrecognized dataset-specific 3D-mask definition")
    if (set(cats) & set(MASK_TYPES + CELEBA_MASKS)) - set(masks):
        raise ValueError("Mask annotations do not match the selected dataset")
    mask_3d = compute_subset_apcer(cats, s, threshold, masks)
    including_paper = (compute_subset_apcer(cats, s, threshold, (*MASK_TYPES, "papermask"))
                       if set(masks) == set(MASK_TYPES) else None)

    # Per-category APCER breakdown
    per_category: Dict[str, Dict[str, Optional[float]]] = {}
    unique_attack_cats = sorted({str(c).lower() for c in cats if str(c).lower() != "bona_fide"})
    for cat in unique_attack_cats:
        per_category[cat] = compute_subset_apcer(cats, s, threshold, (cat,))

    # Ensure key requested rows are always present (None if absent in split)
    required = (("print", "replay", "paper_cut", "mask3d") if masks == CELEBA_MASKS else
                ("print", "replay", "rigidmask", "flexiblemask", "papermask", "fakehead", "glasses"))
    for req_cat in required:
        if req_cat not in per_category:
            per_category[req_cat] = {
                "n_samples": 0,
                "n_accepted": 0,
                "n_rejected": 0,
                "apcer": None,
                "rejection_rate": None,
                "included_categories": [req_cat],
            }

    return {
        **pooled,
        "mask_3d_definition": sorted(masks),
        "apcer_3d": mask_3d["apcer"],
        "mask_3d_rejection_rate": mask_3d["rejection_rate"],
        "n_3d_mask": mask_3d["n_samples"],
        "fa_3d_mask": mask_3d["n_accepted"],
        "masks_including_paper": including_paper,
        "per_category": per_category,
    }


def sweep_thresholds(
    labels: Sequence[int],
    scores: Sequence[float],
    thresholds: Optional[Sequence[float]] = None,
    num_points: int = 1001,
    t_min: float = 0.0,
    t_max: float = 1.0,
) -> Dict[str, np.ndarray]:
    """Vectorized sweep of BPCER, APCER, and ACER across candidate thresholds."""
    y, s, _ = _to_1d_arrays(labels, scores)
    if thresholds is None:
        grid = np.linspace(float(t_min), float(t_max), int(num_points), dtype=np.float64)
    else:
        grid = np.asarray(thresholds, dtype=np.float64).reshape(-1)

    live_scores = np.sort(s[y == 1])
    attack_scores = np.sort(s[y == 0])
    n_live = live_scores.size
    n_attack = attack_scores.size
    if n_live == 0 or n_attack == 0:
        raise ValueError(
            f"Threshold sweep requires both classes present (n_live={n_live}, n_attack={n_attack})."
        )

    # FR: count of live scores strictly less than tau
    fr = np.searchsorted(live_scores, grid, side="left")
    # FA: count of attack scores greater than or equal to tau
    fa = n_attack - np.searchsorted(attack_scores, grid, side="left")

    bpcer = fr.astype(np.float64) / n_live
    apcer = fa.astype(np.float64) / n_attack
    acer = 0.5 * (bpcer + apcer)

    return {
        "thresholds": grid,
        "bpcer": bpcer,
        "apcer": apcer,
        "acer": acer,
    }


def select_best_threshold(
    val_labels: Sequence[int],
    val_scores: Sequence[float],
    num_points: int = 1001,
    t_min: float = 0.0,
    t_max: float = 1.0,
) -> Tuple[float, Dict[str, float], Dict[str, np.ndarray]]:
    """Select the threshold that minimizes ACER on the VALIDATION split only.

    Tie-breaking rule: among thresholds achieving minimum ACER (within 1e-12),
    prefer the one with smallest |BPCER - APCER| (balanced operating point), and
    if still tied, the threshold closest to the median tied value.
    """
    sweep = sweep_thresholds(
        val_labels, val_scores, num_points=num_points, t_min=t_min, t_max=t_max
    )
    acers = sweep["acer"]
    min_acer = float(np.min(acers))
    tied_idx = np.where(np.abs(acers - min_acer) <= 1e-12)[0]

    if tied_idx.size == 1:
        best_idx = int(tied_idx[0])
    else:
        diffs = np.abs(sweep["bpcer"][tied_idx] - sweep["apcer"][tied_idx])
        min_diff = float(np.min(diffs))
        best_tied = tied_idx[np.abs(diffs - min_diff) <= 1e-12]
        best_idx = int(best_tied[len(best_tied) // 2])

    best_tau = float(sweep["thresholds"][best_idx])
    summary = {
        "threshold": best_tau,
        "bpcer": float(sweep["bpcer"][best_idx]),
        "apcer": float(sweep["apcer"][best_idx]),
        "acer": float(sweep["acer"][best_idx]),
    }
    return best_tau, summary, sweep


def aggregate_scores_by_video(
    video_ids: Sequence[str],
    labels: Sequence[int],
    scores: Sequence[float],
    categories: Sequence[str],
    reducer: str = "mean",
) -> Tuple[List[str], np.ndarray, np.ndarray, List[str]]:
    """Aggregate frame-level live scores to presentation (video) level."""
    if reducer not in ("mean", "median"):
        raise ValueError("reducer must be 'mean' or 'median'.")

    _to_1d_arrays(labels, scores, categories)
    if len(video_ids) != len(labels):
        raise ValueError("Every frame requires a video ID.")
    grouped: Dict[str, Dict[str, object]] = {}
    for vid, y, s, cat in zip(video_ids, labels, scores, categories):
        vid_key = str(vid)
        if not vid_key.strip():
            raise ValueError("Empty video ID")
        if vid_key not in grouped:
            grouped[vid_key] = {"label": int(y), "category": str(cat), "scores": []}
        else:
            if grouped[vid_key]["category"] != str(cat):
                raise ValueError(f"Conflicting categories within video {vid_key!r}")
            if grouped[vid_key]["label"] != int(y):
                raise ValueError(
                    f"Conflicting labels within video_id={vid_key!r}: "
                    f"{grouped[vid_key]['label']} vs {int(y)}."
                )
        grouped[vid_key]["scores"].append(float(s))  # type: ignore[union-attr]

    out_ids: List[str] = []
    out_labels: List[int] = []
    out_scores: List[float] = []
    out_cats: List[str] = []

    fn = np.mean if reducer == "mean" else np.median
    for vid_key in sorted(grouped.keys()):
        entry = grouped[vid_key]
        out_ids.append(vid_key)
        out_labels.append(int(entry["label"]))  # type: ignore[arg-type]
        out_scores.append(float(fn(entry["scores"])))  # type: ignore[arg-type]
        out_cats.append(str(entry["category"]))

    return (
        out_ids,
        np.asarray(out_labels, dtype=np.int64),
        np.asarray(out_scores, dtype=np.float64),
        out_cats,
    )


def presentation_scores(predictions):
    """Average sigmoid probabilities, giving each presentation one decision."""
    if "mask3d" in predictions["categories"] or "paper_cut" in predictions["categories"]:
        ids = predictions["video_ids"]
        labels, scores, cats = _to_1d_arrays(predictions["labels"], predictions["scores"],
                                             predictions["categories"])
        if len(ids) != len(labels) or len(set(ids)) != len(ids):
            raise ValueError("Expected one prediction per CelebA-Spoof image")
        return list(ids), labels, scores, list(cats)
    return aggregate_scores_by_video(
        predictions["video_ids"], predictions["labels"],
        predictions["scores"], predictions["categories"],
    )


def validation_operating_point(predictions, cfg):
    """Use the same clip scores for model selection, the curve and validation metrics."""
    _, labels, scores, categories = presentation_scores(predictions)
    tau, summary, sweep = select_best_threshold(
        labels, scores, num_points=cfg.threshold_grid_points,
        t_min=cfg.threshold_min, t_max=cfg.threshold_max,
    )
    detailed = compute_all_pad_metrics(labels, scores, categories, tau, cfg.mask_3d_categories)
    return tau, summary, sweep, detailed


def error_examples(predictions, threshold, limit=4):
    """One preview frame per video. Rank errors first, then nearest correct clips."""
    ids, labels, means, categories = presentation_scores(predictions)
    groups = {"bona_fide_rejected": [], "mask_3d_accepted": []}
    positions = {}
    for i, clip in enumerate(predictions["video_ids"]):
        positions.setdefault(str(clip), []).append(i)

    for clip, label, score, category in zip(ids, labels, means, categories):
        if label == 1:
            group = "bona_fide_rejected"
        elif category in MASK_TYPES + CELEBA_MASKS:
            group = "mask_3d_accepted"
        else:
            continue
        indices = positions[clip]
        idx = min(indices, key=lambda i: abs(predictions["scores"][i] - score))
        groups[group].append({
            "video_id": clip, "index": idx, "n_frames": len(indices),
            "label": int(label), "score": float(score), "category": category,
            "pred": int(score >= threshold), "is_error": bool((score >= threshold) != label),
        })

    chosen, totals = {}, {}
    for group, clips in groups.items():
        errors = [c for c in clips if c["is_error"]]
        correct = [c for c in clips if not c["is_error"]]
        errors.sort(key=lambda c: abs(c["score"] - threshold), reverse=True)
        correct.sort(key=lambda c: abs(c["score"] - threshold))
        chosen[group] = (errors + correct)[:limit]
        totals[group] = len(errors)
    return chosen, totals
