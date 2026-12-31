"""Central configuration, seeds, and WMCA category definitions.

All experimental choices are stored here for full reproducibility and
serialized alongside checkpoints and evaluation outputs.
"""

from __future__ import annotations

import os
import random
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch

from src.metrics import MASK_TYPES


# Canonical presentation categories in the WMCA database
# Reference: George et al., "Biometric Face Presentation Attack Detection
# with Multi-Channel Convolutional Neural Network", IEEE TIFS 15:42-55, 2019.
CANONICAL_CATEGORIES: Tuple[str, ...] = (
    "bona_fide",
    "print",
    "replay",
    "rigidmask",
    "flexiblemask",
    "papermask",
    "fakehead",
    "glasses",
    "other_attack",
)

# Common spelling/alias normalization for parsing protocol/folder labels
CATEGORY_ALIASES: Dict[str, str] = {
    "bona_fide": "bona_fide",
    "bonafide": "bona_fide",
    "bona-fide": "bona_fide",
    "real": "bona_fide",
    "live": "bona_fide",
    "genuine": "bona_fide",
    "normal": "bona_fide",
    "print": "print",
    "photo": "print",
    "paper_print": "print",
    "printed": "print",
    "replay": "replay",
    "video": "replay",
    "screen": "replay",
    "tablet": "replay",
    "phone": "replay",
    "rigidmask": "rigidmask",
    "rigid_mask": "rigidmask",
    "rigid-mask": "rigidmask",
    "rigid": "rigidmask",
    "plastic_mask": "rigidmask",
    "flexiblemask": "flexiblemask",
    "flexible_mask": "flexiblemask",
    "flexible-mask": "flexiblemask",
    "flexible": "flexiblemask",
    "silicone": "flexiblemask",
    "silicone_mask": "flexiblemask",
    "siliconemask": "flexiblemask",
    "papermask": "papermask",
    "paper_mask": "papermask",
    "paper-mask": "papermask",
    "paper": "papermask",
    "fakehead": "fakehead",
    "fake_head": "fakehead",
    "fake-head": "fakehead",
    "mannequin": "fakehead",
    "dummy": "fakehead",
    "glasses": "glasses",
    "glass": "glasses",
    "funny_eyes": "glasses",
    "paper_glasses": "glasses",
    "disguise": "glasses",
    "partial": "glasses",
}

# Canonical split alias normalization
SPLIT_ALIASES: Dict[str, str] = {
    "train": "train",
    "training": "train",
    "tr": "train",
    "dev": "val",
    "devel": "val",
    "development": "val",
    "val": "val",
    "valid": "val",
    "validation": "val",
    "eval": "test",
    "evaluation": "test",
    "test": "test",
    "testing": "test",
}


def normalize_category(raw: str) -> str:
    """Normalize a raw WMCA category label to a canonical string.

    Raises ValueError if the label cannot be recognized, preventing silent
    misclassification of unknown attack types.
    """
    key = str(raw).strip().lower().replace(" ", "_")
    if key in CATEGORY_ALIASES:
        return CATEGORY_ALIASES[key]
    raise ValueError(
        f"Unrecognized WMCA presentation category: {raw!r}. "
        f"Known aliases: {sorted(CATEGORY_ALIASES.keys())}. "
        "Please provide an explicit category mapping in your pai_map.json "
        "matching the official Idiap WMCA README."
    )


def normalize_split(raw: str) -> str:
    """Normalize a split name ('train', 'dev'/'val', 'eval'/'test')."""
    key = str(raw).strip().lower()
    if key in SPLIT_ALIASES:
        return SPLIT_ALIASES[key]
    raise ValueError(
        f"Unrecognized dataset split name: {raw!r}. "
        f"Expected one of {sorted(SPLIT_ALIASES.keys())}."
    )


def set_global_seed(seed: int = 42, deterministic: bool = True) -> None:
    """Set Python, NumPy, and PyTorch random seeds for reproducibility."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def get_device(prefer_cuda: bool = True) -> torch.device:
    """Return CUDA device when available, otherwise gracefully fall back to CPU."""
    if prefer_cuda and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


@dataclass
class ProjectConfig:
    """Serializable configuration for WMCA training, validation, and testing."""

    # Reproducibility
    seed: int = 42
    deterministic: bool = True

    # Dataset & protocol
    dataset_name: str = "WMCA"
    protocol: str = "grandtest"
    data_root: str = "/content/drive/MyDrive/WMCA_RGB"
    protocol_file: str = ""  # Optional explicit CSV/TXT/JSON protocol file
    pai_map_file: str = ""   # Optional explicit JSON mapping type_id/pai_id -> category
    bbox_file: str = ""      # Optional explicit CSV/JSON bounding box annotations

    # Frame extraction & cropping
    image_size: int = 112
    frames_per_video: int = 5
    frame_sampling: str = "uniform"  # 'uniform' or 'all'
    assume_precropped: bool = True   # True for Idiap preprocessed cropped RGB HDF5
    face_detector: str = "mtcnn"     # 'mtcnn' or 'haar' (used only if no bbox & not precropped)
    bbox_margin: float = 0.10        # Extra context margin around detected/provided boxes

    # Attack category definitions (clearly documented)
    # Primary masks are rigid and flexible. Paper is a separate sensitivity analysis.
    # Note: fakehead (mannequin head) and glasses (partial disguise) are ALWAYS
    # reported in their own rows, never silently merged into 3D masks.
    mask_3d_categories: List[str] = field(
        default_factory=lambda: list(MASK_TYPES)
    )
    print_categories: List[str] = field(default_factory=lambda: ["print"])
    replay_categories: List[str] = field(default_factory=lambda: ["replay"])
    rigid_mask_categories: List[str] = field(default_factory=lambda: ["rigidmask"])
    flexible_mask_categories: List[str] = field(default_factory=lambda: ["flexiblemask"])
    paper_mask_categories: List[str] = field(default_factory=lambda: ["papermask"])
    fakehead_categories: List[str] = field(default_factory=lambda: ["fakehead"])
    glasses_categories: List[str] = field(default_factory=lambda: ["glasses"])

    # Model architecture (reference CNN from assignment)
    conv_channels: List[int] = field(default_factory=lambda: [16, 32, 64])
    kernel_size: int = 3
    conv_padding: int = 1  # Keeps spatial sizes 112->56->28->14 cleanly

    # Training hyperparameters (starting defaults from assignment)
    optimizer: str = "adam"
    learning_rate: float = 1e-3
    weight_decay: float = 0.0
    batch_size: int = 32
    max_epochs: int = 35
    early_stopping_patience: int = 8
    num_workers: int = 2
    use_amp: bool = False  # Mixed precision off by default for exact numerical parity

    # Threshold selection (validation split ONLY)
    threshold_grid_points: int = 1001
    threshold_min: float = 0.0
    threshold_max: float = 1.0

    # Output directories
    project_dir: str = "runs/pilot"
    checkpoints_dir: str = "checkpoints"
    results_dir: str = "results"
    error_examples_dir: str = "results/error_examples"

    # Evaluation reporting
    eval_aggregation: str = "video"
    num_error_examples: int = 4

    def checkpoint_path(self) -> Path:
        return Path(self.project_dir) / self.checkpoints_dir / "best_model.pth"

    def metrics_path(self) -> Path:
        return Path(self.project_dir) / self.results_dir / "metrics.json"

    def history_path(self) -> Path:
        return Path(self.project_dir) / self.results_dir / "training_history.json"

    def to_dict(self) -> Dict:
        return asdict(self)
