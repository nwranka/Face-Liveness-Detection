"""Reference CNN architecture for face liveness detection (Algorithm 1).

Implements the exact convolutional architecture specified in the assignment:
    Input: (B, 3, 112, 112) scaled to [0, 1]
    1. Conv2d(3 -> 16, 3x3) + ReLU + MaxPool2d(2x2)
    2. Conv2d(16 -> 32, 3x3) + ReLU + MaxPool2d(2x2)
    3. Conv2d(32 -> 64, 3x3) + ReLU + MaxPool2d(2x2)
    4. Flatten
    5. Linear(flat_dim -> 1) with sigmoid activation -> live score s in (0, 1)

This network is trained strictly from scratch on binary liveness labels
(bona fide = 1, attack = 0). No frozen face-recognition embeddings are used.
"""

from __future__ import annotations

from typing import Dict, List, Tuple

import torch
import torch.nn as nn


class LivenessCNN(nn.Module):
    """Exact reference CNN for binary face presentation attack detection."""

    def __init__(
        self,
        in_channels: int = 3,
        image_size: int = 112,
        conv_channels: Tuple[int, int, int] = (16, 32, 64),
        kernel_size: int = 3,
        conv_padding: int = 1,
    ) -> None:
        super().__init__()
        if len(conv_channels) != 3:
            raise ValueError(
                f"Reference LivenessCNN expects 3 conv stages, got {len(conv_channels)}."
            )

        self.in_channels = in_channels
        self.image_size = image_size
        self.conv_channels = tuple(int(c) for c in conv_channels)
        self.kernel_size = int(kernel_size)
        self.conv_padding = int(conv_padding)

        c1, c2, c3 = self.conv_channels

        # Stage 1: low-level texture, edges, moire/print dot patterns
        self.conv1 = nn.Conv2d(
            in_channels, c1, kernel_size=self.kernel_size, padding=self.conv_padding
        )
        self.relu1 = nn.ReLU(inplace=False)
        self.pool1 = nn.MaxPool2d(kernel_size=2, stride=2)

        # Stage 2: mid-level local surface patterns, specular highlights, boundaries
        self.conv2 = nn.Conv2d(
            c1, c2, kernel_size=self.kernel_size, padding=self.conv_padding
        )
        self.relu2 = nn.ReLU(inplace=False)
        self.pool2 = nn.MaxPool2d(kernel_size=2, stride=2)

        # Stage 3: higher-level facial region cues (mask edges, eye openings, shading)
        self.conv3 = nn.Conv2d(
            c2, c3, kernel_size=self.kernel_size, padding=self.conv_padding
        )
        self.relu3 = nn.ReLU(inplace=False)
        self.pool3 = nn.MaxPool2d(kernel_size=2, stride=2)

        # Flatten spatial feature maps into vector z
        self.flatten = nn.Flatten()

        # Infer exact flattened dimensionality dynamically from input size
        with torch.no_grad():
            dummy = torch.zeros(1, in_channels, image_size, image_size)
            flat_dim = int(self.flatten(self._extract_features(dummy)).shape[1])
        self.flat_dim = flat_dim

        # Logistic output layer: logit = w^T z + b, live score s = sigmoid(logit)
        self.fc = nn.Linear(flat_dim, 1)

    def _extract_features(self, x: torch.Tensor) -> torch.Tensor:
        h1 = self.relu1(self.conv1(x))
        p1 = self.pool1(h1)
        h2 = self.relu2(self.conv2(p1))
        p2 = self.pool2(h2)
        h3 = self.relu3(self.conv3(p2))
        p3 = self.pool3(h3)
        return p3

    def forward_logits(self, x: torch.Tensor) -> torch.Tensor:
        """Compute raw logits w^T z + b of shape (B,).

        Used during training with BCEWithLogitsLoss, which is mathematically
        equivalent to binary cross-entropy on sigmoid(logits) but numerically
        stable against log(0) underflow.
        """
        p3 = self._extract_features(x)
        z = self.flatten(p3)
        logits = self.fc(z).squeeze(-1)
        return logits

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Compute live probabilities s = sigmoid(w^T z + b) in (0, 1), shape (B,)."""
        return torch.sigmoid(self.forward_logits(x))

    def parameter_breakdown(self) -> Dict[str, int]:
        """Return trainable parameter counts grouped into convolutions, w, and b.

        Matches Algorithm 1, Step 4 of the project specification.
        """
        conv_params = sum(
            p.numel()
            for layer in (self.conv1, self.conv2, self.conv3)
            for p in layer.parameters()
            if p.requires_grad
        )
        fc_weight_params = self.fc.weight.numel() if self.fc.weight.requires_grad else 0
        fc_bias_params = (
            self.fc.bias.numel()
            if self.fc.bias is not None and self.fc.bias.requires_grad
            else 0
        )
        total_trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return {
            "convolutions": int(conv_params),
            "fc_weight_w": int(fc_weight_params),
            "fc_bias_b": int(fc_bias_params),
            "total_trainable": int(total_trainable),
        }

    def layer_summary(self) -> List[Dict[str, object]]:
        """Return a structured layer-by-layer table with output shapes and params."""
        rows: List[Dict[str, object]] = []
        x = torch.zeros(1, self.in_channels, self.image_size, self.image_size)
        rows.append(
            {
                "layer": "Input",
                "type": "RGB Tensor [0, 1]",
                "output_shape": tuple(x.shape[1:]),
                "trainable_params": 0,
            }
        )
        sequence = [
            ("conv1", self.conv1, "Conv2d(3x3)"),
            ("relu1", self.relu1, "ReLU"),
            ("pool1", self.pool1, "MaxPool2d(2x2)"),
            ("conv2", self.conv2, "Conv2d(3x3)"),
            ("relu2", self.relu2, "ReLU"),
            ("pool2", self.pool2, "MaxPool2d(2x2)"),
            ("conv3", self.conv3, "Conv2d(3x3)"),
            ("relu3", self.relu3, "ReLU"),
            ("pool3", self.pool3, "MaxPool2d(2x2)"),
            ("flatten", self.flatten, "Flatten"),
            ("fc", self.fc, "Linear -> Sigmoid"),
        ]
        with torch.no_grad():
            for name, module, label in sequence:
                x = module(x)
                params = sum(p.numel() for p in module.parameters() if p.requires_grad)
                rows.append(
                    {
                        "layer": name,
                        "type": label,
                        "output_shape": tuple(x.shape[1:]),
                        "trainable_params": int(params),
                    }
                )
        return rows


def format_model_summary(model: LivenessCNN) -> str:
    """Format a readable layer-by-layer table and parameter breakdown."""
    lines = [
        f"{'Layer':<10} {'Type':<20} {'Output Shape':<18} {'Trainable Params':>16}",
        "-" * 68,
    ]
    for row in model.layer_summary():
        lines.append(
            f"{row['layer']:<10} {row['type']:<20} "
            f"{str(row['output_shape']):<18} {row['trainable_params']:>16,}"
        )
    lines.append("-" * 68)
    bd = model.parameter_breakdown()
    lines.append(f"Convolutional layers total : {bd['convolutions']:,}")
    lines.append(f"Classifier weight (w)      : {bd['fc_weight_w']:,}")
    lines.append(f"Classifier bias (b)        : {bd['fc_bias_b']:,}")
    lines.append(f"GRAND TOTAL trainable      : {bd['total_trainable']:,}")
    return "\n".join(lines)
