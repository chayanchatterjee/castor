"""Core neural-network architecture for CASTOR."""

from __future__ import annotations

from collections.abc import Sequence

import torch
from torch import nn

CLASS_NAMES = ("signal", "gauss_noise")
CLASS_INDEX = {
    name: index for index, name in enumerate(CLASS_NAMES)
}
NUM_CLASSES = len(CLASS_NAMES)


class AttnPool(nn.Module):
    """Pool a token sequence using one learned attention query."""

    def __init__(self, d_model: int) -> None:
        super().__init__()
        self.query = nn.Parameter(
            torch.randn(d_model) * d_model**-0.5
        )
        self.scale = d_model**-0.5

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        """Return one pooled embedding for each token sequence."""
        scores = (tokens @ self.query) * self.scale
        weights = torch.softmax(scores, dim=-1)

        return (weights.unsqueeze(-1) * tokens).sum(dim=1)


class TDEncoder(nn.Module):
    """Encode one detector's time-domain strain into contextual tokens."""

    def __init__(
        self,
        kernel_size: int = 2048,
        d_model: int = 192,
        n_layers: int = 6,
        n_heads: int = 6,
        mlp_ratio: int = 4,
        dropout: float = 0.1,
        conv_strides: Sequence[int] = (4, 4, 2),
        input_instance_norm: bool = True,
    ) -> None:
        super().__init__()

        self.kernel_size = int(kernel_size)
        strides = tuple(int(stride) for stride in conv_strides)

        if len(strides) != 3:
            raise ValueError("conv_strides must contain exactly three values.")

        total_stride = 1
        for stride in strides:
            total_stride *= stride

        if self.kernel_size % total_stride != 0:
            raise ValueError(
                f"kernel_size {self.kernel_size} is not divisible by "
                f"the convolution stride {total_stride}."
            )

        self.n_tokens = self.kernel_size // total_stride

        self.input_norm = (
            nn.InstanceNorm1d(1, affine=False)
            if input_instance_norm
            else nn.Identity()
        )

        stride_1, stride_2, stride_3 = strides

        self.conv1 = nn.Conv1d(
            1,
            64,
            kernel_size=15,
            stride=stride_1,
            padding=7,
        )
        self.conv2 = nn.Conv1d(
            64,
            128,
            kernel_size=7,
            stride=stride_2,
            padding=3,
        )
        self.conv3 = nn.Conv1d(
            128,
            d_model,
            kernel_size=5,
            stride=stride_3,
            padding=2,
        )

        self.act = nn.GELU()
        self.tok_norm = nn.LayerNorm(d_model)

        self.pos = nn.Parameter(
            torch.zeros(1, self.n_tokens, d_model)
        )
        nn.init.trunc_normal_(self.pos, std=0.02)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=mlp_ratio * d_model,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=n_layers,
        )
        self.norm = nn.LayerNorm(d_model)

    def forward(self, strain: torch.Tensor) -> torch.Tensor:
        """Encode strain with shape ``(batch, samples)``."""
        tokens = strain.unsqueeze(1)
        tokens = self.input_norm(tokens)
        tokens = self.act(self.conv1(tokens))
        tokens = self.act(self.conv2(tokens))
        tokens = self.conv3(tokens)
        tokens = tokens.transpose(1, 2)
        tokens = self.tok_norm(tokens) + self.pos
        tokens = self.encoder(tokens)

        return self.norm(tokens)


class TDSiameseModel(nn.Module):
    """Apply one shared detector encoder to multi-detector strain.

    Inputs have shape ``(batch, detectors, samples)``. The returned
    dictionary contains per-detector classification logits and per-token
    frame-localization logits.
    """

    def __init__(
        self,
        n_detectors: int = 2,
        sample_rate: int = 2048,
        kernel_length: float = 1.0,
        d_model: int = 192,
        n_layers: int = 6,
        n_heads: int = 6,
        num_classes: int = NUM_CLASSES,
        input_instance_norm: bool = True,
    ) -> None:
        super().__init__()

        if num_classes != NUM_CLASSES:
            raise ValueError(
                "Paper-consistent CASTOR models require exactly two classes."
            )

        self.n_detectors = int(n_detectors)
        self.sample_rate = int(sample_rate)
        self.kernel_length = float(kernel_length)
        self.kernel_size = int(self.kernel_length * self.sample_rate)
        self.d_model = int(d_model)
        self.n_layers = int(n_layers)
        self.n_heads = int(n_heads)
        self.num_classes = int(num_classes)
        self.input_instance_norm = bool(input_instance_norm)

        self.encoder = TDEncoder(
            kernel_size=self.kernel_size,
            d_model=self.d_model,
            n_layers=self.n_layers,
            n_heads=self.n_heads,
            input_instance_norm=self.input_instance_norm,
        )
        self.pool = AttnPool(self.d_model)

        self.head = nn.Sequential(
            nn.Linear(self.d_model, 256),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(256, self.num_classes),
        )

        self.frame = nn.Sequential(
            nn.Linear(self.d_model, 128),
            nn.GELU(),
            nn.Linear(128, 1),
        )

        self.n_tokens = self.encoder.n_tokens

    def forward(
        self,
        strain: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """Calculate classification and frame-localization logits."""
        if strain.ndim != 3:
            raise ValueError(
                "Expected strain with shape (batch, detectors, samples)."
            )

        _, detectors, samples = strain.shape

        if (
            detectors != self.n_detectors
            or samples != self.kernel_size
        ):
            raise ValueError(
                "Expected (detectors, samples)="
                f"({self.n_detectors}, {self.kernel_size}), "
                f"received ({detectors}, {samples})."
            )

        class_logits = []
        frame_logits = []

        for detector_index in range(detectors):
            tokens = self.encoder(strain[:, detector_index])
            pooled = self.pool(tokens)

            class_logits.append(self.head(pooled))
            frame_logits.append(
                self.frame(tokens).squeeze(-1)
            )

        return {
            "class_logits": torch.stack(class_logits, dim=1),
            "frame_logits": torch.stack(frame_logits, dim=1),
        }
