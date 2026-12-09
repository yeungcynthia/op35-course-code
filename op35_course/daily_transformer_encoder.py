"""Single-block self-attention encoder for the frozen daily grid."""

import math

import torch
from torch import nn

_DAYS = 60
_PHYSIOLOGY_WIDTH = 261
_PHYSIOLOGY_OUTPUT = 32
_POSITION_WIDTH = 3


class DailyTransformerEncoder(nn.Module):
    """Read all oldest-to-newest bins and return a physiology representation.

    Each day has three fixed position channels appended to its original
    physiology fields. The final token attends to the whole pre-cutoff
    window. Empty known days remain visible through their absence fields.
    The caller owns cutoff-unknown output gating and matched output dropout.
    """

    def __init__(self):
        super().__init__()
        relative_day = torch.linspace(-1.0, 0.0, _DAYS, dtype=torch.float32)
        phase = math.pi * relative_day
        position = torch.stack((relative_day, phase.sin(), phase.cos()), dim=-1)
        self.register_buffer("position", position, persistent=False)

        token_width = _PHYSIOLOGY_WIDTH + _POSITION_WIDTH
        self.encoder = nn.TransformerEncoderLayer(
            d_model=token_width,
            nhead=4,
            dim_feedforward=64,
            dropout=0.0,
            activation="relu",
            batch_first=True,
            norm_first=True,
        )
        self.readout = nn.Linear(token_width, _PHYSIOLOGY_OUTPUT)

    def forward(self, trajectory):
        if trajectory.ndim != 3 or trajectory.shape[1:] != (_DAYS, _PHYSIOLOGY_WIDTH):
            raise ValueError(
                "Daily Transformer requires a batch of 60-by-261 trajectories"
            )
        position = self.position.to(dtype=trajectory.dtype).expand(
            trajectory.shape[0], -1, -1
        )
        tokens = torch.cat((trajectory, position), dim=-1)
        encoded = self.encoder(tokens)
        return self.readout(encoded[:, -1])
