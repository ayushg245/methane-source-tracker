"""Small convolutional detector for wind-aligned plume patches (see mst.simplume).

Input: one 64 x 64 channel, the MBSP residual normalised by its robust sigma, rotated so the
wind blows down the patch, with the candidate source at row 16, column 32. Output: a logit for
"a plume starts at the candidate source". The final layers keep spatial layout (no global
pooling), because where the dimming starts matters as much as whether it is there.
"""
from __future__ import annotations

import torch
from torch import nn


def _block(cin, cout, stride):
    return nn.Sequential(nn.Conv2d(cin, cout, 3, stride=stride, padding=1, bias=False),
                         nn.BatchNorm2d(cout), nn.ReLU(inplace=True))


class PlumeNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            _block(1, 16, 1), _block(16, 16, 1),
            _block(16, 32, 2), _block(32, 32, 1),
            _block(32, 64, 2), _block(64, 64, 1),
            _block(64, 64, 2),
        )
        self.head = nn.Sequential(nn.Flatten(), nn.Dropout(0.3), nn.Linear(64 * 8 * 8, 64),
                                  nn.ReLU(inplace=True), nn.Linear(64, 1))

    def forward(self, x):
        return self.head(self.features(x)).squeeze(1)


def load(path: str) -> PlumeNet:
    m = PlumeNet()
    m.load_state_dict(torch.load(path, map_location="cpu"))
    m.eval()
    return m


@torch.no_grad()
def score(model: PlumeNet, patches) -> "np.ndarray":
    import numpy as np
    x = torch.from_numpy(np.clip(np.asarray(patches, dtype=np.float32), -8, 8))[:, None]
    return torch.sigmoid(model(x)).numpy()
