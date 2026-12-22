"""Feature tracks between consecutive frames, their conversion to horizontal displacement, and a learned reliability score."""

import cv2, numpy as np, torch, torch.nn as nn
from descent import *

Q = 17  # patch size


def tracks(a, b, n=220):
    """KLT tracks with a forward-backward check."""
    p = cv2.goodFeaturesToTrack(a, n, 0.008, 8, blockSize=7)
    if p is None:
        return np.zeros((0, 2), np.float32), np.zeros((0, 2), np.float32), np.zeros(0)
    kw = dict(winSize=(21, 21), maxLevel=3, criteria=(3, 30, 0.01), minEigThreshold=1e-5)
    q, s, e = cv2.calcOpticalFlowPyrLK(a, b, p, None, **kw)
    w, s2, _ = cv2.calcOpticalFlowPyrLK(b, a, q, None, **kw)
    p, q, w = p[:, 0], q[:, 0], w[:, 0]
    fb = np.linalg.norm(p - w, axis=1)
    ok = (
        (s[:, 0] > 0)
        & (s2[:, 0] > 0)
        & (fb < 1.0)
        & (q > 9).all(1)
        & (q < PX - 10).all(1)
        & (p > 9).all(1)
        & (p < PX - 10).all(1)
    )
    return p[ok], q[ok], fb[ok]


def rays(p, R):
    d = np.c_[(p - (PX - 1) / 2) / FOC, np.ones(len(p))] @ R.T
    return d[:, :2] / -d[:, 2:]  # horizontal offset per metre of height


def displacement(p, q, Ra, Rb, ha, hb):
    """Horizontal camera displacement implied by each track for flat ground at heights ha, hb below the camera."""
    return rays(p, Ra) * ha - rays(q, Rb) * hb


def label(F, i, p, q):
    """True image position in frame i+1 of the ground point seen at p in frame i; error of the track in pixels."""
    X = F["X"][i][p[:, 1].round().astype(int), p[:, 0].round().astype(int)]
    d = (X - F["cam"][i + 1]) @ F["R"][F["k"][i + 1]]
    u = FOC * d[:, :2] / d[:, 2:] + (PX - 1) / 2
    return np.linalg.norm(u - q - (p.round() - p), axis=1)


def patches(a, b, p, q):
    f = lambda I, c: (
        np.stack([cv2.getRectSubPix(I, (Q, Q), (float(x), float(y))) for x, y in c])
        if len(c)
        else np.zeros((0, Q, Q))
    )
    A = np.stack([f(a.astype(np.float32), p), f(b.astype(np.float32), q)], 1) / 255.0
    m = A.mean((2, 3), keepdims=True)
    s = A.std((2, 3), keepdims=True)
    return ((A - m) / (s + 0.01)).astype(np.float32), np.c_[
        m[:, :, 0, 0], np.log(s[:, :, 0, 0] + 1e-3) / 3
    ]


class Reliability(nn.Module):
    """Probability that a track follows the ground: two image patches plus position, flow, contrast and altitude."""

    def __init__(self):
        super().__init__()
        self.c = nn.Sequential(
            nn.Conv2d(2, 16, 3),
            nn.ReLU(),
            nn.Conv2d(16, 24, 3, stride=2),
            nn.ReLU(),
            nn.Conv2d(24, 24, 3),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d(2),
            nn.Flatten(),
        )
        self.f = nn.Sequential(nn.Linear(96 + 10, 48), nn.ReLU(), nn.Linear(48, 1))

    def forward(self, x, s):
        return self.f(torch.cat([self.c(x), s], 1))[:, 0]


def side(p, q, st, h, fb):
    c = (PX - 1) / 2
    return np.c_[(p - c) / c, (q - p) / 20, st, np.full(len(p), h / 30), fb].astype(np.float32)
