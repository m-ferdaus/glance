"""A TRAINED frame selector (SeViLA-style: a learned module that scores how useful
each frame is for the question), used as a baseline against the training-free
cosine-relevance policy. A small MLP on top of frozen CLIP features predicts the
VLM's per-frame utility; at test we glance at the top-K frames by predicted score.
Same interface as the training-free policies so it is matched at equal budget.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

from src.policies import _greedy_peaks


def make_features(frame_emb, q_emb):
    """[frame, question, frame*question, cosine] per frame."""
    fe = frame_emb / (np.linalg.norm(frame_emb, axis=1, keepdims=True) + 1e-8)
    qe = q_emb / (np.linalg.norm(q_emb) + 1e-8)
    cos = (fe @ qe)[:, None]
    qrep = np.broadcast_to(qe, fe.shape)
    return np.concatenate([fe, qrep, fe * qe, cos], axis=1).astype(np.float32)


class SelectorMLP(nn.Module):
    def __init__(self, in_dim, hidden=256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, 1))

    def forward(self, x):
        return self.net(x).squeeze(-1)


class TrainedSelector:
    def __init__(self, ckpt, device="cpu"):
        sd = torch.load(ckpt, map_location=device, weights_only=False)
        self.mean = sd["feat_mean"]; self.std = sd["feat_std"]
        self.model = SelectorMLP(self.mean.shape[0])
        self.model.load_state_dict(sd["model"])
        self.model.eval()

    @torch.no_grad()
    def scores(self, ctx):
        feats = make_features(ctx["emb"], ctx["query_emb"])
        x = (feats - self.mean) / (self.std + 1e-6)
        return self.model(torch.tensor(x)).numpy()

    def select(self, ctx, K, min_gap_frac=0.34):
        T = ctx["T"]
        if K >= T:
            return np.arange(T)
        s = self.scores(ctx)
        min_gap = max(1, int(round(min_gap_frac * T / K)))
        return _greedy_peaks(s, K, T, min_gap)
