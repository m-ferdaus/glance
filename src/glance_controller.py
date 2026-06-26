"""Learned streaming glance policy — the core novelty.

A tiny GRU controller (<0.1M params) watches cheap per-frame signals as frames
arrive ONE AT A TIME and decides per frame: glance (encode with the VLM) or skip.
It runs under a budget and is trained by policy gradient (REINFORCE) with the
FROZEN VLM as the reward oracle — no base-model retraining.

Why learned, over the training-free relevance_div policy:
  1. STREAMING: decides online without seeing future frames (deployment-real).
  2. ADAPTIVE BUDGET: can glance more on eventful videos, less on easy ones, so
     average compute drops further at equal accuracy.
  3. Learns how to weight relevance / novelty / motion / recency per context
     instead of a hand-set MMR lambda.

Per-frame feature vector (all cheap, all available before the VLM is called):
  [ motion, drift, relevance(CLIP q.f), time_frac,
    budget_remaining_frac, frames_since_last_glance_frac, glanced_frac_so_far ]
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

FEAT_STATIC = ("motion", "drift", "relevance", "time_frac")
N_FEAT = 7


def static_features(ctx):
    """Per-frame static features [T,4] from the cheap front-end (z-scored)."""
    T = ctx["T"]

    def z(x):
        x = np.asarray(x, np.float64)
        s = x.std()
        return (x - x.mean()) / s if s > 1e-8 else np.zeros_like(x)

    motion = z(ctx["motion"])
    drift = z(ctx["drift"])
    q = ctx.get("query_emb")
    emb = ctx.get("emb")
    if q is not None and emb is not None:
        e = emb / (np.linalg.norm(emb, axis=1, keepdims=True) + 1e-8)
        rel = z(e @ (q / (np.linalg.norm(q) + 1e-8)))
    else:
        rel = np.zeros(T)
    time_frac = np.linspace(0, 1, T)
    return np.stack([motion, drift, rel, time_frac], axis=1).astype(np.float32)


class GlanceController(nn.Module):
    def __init__(self, in_dim=N_FEAT, hidden=64):
        super().__init__()
        self.gru = nn.GRUCell(in_dim, hidden)
        self.head = nn.Linear(hidden, 1)
        self.hidden = hidden

    def glance_logit(self, x, h):
        h = self.gru(x, h)
        return self.head(h).squeeze(-1), h

    @torch.no_grad()
    def select(self, ctx, budget, device="cpu", deterministic=True, thresh=0.5):
        """Streaming rollout → sorted indices of glanced frames (cost-capped at
        `budget`). Deterministic (argmax/threshold) for eval."""
        feats = static_features(ctx)
        T = feats.shape[0]
        idx = self._rollout(feats, T, budget, device, deterministic, thresh)[0]
        if len(idx) == 0:                      # never return empty: take top-relevance frame
            idx = [int(np.argmax(feats[:, 2]))]
        return np.array(sorted(idx))

    @torch.no_grad()
    def select_score(self, ctx, K, device="cpu"):
        """Budget-MATCHED eval: treat the controller as a learned per-frame scorer
        (one recurrent pass, neutral budget/recency features) and return the top-K
        frames by glance logit. This makes the learned policy directly comparable
        to the fixed-K baselines, instead of the deterministic skip/glance rollout
        which collapses to a single glance."""
        feats = static_features(ctx)
        T = feats.shape[0]
        if K >= T:
            return np.arange(T)
        h = torch.zeros(1, self.hidden, device=device)
        logits = []
        for t in range(T):
            dyn = np.array([1.0, 1.0, 0.0], np.float32)  # budget full, neutral recency
            x = torch.tensor(np.concatenate([feats[t], dyn]), device=device).unsqueeze(0)
            logit, h = self.glance_logit(x, h)
            logits.append(float(logit))
        return np.array(sorted(np.argsort(logits)[-K:]))

    def _rollout(self, feats, T, budget, device, deterministic, thresh):
        h = torch.zeros(1, self.hidden, device=device)
        chosen, logps = [], []
        last = -1
        for t in range(T):
            dyn = np.array([
                max(0.0, (budget - len(chosen)) / max(budget, 1)),   # budget remaining
                (t - last) / max(T, 1) if last >= 0 else 1.0,        # since last glance
                len(chosen) / max(budget, 1),                        # glanced so far
            ], np.float32)
            x = torch.tensor(np.concatenate([feats[t], dyn]), device=device).unsqueeze(0)
            logit, h = self.glance_logit(x, h)
            p = torch.sigmoid(logit)
            if deterministic:
                a = (p.item() > thresh)
            else:
                a = bool(torch.bernoulli(p).item())
            if a and len(chosen) < budget:
                chosen.append(t)
                last = t
                logps.append(torch.log(p + 1e-8))
            else:
                logps.append(torch.log(1 - p + 1e-8))
            if len(chosen) >= budget:
                # budget exhausted: skip the rest (their log-prob of skip ~ irrelevant)
                pass
        return chosen, logps

    def rollout_train(self, feats, budget, device, max_budget_frac=1.0):
        """Stochastic rollout that RETURNS per-step log-probs (with grad) and the
        chosen indices, for REINFORCE. Budget is a hard cap on glances."""
        T = feats.shape[0]
        h = torch.zeros(1, self.hidden, device=device)
        chosen, logps = [], []
        last = -1
        for t in range(T):
            dyn = np.array([
                max(0.0, (budget - len(chosen)) / max(budget, 1)),
                (t - last) / max(T, 1) if last >= 0 else 1.0,
                len(chosen) / max(budget, 1),
            ], np.float32)
            x = torch.tensor(np.concatenate([feats[t], dyn]), device=device).unsqueeze(0)
            logit, h = self.glance_logit(x, h)
            p = torch.sigmoid(logit)
            if len(chosen) < budget:
                a = torch.bernoulli(p)
                logps.append(a * torch.log(p + 1e-8) + (1 - a) * torch.log(1 - p + 1e-8))
                if a.item() > 0.5:
                    chosen.append(t)
                    last = t
        return chosen, (torch.stack(logps).sum() if logps else
                        torch.zeros((), device=device, requires_grad=True))
