"""Train the SelectorMLP on per-frame utility labels from gen_utility.py.
Regresses VLM per-frame utility (P(gold)) from frozen CLIP features, with a
held-out split. We report the ranking correlation of the trained scorer vs.\ the
raw cosine-relevance signal, to quantify how much a trained selector adds over the
training-free one.

Run: python eval/train_selector.py --data results/selector/utility.npz
"""
from __future__ import annotations

import os
import sys
import argparse

import numpy as np
import torch
import torch.nn as nn
from scipy.stats import spearmanr

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.trained_selector import SelectorMLP


def feats_per_row(fe, qe):
    fe = fe / (np.linalg.norm(fe, axis=1, keepdims=True) + 1e-8)
    qe = qe / (np.linalg.norm(qe, axis=1, keepdims=True) + 1e-8)
    cos = np.sum(fe * qe, axis=1, keepdims=True)
    return np.concatenate([fe, qe, fe * qe, cos], axis=1).astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="results/selector/utility.npz")
    ap.add_argument("--epochs", type=int, default=300)
    ap.add_argument("--out", default="results/selector/selector.pt")
    a = ap.parse_args()

    d = np.load(a.data)
    X = feats_per_row(d["frame_emb"], d["q_emb"])
    y = d["utility"].astype(np.float32)
    cos = d["frame_emb"]; qe = d["q_emb"]
    raw_cos = np.sum((cos / (np.linalg.norm(cos, axis=1, keepdims=True) + 1e-8)) *
                     (qe / (np.linalg.norm(qe, axis=1, keepdims=True) + 1e-8)), axis=1)

    n = len(X)
    rng = np.random.RandomState(0)
    perm = rng.permutation(n)
    ntr = int(0.8 * n)
    tr, te = perm[:ntr], perm[ntr:]
    mean = X[tr].mean(0); std = X[tr].std(0)
    Xn = (X - mean) / (std + 1e-6)

    model = SelectorMLP(X.shape[1])
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    lossf = nn.MSELoss()
    Xtr = torch.tensor(Xn[tr]); ytr = torch.tensor(y[tr])
    Xte = torch.tensor(Xn[te])
    for ep in range(a.epochs):
        model.train(); opt.zero_grad()
        loss = lossf(model(Xtr), ytr); loss.backward(); opt.step()
    model.eval()
    with torch.no_grad():
        pred = model(Xte).numpy()
    # how well does each signal rank frames by true utility?
    rho_trained = spearmanr(pred, y[te]).correlation
    rho_cos = spearmanr(raw_cos[te], y[te]).correlation
    print(f"held-out Spearman(util): trained={rho_trained:.3f}  raw-cosine={rho_cos:.3f}")
    torch.save({"model": model.state_dict(), "feat_mean": mean, "feat_std": std,
                "rho_trained": float(rho_trained), "rho_cos": float(rho_cos)}, a.out)
    print(f"saved {a.out}")


if __name__ == "__main__":
    main()
