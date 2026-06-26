"""Video decoding + CHEAP per-frame signals (CPU only, numpy/cv2).

The candidate frame *pool* is a dense low-fps sampling of the video. The glance
policy selects a budget-limited subset of this pool to send to the (expensive)
VLM. Everything here is meant to be far cheaper than one VLM vision-encoder pass,
so it is fair to run on every candidate frame.
"""
from __future__ import annotations

import numpy as np
import cv2


def decode_video(path, target_fps=2.0, max_frames=256, long_side=None, seek=False):
    """Decode `path` into a list of RGB uint8 frames sampled at ~target_fps.

    Returns (frames, timestamps_sec). Caps at max_frames by widening the stride
    so very long videos still fit a fixed pool. long_side, if set, downscales
    frames (keeps aspect) — only affects the candidate pool we hand to policies;
    the VLM re-reads its own frames at its own resolution.
    """
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f"cannot open video: {path}")
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    n_total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    if n_total <= 0:
        # some containers lie; fall back to reading all then subsampling
        frames_all = []
        while True:
            ok, fr = cap.read()
            if not ok:
                break
            frames_all.append(fr)
        cap.release()
        n_total = len(frames_all)
        if n_total == 0:
            raise RuntimeError(f"no frames decoded: {path}")
        idx = _pool_indices(n_total, src_fps, target_fps, max_frames)
        frames = [frames_all[i] for i in idx]
    elif seek:
        # for long videos, seek directly to each sampled index (sequential read
        # of an hour-long file is far too slow for a sparse pool)
        idx = _pool_indices(n_total, src_fps, target_fps, max_frames)
        frames = []
        for fi in idx:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(fi))
            ok, fr = cap.read()
            if ok:
                frames.append(fr)
        cap.release()
        idx = idx[: len(frames)]
    else:
        idx = _pool_indices(n_total, src_fps, target_fps, max_frames)
        frames = []
        want = set(int(i) for i in idx)
        i = 0
        # sequential read is more reliable than per-frame seeking on many codecs
        while True:
            ok, fr = cap.read()
            if not ok:
                break
            if i in want:
                frames.append(fr)
            i += 1
            if len(frames) == len(idx):
                break
        cap.release()

    out = []
    for fr in frames:
        fr = cv2.cvtColor(fr, cv2.COLOR_BGR2RGB)
        if long_side is not None:
            h, w = fr.shape[:2]
            s = long_side / max(h, w)
            if s < 1.0:
                fr = cv2.resize(fr, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
        out.append(fr)
    ts = (idx.astype(np.float64) / max(src_fps, 1e-6))
    return out, ts[: len(out)]


def _pool_indices(n_total, src_fps, target_fps, max_frames):
    stride = max(1, int(round(src_fps / max(target_fps, 1e-6))))
    idx = np.arange(0, n_total, stride)
    if len(idx) > max_frames:
        idx = np.linspace(0, n_total - 1, max_frames).round().astype(int)
    return np.unique(idx)


def motion_energy(frames, grid=64):
    """Per-frame motion = mean abs pixel diff to the previous frame, computed on
    a small grayscale grid. frames[0] gets the same value as frames[1] (no prior).
    Returns float32 array in [0,1]-ish range.
    """
    if len(frames) == 0:
        return np.zeros(0, np.float32)
    small = [cv2.cvtColor(cv2.resize(f, (grid, grid), interpolation=cv2.INTER_AREA),
                          cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0 for f in frames]
    me = np.zeros(len(frames), np.float32)
    for i in range(1, len(frames)):
        me[i] = float(np.abs(small[i] - small[i - 1]).mean())
    if len(frames) > 1:
        me[0] = me[1]
    return me


def color_hist_drift(frames, bins=32):
    """Cheap appearance-drift proxy without a neural encoder: chi-square distance
    between consecutive HSV color histograms. A fallback / ablation for the
    learned-embedding drift in frontend.py.
    """
    if len(frames) == 0:
        return np.zeros(0, np.float32)
    hists = []
    for f in frames:
        hsv = cv2.cvtColor(f, cv2.COLOR_RGB2HSV)
        h = cv2.calcHist([hsv], [0, 1], None, [bins, bins], [0, 180, 0, 256])
        h = cv2.normalize(h, h).flatten()
        hists.append(h)
    d = np.zeros(len(frames), np.float32)
    for i in range(1, len(frames)):
        d[i] = float(cv2.compareHist(hists[i], hists[i - 1], cv2.HISTCMP_CHISQR_ALT))
    if len(frames) > 1:
        d[0] = d[1]
    return d
