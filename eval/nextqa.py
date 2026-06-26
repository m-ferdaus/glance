"""NExT-QA multiple-choice loader.

Parquet columns: video, frame_count, width, height, question, answer (gold idx
0-4), qid, type, a0..a4. `type` groups questions: causal (CW/CH), temporal
(TC/TN/TP), descriptive (DC/DL/DO) — temporal/causal are where *which* frames you
look at matters most.
"""
from __future__ import annotations

import os
import glob
import random

import pandas as pd

TYPE_GROUP = {
    "CW": "causal", "CH": "causal",
    "TC": "temporal", "TN": "temporal", "TP": "temporal",
    "DC": "descriptive", "DL": "descriptive", "DO": "descriptive",
}


def build_video_index(video_dir):
    """Map video-id stem -> file path for every video under video_dir."""
    idx = {}
    for ext in ("mp4", "webm", "avi", "mkv"):
        for p in glob.glob(os.path.join(video_dir, "**", f"*.{ext}"), recursive=True):
            idx[os.path.splitext(os.path.basename(p))[0]] = p
    return idx


def load_nextqa_mc(parquet_path, video_dir, n=None, seed=0, types=None,
                   require_video=True):
    df = pd.read_parquet(parquet_path)
    vidx = build_video_index(video_dir) if video_dir else {}
    items = []
    for _, r in df.iterrows():
        grp = TYPE_GROUP.get(r["type"], "other")
        if types is not None and grp not in types and r["type"] not in types:
            continue
        vid = str(r["video"])
        path = vidx.get(vid)
        if require_video and path is None:
            continue
        items.append(dict(
            video_id=vid, video_path=path,
            question=str(r["question"]).strip(),
            options=[str(r[f"a{i}"]).strip() for i in range(5)],
            gold=int(r["answer"]), qtype=str(r["type"]), group=grp,
            qid=int(r["qid"]),
        ))
    if n is not None and n < len(items):
        rng = random.Random(seed)
        items = rng.sample(items, n)
    return items
