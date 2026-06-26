"""EgoSchema (Subset, 500 Q) multiple-choice loader.

3-minute egocentric clips, 5 options, long-form temporal reasoning — the high-
redundancy regime where budgeted glancing should help most. Parquet columns:
question_idx, question, video_idx (uuid = video filename stem), option (list of 5
strings, pre-prefixed "A. ..."), answer (gold idx 0-4).
"""
from __future__ import annotations

import re
import random

import pandas as pd

from eval.nextqa import build_video_index

_PREFIX = re.compile(r"^\s*[A-E][\.\)]\s*")


def load_egoschema_mc(parquet_path, video_dir, n=None, seed=0, require_video=True):
    df = pd.read_parquet(parquet_path)
    vidx = build_video_index(video_dir) if video_dir else {}
    items = []
    for _, r in df.iterrows():
        vid = str(r["video_idx"])
        path = vidx.get(vid)
        if require_video and path is None:
            continue
        opts = [_PREFIX.sub("", str(o)).strip() for o in list(r["option"])]
        items.append(dict(
            video_id=vid, video_path=path,
            question=str(r["question"]).strip(),
            options=opts, gold=int(r["answer"]),
            qtype="egoschema", group="egoschema",
            qid=int(r["question_idx"]),
        ))
    if n is not None and n < len(items):
        items = random.Random(seed).sample(items, n)
    return items
