"""Video-MME multiple-choice loader. 2700 questions, 900 each short/medium/long.
We tag each question as localizable (perception/recognition: the answer is at a
specific moment) or holistic (reasoning/synopsis: needs the whole video), to test
the paper's prediction that glancing helps the former on natural long video.

Columns: video_id, duration, domain, task_type, question, options (A.-prefixed),
answer (letter), videoID (= video filename stem).
"""
from __future__ import annotations

import re
import random

import pandas as pd

from eval.nextqa import build_video_index

_PREFIX = re.compile(r"^\s*[A-D][\.\)]\s*")

LOCALIZABLE = {
    "Object Recognition", "Attribute Perception", "OCR Problems",
    "Spatial Perception", "Temporal Perception", "Counting Problem",
}
HOLISTIC = {
    "Information Synopsis", "Object Reasoning", "Action Reasoning",
    "Temporal Reasoning", "Spatial Reasoning", "Action Recognition",
}


def load_videomme_mc(parquet_path, video_dir, n=None, seed=0, durations=None,
                     groups=None, require_video=True):
    df = pd.read_parquet(parquet_path)
    vidx = build_video_index(video_dir) if video_dir else {}
    items = []
    for _, r in df.iterrows():
        if durations is not None and r["duration"] not in durations:
            continue
        tt = str(r["task_type"])
        grp = "localizable" if tt in LOCALIZABLE else (
            "holistic" if tt in HOLISTIC else "other")
        if groups is not None and grp not in groups:
            continue
        vid = str(r["videoID"])
        path = vidx.get(vid)
        if require_video and path is None:
            continue
        opts = [_PREFIX.sub("", str(o)).strip() for o in list(r["options"])]
        gold = "ABCD".index(str(r["answer"]).strip())
        items.append(dict(
            video_id=vid, video_path=path,
            question=str(r["question"]).strip(), options=opts, gold=gold,
            qtype=tt, group=grp, duration=str(r["duration"]),
            qid=str(r["question_id"]),
        ))
    if n is not None and n < len(items):
        items = random.Random(seed).sample(items, n)
    return items
