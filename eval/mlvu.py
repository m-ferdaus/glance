"""MLVU (dev) multiple-choice loader. Long videos (mostly 8 min, some 20 min) with
task types: plotQA, needle, ego, topic_reasoning, order, count, anomaly_reco.
The `needle` task (find the answer to a question planted in a long video) is a
REAL long-video instance of our synthetic needle protocol; `count`/`order` are
also localizable. Columns: video_name, duration, question, candidates (list),
answer (letter A-D), task_type, question_id.
"""
from __future__ import annotations

import random
import pandas as pd

from eval.nextqa import build_video_index

# localizable single-detail tasks (vs holistic plotQA/topic_reasoning/ego)
LOCALIZABLE = {"needle", "count", "order", "anomaly_reco"}


def load_mlvu_mc(parquet_path, video_dir, n=None, seed=0, task_types=None,
                 require_video=True):
    df = pd.read_parquet(parquet_path)
    vidx = build_video_index(video_dir) if video_dir else {}
    items = []
    for _, r in df.iterrows():
        tt = str(r["task_type"])
        if task_types is not None and tt not in task_types:
            continue
        stem = str(r["video_name"]).rsplit(".", 1)[0]
        path = vidx.get(stem) or vidx.get(str(r["video_name"]))
        if require_video and path is None:
            continue
        opts = [str(o).strip() for o in list(r["candidates"])]
        ans = str(r["answer"]).strip().lstrip("(").rstrip(")")
        gold = "ABCDEFGH".index(ans) if ans in "ABCDEFGH" else 0
        items.append(dict(
            video_id=stem, video_path=path, question=str(r["question"]).split("\n")[0].strip(),
            options=opts, gold=gold, qtype=tt,
            group=("localizable" if tt in LOCALIZABLE else "holistic"),
            duration=float(r["duration"]), qid=str(r["question_id"]) + "_" + stem,
        ))
    if n is not None and n < len(items):
        items = random.Random(seed).sample(items, n)
    return items
