# Datasets

We do **not** redistribute videos. Each benchmark is downloaded from its public
source into the layout the loaders expect. All loaders resolve a video by matching
its id against files found recursively under the dataset directory, so the exact
sub-folder structure does not matter.

The streaming **needle-in-a-haystack** protocol needs no extra download:
`eval/run_needle.py` builds it on the fly from NExT-QA clips. The look-alike and
question-hard distractor variants also read the per-video CLIP embeddings shipped in
`results/video_emb/`.

## NExT-QA (multiple-choice)
```python
from huggingface_hub import hf_hub_download
hf_hub_download("lmms-lab/NExTQA", "MC/test-00000-of-00001.parquet",
               repo_type="dataset", local_dir="data/nextqa")
hf_hub_download("lmms-lab/NExTQA", "videos.zip",
               repo_type="dataset", local_dir="data/nextqa")   # ~6 GB
# unzip videos.zip inside data/nextqa/  ->  data/nextqa/NExTVideo/<id>.mp4
```

## EgoSchema (Subset, with answers)
```python
hf_hub_download("lmms-lab/egoschema", "Subset/test-00000-of-00001.parquet",
               repo_type="dataset", local_dir="data/egoschema")
# videos are in videos_chunked_*.zip (large); unzip under data/egoschema/
```

## Video-MME (medium/long splits used for natural long video)
```python
hf_hub_download("lmms-lab/Video-MME", "videomme/test-00000-of-00001.parquet",
               repo_type="dataset", local_dir="data/videomme")
# videos in videos_chunked_*.zip; unzip under data/videomme/  ->  data/videomme/data/<videoID>.mp4
```

## MLVU (dev, with answers; we use the localizable tasks: needle, count, order, anomaly_reco)
```python
hf_hub_download("sy1998/MLVU_dev", "mlvu/test-00000-of-00001.parquet",
               repo_type="dataset", local_dir="data/mlvu_dev")
# videos in video_part_*.zip; unzip under data/mlvu_dev/  ->  data/mlvu_dev/.../<name>.mp4
```

Expected directory layout:
```
data/
  nextqa/    MC/test-*.parquet   NExTVideo/*.mp4
  egoschema/ Subset/test-*.parquet   videos/*.mp4
  videomme/  videomme/test-*.parquet   data/*.mp4
  mlvu_dev/  mlvu/test-*.parquet   <videos>/*.mp4
```

Each dataset is subject to its original license and terms of use; please consult the
respective dataset pages before downloading.
