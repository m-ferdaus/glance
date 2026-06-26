"""Cheap front-end: per-frame embeddings + appearance-drift signal.

Embeddings power (a) the diversity/keyframe baseline (FPS over CLIP features =
the standard "CLIP-similarity keyframe" baseline) and (b) the learned-drift
signal fed to the glance controller. We run CLIP at LOW resolution and in fp16 so
the front-end stays a small fraction of one Qwen2-VL vision pass; the paper's
production front-end distills this to a 1-2 layer encoder, an orthogonal
efficiency knob that does not change the selection comparison.
"""
from __future__ import annotations

import numpy as np
import torch
from PIL import Image
from transformers import CLIPModel, CLIPImageProcessor, CLIPTokenizerFast


class FrameEmbedder:
    def __init__(self, model_id="openai/clip-vit-large-patch14", device="cuda",
                 dtype=torch.float16, image_size=112):
        self.device = device
        self.proc = CLIPImageProcessor.from_pretrained(model_id)
        # low-res to keep the front-end cheap
        self.proc.size = {"shortest_edge": image_size}
        self.proc.crop_size = {"height": image_size, "width": image_size}
        self.tok = CLIPTokenizerFast.from_pretrained(model_id)
        self.model = CLIPModel.from_pretrained(model_id, torch_dtype=dtype).to(device).eval()

    @torch.no_grad()
    def embed(self, frames, batch_size=64):
        pil = [f if isinstance(f, Image.Image)
               else Image.fromarray(np.asarray(f).astype(np.uint8)) for f in frames]
        embs = []
        for i in range(0, len(pil), batch_size):
            px = self.proc(pil[i:i + batch_size], return_tensors="pt")["pixel_values"]
            px = px.to(self.device, dtype=self.model.dtype)
            # interpolate_pos_encoding lets us run CLIP below its native 224px,
            # keeping the front-end a fraction of a full Qwen2-VL vision pass.
            e = self.model.get_image_features(pixel_values=px, interpolate_pos_encoding=True)
            embs.append(e.float().cpu().numpy())
        return np.concatenate(embs, 0) if embs else np.zeros((0, 768), np.float32)

    @torch.no_grad()
    def embed_text(self, texts):
        """CLIP text embeddings, aligned with image embeddings (same space).
        Used for the question-conditioned relevance policy."""
        if isinstance(texts, str):
            texts = [texts]
        t = self.tok(texts, padding=True, truncation=True, max_length=77,
                     return_tensors="pt").to(self.device)
        e = self.model.get_text_features(**t)
        return e.float().cpu().numpy()

    @staticmethod
    def drift(emb):
        """Per-frame embedding drift = cosine distance to previous frame."""
        if len(emb) == 0:
            return np.zeros(0, np.float32)
        e = emb / (np.linalg.norm(emb, axis=1, keepdims=True) + 1e-8)
        d = np.zeros(len(emb), np.float32)
        for i in range(1, len(emb)):
            d[i] = float(1 - e[i] @ e[i - 1])
        if len(emb) > 1:
            d[0] = d[1]
        return d
