"""LLaVA-1.5-7B runner: an answerer from a DIFFERENT MODEL FAMILY.

A reviewer observed that our model-agnostic claim rested on three VLMs that all
belong to the Qwen family, and they were right -- Qwen2-VL, Qwen2.5-VL and
LLaVA-OneVision all use a Qwen2 language model (`Qwen2ForCausalLM`), so the only
thing that varied was the vision tower and the connector. LLaVA-1.5 uses a
Llama/Vicuna backbone (`LlamaForCausalLM`) with a CLIP-ViT-L tower, which is a
genuinely different lineage.

The caveat this runner carries, and which the paper must state: LLaVA-1.5 was
trained on single images, not on frame sequences. Absolute accuracy is therefore
low and not comparable to the video-native models. What remains valid is the
*within-model* comparison at matched budget -- uniform versus a selector on the
same frames -- which is the only thing the model-agnostic claim needs.

Mirrors QwenVideoRunner.answer_mc: selected frames in, MC answer scored by the
first-token option-letter logit, plus exact vision-token cost from the image
placeholder count.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import torch
from PIL import Image
from transformers import LlavaForConditionalGeneration, AutoProcessor

LETTERS = "ABCDEFGH"


@dataclass
class MCResult:
    pred: str
    correct: bool
    logits: dict
    n_frames: int
    vision_tokens: int
    extra: dict = field(default_factory=dict)


class Llava15Runner:
    def __init__(self, model_id="llava-hf/llava-1.5-7b-hf",
                 device="cuda", dtype=torch.float16, attn_implementation="sdpa"):
        self.device = device
        self.processor = AutoProcessor.from_pretrained(model_id)
        self.model = LlavaForConditionalGeneration.from_pretrained(
            model_id, torch_dtype=dtype, attn_implementation=attn_implementation).to(device).eval()
        self.image_token_id = self.model.config.image_token_index
        self._letter_ids = self._build_letter_ids()
        self._fastv = None

    def _build_letter_ids(self):
        tok = self.processor.tokenizer
        ids = {}
        for L in LETTERS:
            cand = set()
            for form in (L, " " + L):
                e = tok.encode(form, add_special_tokens=False)
                if e:
                    cand.add(e[0])
            ids[L] = sorted(cand)
        return ids

    @staticmethod
    def _to_pil(frames):
        out = []
        for f in frames:
            if isinstance(f, Image.Image):
                out.append(f.convert("RGB"))
            else:
                out.append(Image.fromarray(np.asarray(f).astype(np.uint8)).convert("RGB"))
        return out

    @torch.no_grad()
    def answer_mc(self, frames, question, options, gold_idx=None,
                  max_pixels=None, prefix=None, fastv=None) -> MCResult:
        pil = self._to_pil(frames)
        n = len(options)
        letters = LETTERS[:n]
        opt_txt = "\n".join(f"{L}. {o}" for L, o in zip(letters, options))
        pre = (prefix + "\n") if prefix else ""
        prompt = (f"{pre}{question}\nOptions:\n{opt_txt}\n"
                  f"Answer with the letter of the correct option only.")
        content = [{"type": "image"} for _ in pil] + [{"type": "text", "text": prompt}]
        conv = [{"role": "user", "content": content}]
        text = self.processor.apply_chat_template(conv, add_generation_prompt=True)
        inputs = self.processor(images=pil, text=text, return_tensors="pt").to(self.device)
        vis_tokens = int((inputs["input_ids"][0] == self.image_token_id).sum().item())
        extra = {"seq_full": int(inputs["input_ids"].shape[1])}
        if fastv is not None and fastv[1] < 1.0:
            from src.fastv import FastV
            if self._fastv is None:
                self._fastv = FastV(self.model)
            vmask = (inputs["input_ids"] == self.image_token_id)
            self._fastv.enable(vmask, prune_layer=fastv[0], keep_ratio=fastv[1])
            out = self.model(**inputs)
            st = self._fastv.stats
            extra.update({"kept_visual": st.get("kept_visual"), "seq_after": st.get("total_seq_after"),
                          "prune_layer": fastv[0], "keep_ratio": fastv[1]})
            self._fastv.disable()
        else:
            out = self.model(**inputs)
        logits = out.logits[0, -1].float()
        scores = {}
        for L in letters:
            ids = self._letter_ids[L]
            scores[L] = float(torch.logsumexp(logits[ids], dim=0)) if ids else -1e9
        pred = max(scores, key=scores.get)
        correct = (gold_idx is not None) and (letters.index(pred) == gold_idx)
        return MCResult(pred=pred, correct=bool(correct), logits=scores,
                        n_frames=len(frames), vision_tokens=vis_tokens, extra=extra)
