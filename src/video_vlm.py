"""Budgeted Qwen2-VL-7B video runner.

The VLM encodes ONLY the frames a policy selected, at a controllable resolution
(full encode vs low-res glance via max_pixels). Selected frames are passed as
multiple images — robust in the HF Qwen2VL processor and gives an *exact*
per-frame vision-token count, which is our FLOPs proxy. Multiple-choice questions
are scored by the first-token logit over option letters (one decode step, no
brittle text parsing).

Resolution tiers (vision tokens per frame ≈ pixels / 28**2 after 2x2 merge):
  full  = 256 tokens/frame  (max_pixels = 256*28*28)
  low   =  64 tokens/frame  (max_pixels =  64*28*28)
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import torch
from PIL import Image
from transformers import Qwen2VLForConditionalGeneration, AutoProcessor
try:
    from transformers import Qwen2_5_VLForConditionalGeneration
except ImportError:
    Qwen2_5_VLForConditionalGeneration = None

P = 28 * 28  # pixels per (merged) vision token in Qwen2-VL
FULL_MAXPIX = 256 * P
LOW_MAXPIX = 64 * P
LETTERS = "ABCDEFGH"


@dataclass
class MCResult:
    pred: str                       # predicted letter
    correct: bool
    logits: dict                    # letter -> logit
    n_frames: int                   # frames actually encoded
    vision_tokens: int              # total vision tokens (FLOPs proxy)
    extra: dict = field(default_factory=dict)


class QwenVideoRunner:
    def __init__(self, model_id="Qwen/Qwen2-VL-7B-Instruct", device="cuda",
                 dtype=torch.float16, attn_implementation="sdpa"):
        self.device = device
        # min_pixels/max_pixels on the processor set the default; we override
        # per-call below so low-res glances and full encodes share one model.
        self.processor = AutoProcessor.from_pretrained(model_id, min_pixels=4 * P,
                                                        max_pixels=FULL_MAXPIX)
        cls = Qwen2VLForConditionalGeneration
        if "2.5" in model_id and Qwen2_5_VLForConditionalGeneration is not None:
            cls = Qwen2_5_VLForConditionalGeneration
        self.model = cls.from_pretrained(
            model_id, torch_dtype=dtype, attn_implementation=attn_implementation).to(device).eval()
        self.image_pad_id = self.processor.tokenizer.convert_tokens_to_ids("<|image_pad|>")
        self._letter_ids = self._build_letter_ids()
        self._fastv = None      # lazily created FastV patcher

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

    def _build_inputs(self, frames, prompt, max_pixels):
        pil = self._to_pil(frames)
        content = [{"type": "image", "image": im} for im in pil]
        content.append({"type": "text", "text": prompt})
        messages = [{"role": "user", "content": content}]
        text = self.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True)
        inputs = self.processor(text=[text], images=pil, padding=True,
                                return_tensors="pt",
                                min_pixels=4 * P, max_pixels=max_pixels)
        vis_tokens = int((inputs["input_ids"][0] == self.image_pad_id).sum().item())
        return inputs.to(self.device), vis_tokens

    @torch.no_grad()
    def answer_mc(self, frames, question, options, gold_idx=None,
                  max_pixels=FULL_MAXPIX, prefix=None, fastv=None) -> MCResult:
        """Score a multiple-choice question over `options` (list of strings).
        Returns the argmax-letter prediction from the first-token logits.
        `fastv=(prune_layer, keep_ratio)` applies FastV visual-token pruning.
        """
        n = len(options)
        letters = LETTERS[:n]
        opt_txt = "\n".join(f"{L}. {o}" for L, o in zip(letters, options))
        pre = (prefix + "\n") if prefix else ""
        prompt = (f"{pre}{question}\nOptions:\n{opt_txt}\n"
                  f"Answer with the letter of the correct option only.")
        inputs, vis_tokens = self._build_inputs(frames, prompt, max_pixels)
        extra = {"seq_full": int(inputs["input_ids"].shape[1])}
        if fastv is not None and fastv[1] < 1.0:
            from src.fastv import FastV
            if self._fastv is None:
                self._fastv = FastV(self.model)
            vmask = (inputs["input_ids"] == self.image_pad_id)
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

    @staticmethod
    def _retier(pil, tiers, base_tokens):
        """Resize each frame so it costs `tier * base_tokens` vision tokens.

        Qwen patches a frame into roughly (h/28)*(w/28) tokens, so scaling both
        linear dimensions by sqrt(tier) scales the token count by tier. This is
        how a multi-resolution policy (Q-Frame) is charged its real cost: the
        processor then reports the actual token count, which is what we plot.
        """
        out = []
        for im, t in zip(pil, tiers):
            # tier 1.0 must cost EXACTLY what the baseline pipeline pays for this
            # frame, which is its own size capped at base_tokens -- not the cap
            # itself. Anchoring on the cap would silently inflate the multi-
            # resolution policy's budget, since our frames sit well below it.
            baseline_px = min(im.width * im.height, base_tokens * P)
            scale = (float(t) * baseline_px / max(im.width * im.height, 1)) ** 0.5
            w = max(28, int(round(im.width * scale / 28)) * 28)
            h = max(28, int(round(im.height * scale / 28)) * 28)
            out.append(im.resize((w, h)))
        return out

    @torch.no_grad()
    def answer_mc_multires(self, frames, tiers, question, options, gold_idx=None,
                           base_tokens=144, prefix=None) -> MCResult:
        """Multiple-choice scoring where each frame carries its OWN resolution.

        Frame-selection baselines spend a fixed number of tokens per frame;
        Q-Frame instead varies resolution with query relevance, so it can cover
        more frames for the same tokens. We pre-resize per frame and let the
        processor count the tokens, so the reported cost is measured rather than
        assumed and the comparison stays matched-budget on the token axis.
        """
        n = len(options)
        letters = LETTERS[:n]
        opt_txt = "\n".join(f"{L}. {o}" for L, o in zip(letters, options))
        pre = (prefix + "\n") if prefix else ""
        prompt = (f"{pre}{question}\nOptions:\n{opt_txt}\n"
                  f"Answer with the letter of the correct option only.")
        pil = self._retier(self._to_pil(frames), tiers, base_tokens)
        content = [{"type": "image", "image": im} for im in pil]
        content.append({"type": "text", "text": prompt})
        text = self.processor.apply_chat_template(
            [{"role": "user", "content": content}], tokenize=False,
            add_generation_prompt=True)
        inputs = self.processor(text=[text], images=pil, padding=True,
                                return_tensors="pt", min_pixels=4 * P,
                                max_pixels=int(max(tiers) * base_tokens * P) + P)
        vis_tokens = int((inputs["input_ids"][0] == self.image_pad_id).sum().item())
        inputs = inputs.to(self.device)
        logits = self.model(**inputs).logits[0, -1].float()
        scores = {}
        for L in letters:
            ids = self._letter_ids[L]
            scores[L] = float(torch.logsumexp(logits[ids], dim=0)) if ids else -1e9
        pred = max(scores, key=scores.get)
        correct = (gold_idx is not None) and (letters.index(pred) == gold_idx)
        return MCResult(pred=pred, correct=bool(correct), logits=scores,
                        n_frames=len(frames), vision_tokens=vis_tokens,
                        extra={"tiers": [float(t) for t in tiers]})

    @torch.no_grad()
    def answer_open(self, frames, question, max_pixels=FULL_MAXPIX,
                    max_new_tokens=24, prefix=None):
        """Free-form answer, no options. This is the open-ended counterpart of
        answer_mc: the model has to produce the answer string rather than pick a
        letter, so there is no option text for either the VLM or the selection
        policy to exploit. Greedy decoding, short cap (answers are a few words).
        Returns (text, vision_tokens)."""
        pre = (prefix + "\n") if prefix else ""
        prompt = (f"{pre}{question}\n"
                  f"Answer in a few words, with no explanation.")
        inputs, vis_tokens = self._build_inputs(frames, prompt, max_pixels)
        out = self.model.generate(**inputs, max_new_tokens=max_new_tokens,
                                  do_sample=False,
                                  pad_token_id=self.processor.tokenizer.eos_token_id)
        gen = out[0, inputs["input_ids"].shape[1]:]
        txt = self.processor.tokenizer.decode(gen, skip_special_tokens=True).strip()
        return txt, vis_tokens

    @torch.no_grad()
    def vision_tokens_for(self, frames, max_pixels=FULL_MAXPIX):
        """Cost-only: how many vision tokens these frames cost at this resolution
        (no forward pass through the LLM). Used to budget without decoding."""
        _, vis = self._build_inputs(frames, "x", max_pixels)
        return vis
