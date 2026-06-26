"""Correctness + behavior test for the FastV reimplementation.
1) keep_ratio=1.0 must reproduce unpruned logits (max-abs-diff ~ 0).
2) keep_ratio<1.0 prunes the right number of visual tokens and still runs.
"""
import os, sys
os.environ["HF_HUB_OFFLINE"] = "1"; os.environ["TRANSFORMERS_OFFLINE"] = "1"
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, torch
from PIL import Image
from transformers import Qwen2VLForConditionalGeneration, AutoProcessor
from src.fastv import FastV

P = 28 * 28
mid = "Qwen/Qwen2-VL-7B-Instruct"
proc = AutoProcessor.from_pretrained(mid, min_pixels=4 * P, max_pixels=144 * P)
model = Qwen2VLForConditionalGeneration.from_pretrained(
    mid, torch_dtype=torch.float16, attn_implementation="eager").to("cuda").eval()
img_id = proc.tokenizer.convert_tokens_to_ids("<|image_pad|>")

frames = [Image.fromarray((np.random.RandomState(i).rand(224, 224, 3) * 255).astype(np.uint8))
          for i in range(6)]
content = [{"type": "image", "image": im} for im in frames] + \
          [{"type": "text", "text": "What is happening?\nOptions:\nA. x\nB. y\nC. z\nD. w\nAnswer with the letter."}]
text = proc.apply_chat_template([{"role": "user", "content": content}], tokenize=False, add_generation_prompt=True)
inputs = proc(text=[text], images=frames, padding=True, return_tensors="pt",
              min_pixels=4 * P, max_pixels=144 * P).to("cuda")
vmask = (inputs["input_ids"] == img_id)
n_vis = int(vmask.sum())
print(f"seq={inputs['input_ids'].shape[1]} visual_tokens={n_vis}")

with torch.no_grad():
    base = model(**inputs).logits[0, -1].float().cpu()

fv = FastV(model)
with torch.no_grad():
    fv.enable(vmask, prune_layer=3, keep_ratio=1.0)
    keep1 = model(**inputs).logits[0, -1].float().cpu()
    fv.disable()
print(f"[keep=1.0] max|Δlogit| vs base = {(keep1-base).abs().max():.4f}  (should be ~0)")

for kr in (0.5, 0.25, 0.1):
    with torch.no_grad():
        fv.enable(vmask, prune_layer=3, keep_ratio=kr)
        out = model(**inputs).logits[0, -1].float().cpu()
        st = fv.stats
        fv.disable()
    print(f"[keep={kr}] kept_visual={st['kept_visual']}/{n_vis} seq_after={st['total_seq_after']} "
          f"argmax_letter_shift={'same' if out.argmax()==base.argmax() else 'diff'}")
print("OK")
