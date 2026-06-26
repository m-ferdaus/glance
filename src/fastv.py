"""FastV-style visual-token pruning for Qwen2-VL, as a real efficiency baseline.

FastV (Chen et al., ECCV'24) observes that visual tokens are highly redundant in
the deep layers of a VLM: after an early layer K, one can rank visual tokens by the
attention they receive and keep only a fraction R, pruning the rest, with little
accuracy loss and large FLOPs savings. We reimplement it on Qwen2-VL by patching
the text-model forward to drop the lowest-attention visual tokens after layer K,
slicing the hidden states, multimodal-rope position embeddings, position ids, and
causal mask consistently so the kept tokens keep their original positions.

Correctness check: with keep_ratio=1.0 the patched forward reproduces the unpruned
logits exactly (scripts verify max-abs-diff < 1e-3).
"""
from __future__ import annotations

import types

import torch


def _fastv_text_forward(self, input_ids=None, attention_mask=None, position_ids=None,
                        past_key_values=None, inputs_embeds=None, use_cache=None,
                        output_attentions=None, output_hidden_states=None,
                        return_dict=None, cache_position=None, **kwargs):
    """Drop-in replacement for Qwen2VLTextModel.forward that prunes visual tokens
    after layer `self._fastv['prune_layer']`, keeping the top `keep_ratio` by
    last-token attention. Single-forward (no cache) path used for MC scoring."""
    cfg = self._fastv
    prune_layer, keep_ratio = cfg["prune_layer"], cfg["keep_ratio"]
    vis_mask = cfg["visual_mask"][0]                      # (seq,) bool, batch=1

    if inputs_embeds is None:
        inputs_embeds = self.embed_tokens(input_ids)
    if cache_position is None:
        cache_position = torch.arange(inputs_embeds.shape[1], device=inputs_embeds.device)
    if position_ids is None:
        position_ids = cache_position.view(1, 1, -1).expand(3, inputs_embeds.shape[0], -1)
    elif position_ids.ndim == 2:
        position_ids = position_ids[None, ...].expand(3, position_ids.shape[0], -1)
    if position_ids.ndim == 3 and position_ids.shape[0] == 4:
        text_position_ids = position_ids[0]; position_ids = position_ids[1:]
    else:
        text_position_ids = position_ids[0]

    from transformers.masking_utils import create_causal_mask
    mask = create_causal_mask(config=self.config, input_embeds=inputs_embeds,
                              attention_mask=attention_mask, cache_position=cache_position,
                              past_key_values=None, position_ids=text_position_ids)

    hidden_states = inputs_embeds
    cos, sin = self.rotary_emb(hidden_states, position_ids)
    pos_emb = (cos, sin)
    cur_cache_pos = cache_position
    cur_text_pos = text_position_ids
    pruned = False

    for li, layer in enumerate(self.layers):
        want_attn = (not pruned) and (li == prune_layer)
        lo = layer(hidden_states, attention_mask=mask, position_ids=cur_text_pos,
                   past_key_value=None, output_attentions=want_attn, use_cache=False,
                   cache_position=cur_cache_pos, position_embeddings=pos_emb, **kwargs)
        hidden_states = lo[0]

        if want_attn and keep_ratio < 1.0:
            attn = lo[1]                                  # (1, heads, q, k)
            last = attn[0].mean(0)[-1]                    # last query token's attn over keys
            vidx = torch.where(vis_mask)[0]
            n_keep = max(1, int(round(keep_ratio * len(vidx))))
            keep_vis = vidx[torch.topk(last[vidx], n_keep).indices]
            keep = torch.zeros(hidden_states.shape[1], dtype=torch.bool, device=hidden_states.device)
            keep[~vis_mask] = True                        # keep all text tokens
            keep[keep_vis] = True
            kidx = torch.where(keep)[0]
            hidden_states = hidden_states[:, kidx]
            cos, sin = pos_emb
            pos_emb = (cos[..., kidx, :], sin[..., kidx, :])
            cur_text_pos = cur_text_pos[:, kidx]
            cur_cache_pos = cur_cache_pos[kidx]
            mask = mask[:, :, kidx][:, :, :, kidx] if mask is not None else None
            cfg["kept_visual"] = int(n_keep)
            cfg["total_seq_after"] = int(keep.sum())
            pruned = True

    hidden_states = self.norm(hidden_states)
    from transformers.modeling_outputs import BaseModelOutputWithPast
    return BaseModelOutputWithPast(last_hidden_state=hidden_states)


def _fastv_qwen2_forward(self, input_ids=None, attention_mask=None, position_ids=None,
                         past_key_values=None, inputs_embeds=None, use_cache=None,
                         cache_position=None, **kwargs):
    """FastV for a STANDARD Qwen2Model (e.g. LLaVA-OneVision's LLM): 2D positions,
    single rotary. Same pruning logic as the Qwen2-VL version."""
    cfg = self._fastv
    prune_layer, keep_ratio = cfg["prune_layer"], cfg["keep_ratio"]
    vis_mask = cfg["visual_mask"][0]
    for k in ("output_attentions", "use_cache", "output_hidden_states", "return_dict"):
        kwargs.pop(k, None)

    if inputs_embeds is None:
        inputs_embeds = self.embed_tokens(input_ids)
    if cache_position is None:
        cache_position = torch.arange(inputs_embeds.shape[1], device=inputs_embeds.device)
    if position_ids is None:
        position_ids = cache_position.unsqueeze(0)

    from transformers.masking_utils import create_causal_mask
    mask = create_causal_mask(config=self.config, input_embeds=inputs_embeds,
                              attention_mask=attention_mask, cache_position=cache_position,
                              past_key_values=None, position_ids=position_ids)
    hidden_states = inputs_embeds
    pos_emb = self.rotary_emb(hidden_states, position_ids)
    cur_pos = position_ids
    cur_cache = cache_position
    pruned = False
    for li, layer in enumerate(self.layers[: self.config.num_hidden_layers]):
        want = (not pruned) and (li == prune_layer) and keep_ratio < 1.0
        cap = {}
        hook = None
        if want:                                       # capture attn weights via hook
            def _h(m, inp, out, cap=cap):
                if isinstance(out, tuple) and len(out) > 1 and out[1] is not None:
                    cap["a"] = out[1]
            hook = layer.self_attn.register_forward_hook(_h)
        lo = layer(hidden_states, attention_mask=mask, position_ids=cur_pos,
                   past_key_value=None, use_cache=False, cache_position=cur_cache,
                   position_embeddings=pos_emb, **kwargs)
        if hook is not None:
            hook.remove()
        hidden_states = lo[0] if isinstance(lo, tuple) else lo
        if want:
            attn = cap["a"]
            last = attn[0].mean(0)[-1]
            vidx = torch.where(vis_mask)[0]
            n_keep = max(1, int(round(keep_ratio * len(vidx))))
            keep_vis = vidx[torch.topk(last[vidx], n_keep).indices]
            keep = torch.zeros(hidden_states.shape[1], dtype=torch.bool, device=hidden_states.device)
            keep[~vis_mask] = True; keep[keep_vis] = True
            kidx = torch.where(keep)[0]
            hidden_states = hidden_states[:, kidx]
            cos, sin = pos_emb; pos_emb = (cos[..., kidx, :], sin[..., kidx, :])
            cur_pos = cur_pos[:, kidx]; cur_cache = cur_cache[kidx]
            mask = mask[:, :, kidx][:, :, :, kidx] if mask is not None else None
            cfg["kept_visual"] = int(n_keep); cfg["total_seq_after"] = int(keep.sum())
            pruned = True
    hidden_states = self.norm(hidden_states)
    from transformers.modeling_outputs import BaseModelOutputWithPast
    return BaseModelOutputWithPast(last_hidden_state=hidden_states)


class FastV:
    """Context-manager-ish patcher. Set cfg before each forward; restores on close."""
    def __init__(self, model):
        self.lm = model.model.language_model
        self._orig = self.lm.forward

    def enable(self, visual_mask, prune_layer=3, keep_ratio=0.5):
        self.lm._fastv = dict(visual_mask=visual_mask, prune_layer=prune_layer,
                              keep_ratio=keep_ratio, kept_visual=int(visual_mask.sum()),
                              total_seq_after=int(visual_mask.shape[1]))
        fwd = _fastv_qwen2_forward if type(self.lm).__name__ == "Qwen2Model" else _fastv_text_forward
        self.lm.forward = types.MethodType(fwd, self.lm)

    def disable(self):
        self.lm.forward = self._orig

    @property
    def stats(self):
        return getattr(self.lm, "_fastv", {})
