"""Unified FLOPs model for Qwen2-VL inference, accounting for BOTH the vision
encoder and the language model, so frame selection (fewer frames -> less of both)
and FastV token pruning (same frames, fewer LLM tokens in deep layers) are
compared on one axis.

Approximations (standard 2*N-params-per-token forward cost):
  vision:  the ViT processes the pre-merge patches = 4x the post-merge vision
           tokens the LLM sees (Qwen2-VL does a 2x2 spatial merge).
  llm:     L layers; total LLM params P_llm; per-layer cost ~ 2*(P_llm/L) per token.
           FastV prunes visual tokens after `prune_layer`, so the deep layers run
           on a shorter sequence.
Returned in TFLOPs. Absolute scale is approximate; the Pareto ORDERING (which is
what we claim) is robust to the constants.
"""
P_VIS = 0.675e9     # Qwen2-VL ViT params
P_LLM = 7.6e9       # Qwen2-VL-7B language-model params
N_LAYERS = 28
MERGE = 4           # 2x2 spatial merge: ViT sees 4x the LLM vision tokens


def vision_tflops(vis_tokens):
    return 2 * P_VIS * MERGE * vis_tokens / 1e12


def llm_tflops(seq_full, vis_tokens, prune_layer=None, keep_ratio=1.0):
    """seq_full = total tokens (text + vision) entering the LLM. With FastV, after
    `prune_layer` layers the visual tokens drop to keep_ratio of vis_tokens."""
    per = 2 * (P_LLM / N_LAYERS) / 1e12
    if prune_layer is None or keep_ratio >= 1.0:
        return per * seq_full * N_LAYERS
    seq_pruned = seq_full - vis_tokens * (1 - keep_ratio)
    return per * (prune_layer * seq_full + (N_LAYERS - prune_layer) * seq_pruned)


def total_tflops(vis_tokens, seq_full, prune_layer=None, keep_ratio=1.0):
    return (vision_tflops(vis_tokens) +
            llm_tflops(seq_full, vis_tokens, prune_layer, keep_ratio))


# LLaVA-OneVision: SigLIP-so400m vision (~0.4B), anyres (~1 token per patch, no 4x
# spatial merge), Qwen2-7B LLM. Same FastV-aware LLM accounting.
P_VIS_LLAVA = 0.4e9
MERGE_LLAVA = 1


def total_tflops_llava(vis_tokens, seq_full, prune_layer=None, keep_ratio=1.0):
    vis = 2 * P_VIS_LLAVA * MERGE_LLAVA * vis_tokens / 1e12
    return vis + llm_tflops(seq_full, vis_tokens, prune_layer, keep_ratio)
