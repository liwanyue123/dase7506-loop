"""Incremental greedy decoding for LoopGPT with zero-based absolute positions."""
import torch
from torch.nn import functional as F


def _last_logits(model, ids, start, caches, capacity):
    """Prefill a prompt (start=0) or append one token; KV state is per unrolled layer."""
    batch, length = ids.shape
    stop = start + length
    if stop > capacity:
        raise ValueError(f"sequence length {stop} exceeds context {model.context}")
    positions = torch.arange(start, stop, device=ids.device)
    embedding = model.token(ids) + model.pos(positions)
    hidden = embedding
    depth = 0
    for step in range(model.loops):
        if step and model.inject:
            hidden = hidden + embedding
        for block in model.blocks:
            heads = block.heads
            width = hidden.size(-1)
            qkv = block.qkv(block.norm1(hidden)).view(batch, length, 3, heads, width // heads)
            q, k, v = qkv.permute(2, 0, 3, 1, 4)
            if start == 0:
                cache_shape = (batch, heads, capacity, width // heads)
                caches.append((k.new_empty(cache_shape), v.new_empty(cache_shape)))
            keys, values = caches[depth]
            keys[:, :, start:stop].copy_(k)
            values[:, :, start:stop].copy_(v)
            if start == 0:
                # Preserve the full model's triangular mask and Q/K/V layout on the prompt.
                attended = F.scaled_dot_product_attention(q, k, v, is_causal=True)
            else:
                # The single query is the latest position; every cached key is visible.
                attended = F.scaled_dot_product_attention(q, keys[:, :, :stop], values[:, :, :stop])
            hidden = hidden + block.proj(attended.transpose(1, 2).reshape(batch, length, width))
            hidden = hidden + block.mlp(block.norm2(hidden))
            depth += 1
    return model.head(model.norm(hidden))[:, -1]


@torch.inference_mode()
def greedy(model, prompts, max_new_tokens, end):
    """Return generated token IDs only, repeating EOS for finished rows until all finish.

    Supply equally long, unpadded prompts on the model device. Model mode and dtype are
    inherited from the caller. Each call owns its cache and preserves the model's state.
    """
    if prompts.ndim != 2 or prompts.shape[1] == 0:
        raise ValueError("prompts must be a batch of non-empty sequences")
    if max_new_tokens < 0:
        raise ValueError("max_new_tokens must be nonnegative")
    batch, prompt_length = prompts.shape
    if max_new_tokens == 0 or batch == 0:
        return prompts.new_empty((batch, 0))
    capacity = min(model.context, prompt_length + max_new_tokens - 1)
    caches = []
    ids = prompts
    start = 0
    finished = torch.zeros(batch, dtype=torch.bool, device=prompts.device)
    generated = []
    for _ in range(max_new_tokens):
        logits = _last_logits(model, ids, start, caches, capacity)
        nxt = logits.argmax(-1).masked_fill(finished, end)
        generated.append(nxt)
        finished |= nxt == end
        if bool(finished.all()):
            break
        start += ids.shape[1]
        ids = nxt[:, None]
    return torch.stack(generated, dim=1)
