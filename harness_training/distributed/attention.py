"""Causal context-parallel Flash Attention without replacing global operators.

Each rank keeps its local queries and visits one KV shard at a time. Backward
uses the merged output and global log-normalizer, then sums each KV owner's
gradient. No full-sequence KV tensor or attention matrix is materialized.
"""

import torch
import torch.distributed as dist


def _cpu_attention(q, k, v, causal, scale):
    """Small CPU reference for numerical tests; CUDA always uses FlashAttention."""
    scores = q @ k.transpose(-1, -2) * scale
    if causal:
        mask = torch.ones(scores.shape[-2:], dtype=torch.bool, device=q.device).triu(1)
        scores = scores.masked_fill(mask, -torch.inf)
    normalizer = scores.logsumexp(-1)
    return scores.softmax(-1) @ v, normalizer


def _keys(k, v, owner, group):
    source = dist.get_global_rank(group, owner)
    rank = dist.get_rank(group)
    key = k.detach().clone() if owner == rank else torch.empty_like(k)
    value = v.detach().clone() if owner == rank else torch.empty_like(v)
    dist.broadcast(key, source, group=group)
    dist.broadcast(value, source, group=group)
    return key, value


class _CausalAttention(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, group, scale):
        if q.shape != k.shape or q.shape != v.shape:
            raise ValueError("CP attention requires equal local Q/K/V shapes; expand grouped KV heads first")
        rank, size = dist.get_rank(group), dist.get_world_size(group)
        output = torch.zeros_like(q, dtype=torch.float32)
        normalizer = torch.full(q.shape[:-1], -torch.inf, device=q.device, dtype=torch.float32)
        for owner in range(size):
            key, value = _keys(k, v, owner, group)
            if owner > rank:
                continue
            if q.device.type == 'cpu':
                local_output, local_lse = _cpu_attention(q, key, value, owner == rank, scale)
            else:
                local_output, local_lse = torch.ops.aten._scaled_dot_product_flash_attention(
                    q, key, value, 0.0, owner == rank, scale=scale)[:2]
            merged = torch.logaddexp(normalizer, local_lse)
            output = (output * (normalizer - merged).exp().unsqueeze(-1)
                      + local_output.float() * (local_lse - merged).exp().unsqueeze(-1))
            normalizer = merged
        output = output.to(q.dtype)
        ctx.group, ctx.scale = group, scale
        ctx.save_for_backward(q, k, v, output, normalizer)
        return output

    @staticmethod
    def backward(ctx, grad):
        q, k, v, output, normalizer = ctx.saved_tensors
        group, scale = ctx.group, ctx.scale
        rank, size = dist.get_rank(group), dist.get_world_size(group)
        dq = torch.zeros_like(q, dtype=torch.float32)
        dk, dv = torch.zeros_like(k), torch.zeros_like(v)
        for owner in range(size):
            key, value = _keys(k, v, owner, group)
            key_grad, value_grad = torch.zeros_like(k), torch.zeros_like(v)
            if owner <= rank:
                # Obtain the backend's sequence metadata and RNG tensors without
                # depending on undefined tensors' representation in Python.
                if q.device.type == 'cpu':
                    scores = q @ key.transpose(-1, -2) * scale
                    if owner == rank:
                        scores.masked_fill_(torch.ones(scores.shape[-2:], dtype=torch.bool).triu(1), -torch.inf)
                    probabilities = (scores - normalizer.unsqueeze(-1)).exp()
                    value_grad = probabilities.transpose(-1, -2) @ grad
                    ds = probabilities * (grad @ value.transpose(-1, -2) - (grad * output).sum(-1, keepdim=True)) * scale
                    query_grad, key_grad = ds @ key, ds.transpose(-1, -2) @ q
                else:
                    part = torch.ops.aten._scaled_dot_product_flash_attention(
                        q, key, value, 0.0, owner == rank, scale=scale)
                    query_grad, key_grad, value_grad = torch.ops.aten._scaled_dot_product_flash_attention_backward(
                        grad.contiguous(), q, key, value, output, normalizer,
                        part[2], part[3], part[4], part[5], 0.0, owner == rank,
                        part[6], part[7], scale=scale)
                dq += query_grad.float()
            source = dist.get_global_rank(group, owner)
            dist.reduce(key_grad, source, group=group)
            dist.reduce(value_grad, source, group=group)
            if rank == owner:
                dk, dv = key_grad, value_grad
        return dq.to(q.dtype), dk, dv, None, None


def causal_context_attention(q, k, v, *, group, scale):
    """Attend contiguous, equal-length CP shards in global causal order."""
    return _CausalAttention.apply(q.contiguous(), k.contiguous(), v.contiguous(), group, scale)
