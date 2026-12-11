"""Tensor-parallel frozen linear weights with trainable LoRA factors.

Weights are sliced in logical coordinates before optional NF4 quantization.
Outputs are replicated; activations can independently be context-sharded.
"""

from typing import Literal

import torch
import torch.distributed as dist
from torch import nn
from torch.nn import functional as F


class _Copy(torch.autograd.Function):
    @staticmethod
    def forward(ctx, value, group):
        ctx.group = group
        return value.clone()

    @staticmethod
    def backward(ctx, grad):
        grad = grad.contiguous().clone()
        dist.all_reduce(grad, group=ctx.group)
        return grad, None


class _Reduce(torch.autograd.Function):
    @staticmethod
    def forward(ctx, value, group):
        result = value.clone()
        dist.all_reduce(result, group=group)
        return result

    @staticmethod
    def backward(ctx, grad):
        return grad, None


class _Gather(torch.autograd.Function):
    @staticmethod
    def forward(ctx, value, group):
        ctx.group = group
        parts = [torch.empty_like(value) for _ in range(dist.get_world_size(group))]
        dist.all_gather(parts, value.contiguous(), group=group)
        return torch.cat(parts, dim=-1)

    @staticmethod
    def backward(ctx, grad):
        return grad.chunk(dist.get_world_size(ctx.group), dim=-1)[dist.get_rank(ctx.group)].contiguous(), None


class _Scatter(torch.autograd.Function):
    @staticmethod
    def forward(ctx, value, group):
        ctx.group = group
        return value.chunk(dist.get_world_size(group), dim=-1)[dist.get_rank(group)].contiguous()

    @staticmethod
    def backward(ctx, grad):
        parts = [torch.empty_like(grad) for _ in range(dist.get_world_size(ctx.group))]
        dist.all_gather(parts, grad.contiguous(), group=ctx.group)
        return torch.cat(parts, dim=-1), None


class TensorParallelLoRALinear(nn.Module):
    """Column/row parallel linear with explicit, already initialized LoRA factors.

    All ranks must supply identical logical weights and factors. Each rank owns
    only its weight shard afterwards. Bias and replicated factors are not summed
    in the forward pass twice. NF4 options match the experiment configuration.
    """

    def __init__(self, weight: torch.Tensor, bias: torch.Tensor | None,
                 lora_a: torch.Tensor, lora_b: torch.Tensor, *,
                 group: dist.ProcessGroup, layout: Literal["column", "row"],
                 scale: float, dropout: float, quantize: bool,
                 compute_dtype: torch.dtype, quant_storage: torch.dtype,
                 double_quant: bool):
        super().__init__()
        if layout not in ("column", "row"):
            raise ValueError(f"Unsupported tensor-parallel layout: {layout}")
        self.group, self.layout, self.scale = group, layout, scale
        self.dropout = nn.Dropout(dropout)
        axis = 0 if layout == "column" else 1
        size, rank = dist.get_world_size(group), dist.get_rank(group)
        if weight.shape[axis] % size:
            raise ValueError("Tensor-parallel weight dimension must be divisible by the group size")
        local = weight.detach().chunk(size, dim=axis)[rank].contiguous()
        if quantize:
            from bitsandbytes.nn import Linear4bit, Params4bit

            self.base = Linear4bit(local.shape[1], local.shape[0], bias=False,
                                  compute_dtype=compute_dtype, compress_statistics=double_quant,
                                  quant_type="nf4", quant_storage=quant_storage)
            self.base.weight = Params4bit(local, requires_grad=False, quant_type="nf4",
                                         compress_statistics=double_quant,
                                         quant_storage=quant_storage).to(weight.device)
        else:
            self.base = nn.Linear(local.shape[1], local.shape[0], bias=False,
                                  device=local.device, dtype=local.dtype)
            self.base.weight = nn.Parameter(local.clone(), requires_grad=False)
        a = lora_a if layout == "column" else lora_a.chunk(size, dim=1)[rank]
        b = lora_b.chunk(size, dim=0)[rank] if layout == "column" else lora_b
        self.lora_a = nn.Parameter(a.detach().clone().contiguous())
        self.lora_b = nn.Parameter(b.detach().clone().contiguous())
        self.bias = nn.Parameter(bias.detach().clone(), requires_grad=False) if bias is not None else None

    def forward(self, inputs):
        # Draw dropout on the replicated input, before choosing a local slice.
        dropped = self.dropout(inputs)
        if self.layout == "column":
            x = _Copy.apply(inputs, self.group)
            z = _Copy.apply(dropped, self.group)
            a = _Copy.apply(self.lora_a, self.group)
            local = self.base(x) + F.linear(F.linear(z.to(a.dtype), a), self.lora_b).to(x.dtype) * self.scale
            output = _Gather.apply(local, self.group)
        else:
            x = _Scatter.apply(inputs, self.group)
            z = _Scatter.apply(dropped, self.group)
            b = _Copy.apply(self.lora_b, self.group)
            local = self.base(x) + F.linear(F.linear(z.to(self.lora_a.dtype), self.lora_a), b).to(x.dtype) * self.scale
            output = _Reduce.apply(local, self.group)
        return output if self.bias is None else output + self.bias

    @torch.no_grad()
    def full_adapter_weights(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Gather logical adapters on every TP rank.

        This is a tensor conversion primitive, not a replacement for the
        trainer's distributed checkpoint/optimizer protocol.
        """
        local = self.lora_b if self.layout == "column" else self.lora_a
        parts = [torch.empty_like(local) for _ in range(dist.get_world_size(self.group))]
        dist.all_gather(parts, local.contiguous(), group=self.group)
        if self.layout == "column":
            return self.lora_a.detach().clone(), torch.cat(parts, dim=0)
        return torch.cat(parts, dim=1), self.lora_b.detach().clone()

    @torch.no_grad()
    def load_adapter_weights(self, a: torch.Tensor, b: torch.Tensor) -> None:
        """Load complete logical adapter tensors into the current TP shards."""
        size, rank = dist.get_world_size(self.group), dist.get_rank(self.group)
        self.lora_a.copy_(a if self.layout == "column" else a.chunk(size, dim=1)[rank])
        self.lora_b.copy_(b.chunk(size, dim=0)[rank] if self.layout == "column" else b)
