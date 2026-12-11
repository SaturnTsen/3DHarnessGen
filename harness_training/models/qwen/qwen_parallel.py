"""Qwen3.5 model-parallel training with explicit TP/CP modules.

Dense decoder projections and the output head are TP-sharded. Projection outputs,
embeddings, vision and norms are replicated within TP; sequence activations are
CP-sharded. The vocabulary is gathered only for each bounded loss chunk.
"""
from functools import partial
from copy import deepcopy
import json
from safetensors import safe_open

import torch
import torch.distributed as dist
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint, set_checkpoint_early_stop
from peft import PeftModel
from peft.tuners.lora.layer import LoraLayer
from bitsandbytes.nn import Linear4bit, Params4bit
from bitsandbytes.functional import dequantize_4bit
from transformers.models.qwen3_5.modeling_qwen3_5 import apply_rotary_pos_emb, repeat_kv

from harness_training.distributed.tensor_parallel import (
    TensorParallelLoRALinear, _Copy, _Gather, _Reduce, _Scatter,
)
from harness_training.distributed.context_parallel import ContextParallelGatedDeltaNet
from harness_training.distributed.attention import causal_context_attention
from harness_training.distributed.topology import partition_context


class FrozenTPLinear(nn.Module):
    def __init__(self, weight, bias, *, group, layout, quantization, compute_dtype):
        super().__init__()
        self.group, self.layout = group, layout
        axis = 0 if layout == 'column' else 1
        size, rank = dist.get_world_size(group), dist.get_rank(group)
        if weight.shape[axis] % size:
            raise ValueError('Linear dimension is not divisible by TP size')
        local = weight.detach().chunk(size, axis)[rank].contiguous()
        if quantization is not None:
            self.base = Linear4bit(local.shape[1], local.shape[0], bias=False,
                                  compute_dtype=compute_dtype,
                                  quant_type=quantization.bnb_4bit_quant_type,
                                  compress_statistics=quantization.bnb_4bit_use_double_quant,
                                  quant_storage=getattr(torch, quantization.bnb_4bit_quant_storage))
            self.base.weight = Params4bit(local, requires_grad=False,
                                         quant_type=quantization.bnb_4bit_quant_type,
                                         compress_statistics=quantization.bnb_4bit_use_double_quant,
                                         quant_storage=getattr(torch, quantization.bnb_4bit_quant_storage)).to(weight.device)
        else:
            self.base = nn.Linear(local.shape[1], local.shape[0], bias=False,
                                  device='meta', dtype=local.dtype)
            self.base.weight = nn.Parameter(local.clone(), requires_grad=False)
        self.bias = nn.Parameter(bias.detach().clone(), requires_grad=False) if bias is not None else None

    def forward(self, x):
        if self.layout == 'column':
            y = _Gather.apply(self.base(_Copy.apply(x, self.group)), self.group)
        else:
            y = _Reduce.apply(self.base(_Scatter.apply(x, self.group)), self.group)
        return y if self.bias is None else y + self.bias


class CheckpointMatrices:
    """Stream original BF16 matrices individually; avoid requantizing NF4 values."""
    def __init__(self, path):
        self.path = path
        index = path / 'model.safetensors.index.json'
        self.files = json.loads(index.read_text())['weight_map'] if index.is_file() else None

    def read(self, name, device):
        filename = self.files[name] if self.files is not None else 'model.safetensors'
        with safe_open(self.path / filename, framework='pt', device='cpu') as source:
            return source.get_tensor(name).to(device)


def shard_projections(parent, group, quantization, adapter_name, compute_dtype,
                      checkpoint=None, prefix='model.language_model.layers'):
    """Replace concrete linear modules, without changing their class methods."""
    columns = {'q_proj', 'k_proj', 'v_proj', 'gate_proj', 'up_proj',
               'in_proj_qkv', 'in_proj_z', 'in_proj_a', 'in_proj_b'}
    rows = {'o_proj', 'down_proj', 'out_proj'}
    count = 0
    for name, child in list(parent.named_children()):
        if isinstance(child, (nn.Linear, LoraLayer)):
            if name not in columns | rows:
                raise ValueError(f'No TP layout specified for decoder projection {name}')
            layout = 'column' if name in columns else 'row'
            base = child.get_base_layer() if isinstance(child, LoraLayer) else child
            if checkpoint is not None:
                weight = checkpoint.read(f'{prefix}.{name}.weight', base.weight.device)
            else:
                weight = dequantize_4bit(base.weight.data, base.weight.quant_state) if isinstance(base, Linear4bit) else base.weight.detach()
            if isinstance(child, LoraLayer):
                replacement = TensorParallelLoRALinear(
                    weight, base.bias, child.lora_A[adapter_name].weight,
                    child.lora_B[adapter_name].weight, group=group, layout=layout,
                    scale=child.scaling[adapter_name],
                    dropout=0.0 if isinstance(child.lora_dropout[adapter_name], nn.Identity) else child.lora_dropout[adapter_name].p,
                    quantize=quantization is not None, compute_dtype=compute_dtype,
                    quant_storage=getattr(torch, quantization.bnb_4bit_quant_storage) if quantization else compute_dtype,
                    double_quant=quantization.bnb_4bit_use_double_quant if quantization else False,
                )
            else:
                replacement = FrozenTPLinear(weight, base.bias, group=group, layout=layout,
                                             quantization=quantization, compute_dtype=compute_dtype)
            parent.add_module(name, replacement)
            count += 1
        else:
            count += shard_projections(child, group, quantization, adapter_name, compute_dtype,
                                       checkpoint, f'{prefix}.{name}')
    return count


class CPDecoderLayer(nn.Module):
    def __init__(self, source, group):
        super().__init__()
        self.source, self.group = source, group

    def forward(self, x, positions, cp_context):
        with set_checkpoint_early_stop(False):
            residual = x
            z = self.source.input_layernorm(x)
            if self.source.block_type == 'linear_attention':
                # Explicitly reuse the functional forward on its Qwen base
                # interface. The source module and global classes are unchanged.
                z = ContextParallelGatedDeltaNet.forward(
                    self.source.linear_attn, z, cp_context=cp_context)
            else:
                a = self.source.self_attn
                shape = z.shape[:-1]
                q, gate = a.q_proj(z).view(*shape, -1, a.head_dim * 2).chunk(2, dim=-1)
                q = a.q_norm(q.reshape(*shape, -1, a.head_dim)).transpose(1, 2)
                k = a.k_norm(a.k_proj(z).view(*shape, -1, a.head_dim)).transpose(1, 2)
                v = a.v_proj(z).view(*shape, -1, a.head_dim).transpose(1, 2)
                q, k = apply_rotary_pos_emb(q, k, *positions)
                k, v = repeat_kv(k, a.num_key_value_groups), repeat_kv(v, a.num_key_value_groups)
                mixed = causal_context_attention(q, k, v, group=self.group, scale=a.scaling)
                mixed = mixed.transpose(1, 2).reshape(*shape, -1).contiguous()
                z = a.o_proj(mixed * gate.reshape(*shape, -1).sigmoid())
            x = residual + z
            return x + self.source.mlp(self.source.post_attention_layernorm(x))


class ParallelQwenModel(nn.Module):
    def __init__(self, model, topology, options, quantization, adapter_name, checkpoint_path=None):
        super().__init__()
        self.root = model.get_base_model() if isinstance(model, PeftModel) else model
        self.adapter_config = deepcopy(model.peft_config[adapter_name]) if isinstance(model, PeftModel) else None
        self.topology, self.options = topology, options
        language = self.root.model.language_model
        if self.root.config.text_config.attention_dropout != 0:
            raise ValueError('This CP FlashAttention path requires attention_dropout=0')
        self.projection_count = shard_projections(
            language.layers, topology.tensor_group, quantization, adapter_name,
            getattr(torch, options.activation_dtype),
            CheckpointMatrices(checkpoint_path) if checkpoint_path is not None else None)
        # LM head remains FP32/frozen; its vocabulary rows are TP-sharded.
        head = self.root.lm_head
        self.root.lm_head = FrozenTPLinear(head.weight.detach().float(), head.bias,
                                         group=topology.tensor_group, layout='column',
                                         quantization=None, compute_dtype=torch.bfloat16)
        self.layers = nn.ModuleList(CPDecoderLayer(layer, topology.context_group) for layer in language.layers)
        self.has_linear_attention = any(layer.source.block_type == 'linear_attention' for layer in self.layers)

    def _group(self, hidden, *, start, stop, positions, cp_context):
        with set_checkpoint_early_stop(False):
            for layer in self.layers[start:stop]:
                hidden = checkpoint(layer, hidden, positions, cp_context, use_reentrant=False)
        return hidden

    def forward(self, batch):
        source = self.root.model
        # Frozen embedding/vision work happens before sequence slicing so M-RoPE
        # and image placement use the complete, ordered image grids.
        with torch.no_grad():
            hidden = source.get_input_embeddings()(batch['input_ids'])
            if 'pixel_values' in batch:
                features = source.get_image_features(batch['pixel_values'], batch['image_grid_thw'], return_dict=True)
                images = torch.cat(features.pooler_output).to(hidden.device, hidden.dtype)
                mask, _ = source.get_placeholder_mask(batch['input_ids'], hidden, image_features=images)
                hidden = hidden.masked_scatter(mask, images)
            positions = source.compute_3d_position_ids(
                input_ids=batch['input_ids'], inputs_embeds=hidden,
                image_grid_thw=batch.get('image_grid_thw'),
                attention_mask=batch['attention_mask'], mm_token_type_ids=batch.get('mm_token_type_ids'))
            if positions is None:
                positions = torch.arange(hidden.shape[1], device=hidden.device).view(1, 1, -1).expand(3, 1, -1)
            if positions.shape[0] == 4:
                positions = positions[1:]
            part = partition_context(hidden, positions, batch['labels'], group=self.topology.context_group,
                                     ignore_index=-100)
            local = part.hidden.detach().clone()
            local_positions, shifted_labels, padded_length = part.position_ids, part.shifted_labels, part.padded_length
            del part
        local.requires_grad_(self.training and torch.is_grad_enabled())
        del hidden
        cp_context = None
        if self.has_linear_attention:
            from fla.ops.cp import build_cp_context

            boundaries = torch.tensor([0, padded_length], dtype=torch.long)
            cp_context = build_cp_context(boundaries.to(local.device), self.topology.context_group,
                                          conv1d_kernel_size=self.root.config.text_config.linear_conv_kernel_dim,
                                          cu_seqlens_cpu=boundaries, layout='contiguous')
        positions = self.root.model.language_model.rotary_emb(local, local_positions)
        size = self.options.checkpoint_group_size
        if size is None:
            raise ValueError('Model-parallel training requires grouped activation checkpointing')
        with set_checkpoint_early_stop(False):
            for start in range(0, len(self.layers), size):
                group = partial(self._group, start=start, stop=min(start + size, len(self.layers)),
                                positions=positions, cp_context=cp_context)
                local = checkpoint(group, local, use_reentrant=False)
        return self.root.model.language_model.norm(local), shifted_labels

    def _loss_chunk(self, hidden, labels):
        logits = self.root.lm_head(hidden).float()
        loss = F.cross_entropy(logits, labels, ignore_index=-100, reduction='sum')
        with torch.no_grad():
            log_probs = F.log_softmax(logits, dim=-1)
            entropy = (-(log_probs.exp() * log_probs).sum(-1) * (labels != -100)).sum()
        return loss, entropy

    def loss(self, hidden, shifted_labels):
        labels = shifted_labels.reshape(-1)
        selected = (labels != -100).nonzero(as_tuple=True)[0]
        local_count = selected.numel()
        count = labels.new_tensor(local_count)
        dist.all_reduce(count, group=self.topology.context_group)
        if count == 0:
            raise ValueError('No supervised tokens in this sample')
        if local_count == 0:
            selected = torch.zeros(1, dtype=torch.long, device=hidden.device)
        h = hidden.reshape(-1, hidden.shape[-1])[selected]
        targets = labels[selected]
        loss = hidden.new_zeros((), dtype=torch.float32)
        entropy = loss.detach().clone()
        with set_checkpoint_early_stop(False):
            for start in range(0, len(selected), self.options.loss_chunk_size):
                stop = start + self.options.loss_chunk_size
                part, uncertainty = checkpoint(self._loss_chunk, h[start:stop], targets[start:stop], use_reentrant=False)
                loss, entropy = loss + part, entropy + uncertainty
        return loss / count, local_count, int(count), entropy / count

    def synchronize_gradients(self):
        for parameter in self.parameters():
            if parameter.requires_grad:
                if parameter.grad is None:
                    raise RuntimeError('A trainable parameter has no gradient')
                dist.all_reduce(parameter.grad, group=self.topology.context_group)

    @torch.no_grad()
    def clip_grad_norm(self, maximum):
        """CP gradients are summed; count TP-replicated adapter factors once."""
        device = next(self.parameters()).device
        squared = torch.zeros((), device=device, dtype=torch.float64)
        finite = torch.ones((), device=device, dtype=torch.int64)
        parameters = []
        for module in self.modules():
            if not isinstance(module, TensorParallelLoRALinear):
                continue
            for name in ('lora_a', 'lora_b'):
                p = getattr(module, name)
                if p.dtype != torch.float32 or p.grad is None or p.grad.dtype != torch.float32:
                    raise ValueError('Model-parallel adapters and their gradients must be FP32')
                finite = torch.minimum(finite, torch.isfinite(p.grad).all().to(torch.int64))
                replicated = (module.layout == 'column' and name == 'lora_a') or (module.layout == 'row' and name == 'lora_b')
                squared += p.grad.double().square().sum() / (dist.get_world_size(self.topology.tensor_group) if replicated else 1)
                parameters.append(p)
        dist.all_reduce(finite, op=dist.ReduceOp.MIN)
        dist.all_reduce(squared, group=self.topology.tensor_group)
        if not finite or not torch.isfinite(squared):
            raise FloatingPointError('Non-finite model-parallel gradients')
        norm = squared.sqrt()
        if maximum > 0:
            factor = (maximum / (norm + 1e-6)).clamp(max=1).float()
            for p in parameters:
                p.grad.mul_(factor)
        return norm

    @torch.no_grad()
    def save_adapter(self, path):
        """All TP ranks gather portable PEFT tensors; only rank zero writes."""
        from safetensors.torch import save_file

        weights = {}
        for name, module in self.root.model.language_model.named_modules():
            if isinstance(module, TensorParallelLoRALinear):
                a, b = module.full_adapter_weights()
                if dist.get_rank() == 0:
                    prefix = f'base_model.model.model.language_model.{name}'
                    weights[prefix + '.lora_A.weight'] = a.cpu()
                    weights[prefix + '.lora_B.weight'] = b.cpu()
        if dist.get_rank() == 0:
            path.mkdir(parents=True, exist_ok=True)
            save_file(weights, path / 'adapter_model.safetensors')
            self.adapter_config.inference_mode = True
            self.adapter_config.save_pretrained(path)

    @torch.no_grad()
    def load_adapter(self, path):
        from safetensors.torch import load_file

        weights = load_file(path / 'adapter_model.safetensors')
        expected = set()
        for name, module in self.root.model.language_model.named_modules():
            if isinstance(module, TensorParallelLoRALinear):
                prefix = f'base_model.model.model.language_model.{name}'
                keys = [prefix + '.lora_A.weight', prefix + '.lora_B.weight']
                expected.update(keys)
                module.load_adapter_weights(*(weights[key].to(module.lora_a.device) for key in keys))
        if set(weights) != expected:
            raise ValueError('Checkpoint adapter tensors do not match model-parallel projections')
