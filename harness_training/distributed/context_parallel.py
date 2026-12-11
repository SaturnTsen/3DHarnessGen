"""Qwen gated delta attention using FLA's native context-parallel kernels.

Both the causal convolution and recurrent state use the same contiguous CP
partition. No complete sequence is gathered to run the recurrent layer.
"""

import torch
from torch.nn import functional as F
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5GatedDeltaNet


class ContextParallelGatedDeltaNet(Qwen3_5GatedDeltaNet):
    def forward(self, hidden_states, cache_params=None, attention_mask=None, *, cp_context, **kwargs):
        from fla.modules.causal_conv1d.cp import causal_conv1d_cp
        from fla.ops.gated_delta_rule import chunk_gated_delta_rule

        if cache_params is not None:
            raise ValueError("Context-parallel training does not use a decoding cache")
        if hidden_states.shape[0] != 1:
            raise ValueError("Context-parallel gated delta attention requires microbatch size one")
        if attention_mask is not None and not bool(attention_mask.all()):
            raise ValueError("Represent padded CP sequence boundaries in cp_context, not an attention mask")
        batch, length, _ = hidden_states.shape
        mixed = causal_conv1d_cp(
            self.in_proj_qkv(hidden_states), self.conv1d.weight.squeeze(1), self.conv1d.bias,
            activation=self.activation, cp_context=cp_context,
        )
        q, k, v = mixed.split((self.key_dim, self.key_dim, self.value_dim), dim=-1)
        q = q.reshape(batch, length, self.num_k_heads, self.head_k_dim)
        k = k.reshape(batch, length, self.num_k_heads, self.head_k_dim)
        v = v.reshape(batch, length, self.num_v_heads, self.head_v_dim)
        g = -self.A_log.float().exp() * F.softplus(self.in_proj_a(hidden_states).float() + self.dt_bias)
        beta = self.in_proj_b(hidden_states).sigmoid()
        output, _ = chunk_gated_delta_rule(
            q, k, v, g, beta, use_qk_l2norm_in_kernel=True, cp_context=cp_context,
        )
        z = self.in_proj_z(hidden_states).reshape(-1, self.head_v_dim)
        output = self.norm(output.reshape(-1, self.head_v_dim), z)
        return self.out_proj(output.reshape(batch, length, self.value_dim))
