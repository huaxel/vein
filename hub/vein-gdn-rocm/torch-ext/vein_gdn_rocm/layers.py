"""Layer-level entry points for `kernels`' transformers layer mapping.

The host contract follows transformers 5.27's Qwen3_5GatedDeltaNet
(transformers is Apache-2.0) and the op/layer packaging pattern follows
marcsun13/ggml-gated-delta-net (MIT). The gated delta rule, q/k L2 norm,
delta gates, single-token cached causal conv update, and gated RMSNorm run
on our ROCm ops; projections and prefill conv/cache stay on the model path.
"""

import torch
import torch.nn as nn

from ._ops import ops


def _gated_delta_rule(query, key, value, g, beta, initial_state, output_final_state,
                      use_qk_l2norm_in_kernel=False):
    """`fused_recurrent_gated_delta_rule`'s contract on our ROCm op."""
    if use_qk_l2norm_in_kernel:
        query, key = ops.l2_norm(query, 1e-6), ops.l2_norm(key, 1e-6)
    if initial_state is None:
        n_seqs, _, n_heads, head_dim = value.shape
        initial_state = value.new_zeros((n_seqs, n_heads, head_dim, head_dim))
    n_seqs, n_tokens, n_heads, head_dim = value.shape
    dst = ops.gated_delta_net(query, key, value, g, beta, initial_state)
    n_out = n_seqs * n_tokens * n_heads * head_dim
    out = dst[:n_out].view(n_seqs, n_tokens, n_heads, head_dim)
    state = dst[n_out:].view(n_seqs, n_heads, head_dim, head_dim)
    return out, (state if output_final_state else None)


class Qwen3_5GatedDeltaNet(nn.Module):
    # Inference-only: the custom ops have no backward; `kernels` falls back to the
    # original forward for training/compile modes.
    has_backward = False
    can_torch_compile = False

    def forward(self, hidden_states, cache=None, attention_mask=None, **kwargs):
        from transformers.models.qwen3_5.modeling_qwen3_5 import (
            apply_mask_to_padding_states,
            causal_conv1d_forward,
            torch_chunk_gated_delta_rule,
            torch_recurrent_gated_delta_rule,
        )

        hidden_states = apply_mask_to_padding_states(hidden_states, attention_mask)
        batch_size, seq_len, _ = hidden_states.shape
        dtype = hidden_states.dtype
        if cache is not None:
            recurrent_state = cache.get_recurrent_state(self.layer_idx, state_idx=0)
            conv_state = cache.get_conv_state(self.layer_idx, state_idx=0)
            intermediate = min(cache.get_recurrent_states_to_keep(self.layer_idx), seq_len)
        else:
            recurrent_state = None
            conv_state = None
            intermediate = 0

        mixed_qkv = self.in_proj_qkv(hidden_states)
        mixed_qkv = mixed_qkv.transpose(1, 2)
        z = self.in_proj_z(hidden_states).reshape(batch_size, seq_len, -1, self.head_v_dim)
        b = self.in_proj_b(hidden_states)
        a = self.in_proj_a(hidden_states)

        if (
            conv_state is not None
            and seq_len == 1
            and conv_state.is_contiguous()
            and self.activation in ("silu", "swish", None)
            and not cache.is_recording_past(self.layer_idx)
        ):
            cache.increase_count(self.layer_idx, 0)
            weight = self.conv1d.weight.squeeze(1)
            bias = self.conv1d.bias
            can_fuse = (
                intermediate == 0
                and self.activation in ("silu", "swish")
                and self.head_k_dim == 128
                and self.head_v_dim == 128
                and self.num_v_heads >= self.num_k_heads
                and self.num_v_heads % self.num_k_heads == 0
                and self.num_v_heads // self.num_k_heads <= 6
                and conv_state.dtype == mixed_qkv.dtype == weight.dtype
                and (bias is None or bias.dtype == conv_state.dtype)
            )
            if can_fuse:
                mixed_qkv = ops.causal_conv_update_qk_l2_norm(
                    conv_state,
                    mixed_qkv,
                    weight,
                    bias,
                    self.num_k_heads,
                    self.num_v_heads,
                    1e-6,
                    True,
                )
                fused_decode = True
            else:
                mixed_qkv = ops.causal_conv_update(
                    conv_state,
                    mixed_qkv,
                    weight,
                    bias,
                    self.activation in ("silu", "swish"),
                ).to(dtype)
                fused_decode = False
        else:
            mixed_qkv = causal_conv1d_forward(
                self.conv1d,
                mixed_qkv,
                cache,
                self.layer_idx,
                activation=self.activation,
                **kwargs,
            )
            fused_decode = False

        mixed_qkv = mixed_qkv.transpose(1, 2)
        query, key, value = torch.split(
            mixed_qkv, [self.key_dim, self.key_dim, self.value_dim], dim=-1
        )
        query = query.reshape(batch_size, seq_len, -1, self.head_k_dim)
        key = key.reshape(batch_size, seq_len, -1, self.head_k_dim)
        value = value.reshape(batch_size, seq_len, -1, self.head_v_dim)

        beta, g = ops.delta_gates(b, a, self.A_log, self.dt_bias)

        if self.num_v_heads // self.num_k_heads > 1:
            query = query.repeat_interleave(self.num_v_heads // self.num_k_heads, dim=2)
            key = key.repeat_interleave(self.num_v_heads // self.num_k_heads, dim=2)

        if kwargs.get("cu_seq_lens_q") is not None:
            raise NotImplementedError("packed sequences are not supported by this kernel")

        if intermediate == 0:
            core_attn_out, last_recurrent_state = _gated_delta_rule(
                query,
                key,
                value,
                g=g,
                beta=beta,
                initial_state=recurrent_state,
                output_final_state=cache is not None,
                use_qk_l2norm_in_kernel=not fused_decode,
            )
        else:
            # Keep transformers' chunked route for rollback/intermediate states.
            eff = seq_len - intermediate
            cq, sq = torch.tensor_split(query, [eff], dim=1)
            ck, sk = torch.tensor_split(key, [eff], dim=1)
            cv, sv = torch.tensor_split(value, [eff], dim=1)
            cb, sb = torch.tensor_split(beta, [eff], dim=1)
            cg, sg = torch.tensor_split(g, [eff], dim=1)
            chunked_out, last_recurrent_state = torch_chunk_gated_delta_rule(
                cq, ck, cv, g=cg, beta=cb, initial_state=recurrent_state,
                output_final_state=cache is not None, use_qk_l2norm_in_kernel=True, **kwargs,
            )
            outputs = [chunked_out]
            states = []
            if eff > 0:
                states.append(last_recurrent_state)
            for i in range(intermediate):
                local_out, last_recurrent_state = torch_recurrent_gated_delta_rule(
                    sq[:, i : i + 1], sk[:, i : i + 1], sv[:, i : i + 1],
                    g=sg[:, i : i + 1], beta=sb[:, i : i + 1],
                    initial_state=last_recurrent_state, output_final_state=True,
                    use_qk_l2norm_in_kernel=True, **kwargs,
                )
                outputs.append(local_out)
                states.append(last_recurrent_state)
            core_attn_out = torch.cat(outputs, dim=1)
            last_recurrent_state = states if states else last_recurrent_state

        if cache is not None:
            cache.update_recurrent_state(last_recurrent_state, self.layer_idx)

        core_attn_out = core_attn_out.reshape(-1, self.head_v_dim)
        z = z.reshape(-1, self.head_v_dim)
        core_attn_out = ops.rms_norm_gate(
            core_attn_out, self.norm.weight, z, self.norm.variance_epsilon
        ).to(dtype)
        core_attn_out = core_attn_out.reshape(batch_size, seq_len, -1)
        return self.out_proj(core_attn_out)
