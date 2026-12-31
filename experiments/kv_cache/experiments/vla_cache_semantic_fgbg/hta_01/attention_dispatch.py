"""Decision-scoped exact-causal FlashAttention 2 for VLA-Cache.

The pinned VLA-Cache model can prune query rows while retaining their original
absolute cache positions. Rectangular FA2 causal alignment is therefore not
generally equivalent to its manual attention mask. The adapter groups only
consecutive absolute query positions. For a group `[a..b]`, the K/V sequence
is the prefix `[0..b]`; FA2's bottom-right causal alignment exposes keys
`[0..a]` to the first query and grows by one key per query. Discontiguous
query rows are split into separate calls. Unsupported layouts fail closed.
"""
from __future__ import annotations

from types import MethodType
from typing import Any


def pack_exact_prefixes(q, k_cache, v_cache, qpos):
    """Pack one query and its absolute causal prefix per varlen sequence."""
    import torch
    if q.ndim != 3 or k_cache.ndim != 3 or v_cache.shape != k_cache.shape:
        raise ValueError("expected q [Q,Hq,D] and matching K/V [K,Hkv,D]")
    positions = [int(x) for x in qpos.detach().cpu().tolist()]
    if len(positions) != q.shape[0] or any(p < 0 or p >= k_cache.shape[0] for p in positions):
        raise ValueError("query positions do not fit the K/V sequence")
    if len(set(positions)) != len(positions):
        raise ValueError("query positions must be unique")
    lengths = [p + 1 for p in positions]
    k = torch.cat([k_cache[:n] for n in lengths], dim=0).contiguous()
    v = torch.cat([v_cache[:n] for n in lengths], dim=0).contiguous()
    cu_q = torch.arange(q.shape[0] + 1, dtype=torch.int32, device=q.device)
    cu_k = torch.zeros(q.shape[0] + 1, dtype=torch.int32, device=q.device)
    cu_k[1:] = torch.tensor(lengths, dtype=torch.int32, device=q.device).cumsum(0)
    return q.contiguous(), k, v, cu_q, cu_k, max(lengths)


def _exact_prefix_attention(self, hidden_states, attention_mask=None, position_ids=None,
                            past_key_value=None, output_attentions=False, use_cache=False,
                            cache_position=None, **kwargs):
    import torch
    from flash_attn import flash_attn_func
    from transformers.models.llama.modeling_llama import apply_rotary_pos_emb

    if output_attentions:
        raise RuntimeError("HTA FA2 dispatch must not request attention weights")
    if hidden_states.ndim != 3 or hidden_states.shape[0] != 1:
        raise RuntimeError("HTA FA2 supports only batch-size-one decoder calls")
    if getattr(self.config, "pretraining_tp", 1) != 1:
        raise RuntimeError("HTA FA2 does not support tensor-parallel projection slicing")
    if self.training or float(getattr(self, "attention_dropout", 0.0)) != 0.0:
        raise RuntimeError("HTA FA2 requires evaluation mode and zero attention dropout")

    bsz, q_len, _ = hidden_states.shape
    if cache_position is None or position_ids is None:
        raise RuntimeError("absolute cache_position and position_ids are required")
    qpos = cache_position.reshape(-1).to(dtype=torch.long)
    if qpos.numel() != q_len or torch.unique(qpos).numel() != q_len:
        raise RuntimeError("query rows do not map one-to-one to unique absolute cache positions")
    if q_len > 1 and not bool(torch.all(qpos[1:] > qpos[:-1])):
        raise RuntimeError("query positions must be strictly increasing")
    if not torch.equal(position_ids.reshape(-1).to(dtype=torch.long), qpos):
        raise RuntimeError("RoPE position_ids differ from absolute cache positions")

    query_states = self.q_proj(hidden_states).view(bsz, q_len, self.num_heads, self.head_dim).transpose(1, 2)
    key_states = self.k_proj(hidden_states).view(bsz, q_len, self.num_key_value_heads, self.head_dim).transpose(1, 2)
    value_states = self.v_proj(hidden_states).view(bsz, q_len, self.num_key_value_heads, self.head_dim).transpose(1, 2)
    cos, sin = self.rotary_emb(value_states, position_ids)
    query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin)

    past_key_value = getattr(self, "past_key_value", past_key_value)
    if past_key_value is not None:
        key_states, value_states = past_key_value.update(
            key_states, value_states, self.layer_idx,
            {"sin": sin, "cos": cos, "cache_position": cache_position},
        )
    elif qpos.numel() and int(qpos.max()) + 1 != q_len:
        raise RuntimeError("sparse queries without an incoming cache cannot form absolute K/V prefixes")

    key_len = key_states.shape[-2]
    if int(qpos.max()) >= key_len or int(qpos.min()) < 0:
        raise RuntimeError(f"absolute query position outside updated KV cache length {key_len}")
    # VLA-Cache currently uses unpadded, single-example batches. Explicitly
    # reject a nontrivial padding mask instead of silently changing visibility.
    if attention_mask is not None:
        if attention_mask.ndim == 2 and not bool(torch.all(attention_mask != 0)):
            raise RuntimeError("padded FA2 batches are unsupported")
        if attention_mask.ndim not in (2, 4):
            raise RuntimeError(f"unsupported attention-mask rank {attention_mask.ndim}")
        if attention_mask.ndim == 4:
            # The exact causal prefix below handles causal masking. The only
            # accepted 4D mask is a causal mask with no additional exclusions.
            row = attention_mask[0, 0]
            for qi, p in enumerate(qpos.tolist()):
                if row.shape[0] == q_len and row.shape[1] >= key_len:
                    allowed = row[qi, :key_len] > torch.finfo(row.dtype).min / 2
                    expected = torch.arange(key_len, device=row.device) <= int(p)
                    if not torch.equal(allowed, expected):
                        raise RuntimeError("4D attention mask contains noncausal exclusions")

    if query_states.dtype not in (torch.float16, torch.bfloat16):
        raise RuntimeError(f"FA2 requires fp16/bf16 QKV, got {query_states.dtype}")
    # Group contiguous absolute query runs. A right-aligned FA2 causal mask is
    # exact for each run because its K prefix ends at the run's final position.
    q = query_states[0].transpose(0, 1).contiguous()  # [q, Hq, D]
    k_cache = key_states[0].transpose(0, 1).contiguous()  # [K, Hkv, D]
    v_cache = value_states[0].transpose(0, 1).contiguous()
    out = torch.empty_like(q)
    start = 0
    while start < q_len:
        stop = start + 1
        while stop < q_len and int(qpos[stop]) == int(qpos[stop - 1]) + 1:
            stop += 1
        last_position = int(qpos[stop - 1])
        q_run = q[start:stop].unsqueeze(0).contiguous()
        k_run = k_cache[:last_position + 1].unsqueeze(0).contiguous()
        v_run = v_cache[:last_position + 1].unsqueeze(0).contiguous()
        out[start:stop] = flash_attn_func(
            q_run, k_run, v_run, dropout_p=0.0,
            softmax_scale=None, causal=True,
        )[0]
        self._hta_fa2_kernel_calls = getattr(self, "_hta_fa2_kernel_calls", 0) + 1
        start = stop
    out = out.reshape(1, q_len, self.hidden_size).contiguous()
    return self.o_proj(out), None, past_key_value


class DecisionAttentionDispatch:
    """Temporarily install exact FA2 wrappers on all Llama attention modules."""

    def __init__(self, language_model):
        self.language_model = language_model
        self.modules: list[Any] = []
        self.originals: list[Any] = []
        self.active = False
        self.total_kernel_calls = 0

    def enable_fa2(self) -> None:
        if self.active:
            raise RuntimeError("FA2 dispatch already enabled")
        layers = getattr(self.language_model, "layers", None)
        if layers is None:
            layers = getattr(getattr(self.language_model, "model", None), "layers", None)
        if layers is None:
            raise RuntimeError("could not locate Llama decoder layers")
        modules = [layer.self_attn for layer in layers]
        if len(modules) != 32:
            raise RuntimeError(f"expected 32 attention modules, found {len(modules)}")
        for module in modules:
            module._hta_fa2_kernel_calls = 0
            self.modules.append(module)
            self.originals.append(module.forward)
            module.forward = MethodType(_exact_prefix_attention, module)
        self.active = True

    def disable_fa2(self) -> None:
        if not self.active:
            return
        self.total_kernel_calls += sum(int(getattr(module, "_hta_fa2_kernel_calls", 0)) for module in self.modules)
        for module, original in zip(self.modules, self.originals):
            module.forward = original
            module._hta_fa2_kernel_calls = 0
        self.modules.clear()
        self.originals.clear()
        self.active = False

    def kernel_calls(self) -> int:
        return self.total_kernel_calls + sum(int(getattr(module, "_hta_fa2_kernel_calls", 0)) for module in self.modules)


def validate_schedule(mode: str, decision: int) -> dict[str, Any]:
    if mode not in {"control", "hta_n2"} or decision < 0:
        raise ValueError("mode must be control/hta_n2 and decision must be zero-based nonnegative")
    backend = "manual" if mode == "control" or decision % 2 == 0 else "flash_attention_2"
    # The current decision always selects from incoming statistics. A manual
    # call's freshly produced R_t is only available on the next decision.
    if decision == 0:
        source = -1  # initialized/no prior attention map
    elif mode == "control":
        source = decision - 1
    elif decision % 2:
        source = decision - 1
    else:
        source = decision - 2
    return {"backend": backend, "decision_zero_based": decision,
            "decision_one_based": decision + 1,
            "attention_stats_source_decision_zero_based": source,
            "attention_stats_age_decisions": None if source < 0 else decision - source}
