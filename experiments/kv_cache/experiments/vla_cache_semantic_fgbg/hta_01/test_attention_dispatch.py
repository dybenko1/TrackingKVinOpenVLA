import numpy as np
import pytest
import torch
from types import MethodType

from attention_dispatch import pack_exact_prefixes, validate_schedule
from attention_dispatch import _exact_prefix_attention


def test_alternation_and_statistics_age():
    expected = [
        ("manual", -1, None),
        ("flash_attention_2", 0, 1),
        ("manual", 0, 2),
        ("flash_attention_2", 2, 1),
        ("manual", 2, 2),
        ("flash_attention_2", 4, 1),
    ]
    for d, (backend, source, age) in enumerate(expected):
        got = validate_schedule("hta_n2", d)
        assert (got["backend"], got["attention_stats_source_decision_zero_based"],
                got["attention_stats_age_decisions"]) == (backend, source, age)
    for d in range(6):
        assert validate_schedule("control", d)["backend"] == "manual"


def test_prefix_packing_encodes_absolute_visibility():
    q = torch.arange(3 * 2 * 4).reshape(3, 2, 4)
    k = torch.arange(8 * 1 * 4).reshape(8, 1, 4)
    v = k + 100
    qp, kp, vp, cuq, cuk, maxlen = pack_exact_prefixes(q, k, v, torch.tensor([1, 5, 7]))
    assert torch.equal(qp, q)
    assert cuq.tolist() == [0, 1, 2, 3]
    assert cuk.tolist() == [0, 2, 8, 16]
    assert maxlen == 8
    assert torch.equal(kp[:2], k[:2])
    assert torch.equal(kp[2:8], k[:6])
    assert torch.equal(kp[8:16], k)
    assert torch.equal(vp, kp + 100)


def test_prefix_packing_rejects_invalid_positions():
    q = torch.zeros(2, 1, 2)
    k = torch.zeros(4, 1, 2)
    with pytest.raises(ValueError):
        pack_exact_prefixes(q, k, k, torch.tensor([1, 1]))
    with pytest.raises(ValueError):
        pack_exact_prefixes(q, k, k, torch.tensor([1, 4]))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Jetson CUDA integration test")
def test_llama_layer_manual_vs_exact_prefix_fa2_sparse_positions():
    from transformers import LlamaConfig
    from transformers.cache_utils import DynamicCache
    from transformers.models.llama.modeling_llama import LlamaAttention
    device, dtype = "cuda", torch.bfloat16
    torch.manual_seed(11)
    cfg = LlamaConfig(hidden_size=64, intermediate_size=128, num_attention_heads=4,
                      num_key_value_heads=2, num_hidden_layers=1,
                      max_position_embeddings=64, attention_dropout=0.0)
    attn = LlamaAttention(cfg, layer_idx=0).to(device=device, dtype=dtype).eval()
    seed_k = torch.randn(1, 2, 8, 16, device=device, dtype=dtype)
    seed_v = torch.randn_like(seed_k)
    cache0 = DynamicCache()
    cache0.update(seed_k, seed_v, 0, {"cache_position": torch.arange(8, device=device)})
    hidden = torch.randn(1, 3, 64, device=device, dtype=dtype)
    positions = torch.tensor([1, 5, 7], device=device)
    position_ids = positions.view(1, -1)
    mask = torch.full((1, 1, 3, 8), torch.finfo(dtype).min, device=device)
    for row, pos in enumerate(positions.tolist()):
        mask[0, 0, row, :pos + 1] = 0
    manual_cache, fa_cache = __import__("copy").deepcopy(cache0), __import__("copy").deepcopy(cache0)
    manual, _, _ = attn(hidden, attention_mask=mask, position_ids=position_ids,
                        past_key_value=manual_cache, use_cache=True, cache_position=positions)
    fa = __import__("copy").deepcopy(attn)
    fa.forward = MethodType(_exact_prefix_attention, fa)
    accelerated, _, _ = fa(hidden, attention_mask=mask, position_ids=position_ids,
                           past_key_value=fa_cache, use_cache=True, cache_position=positions)
    torch.cuda.synchronize()
    assert float((manual - accelerated).abs().float().max()) <= 0.05
    assert all(torch.equal(a, b) for a, b in zip(manual_cache.key_cache, fa_cache.key_cache))
    assert all(torch.equal(a, b) for a, b in zip(manual_cache.value_cache, fa_cache.value_cache))
    assert fa._hta_fa2_kernel_calls == 3
