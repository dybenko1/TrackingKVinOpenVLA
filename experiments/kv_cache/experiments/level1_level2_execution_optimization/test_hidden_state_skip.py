"""CPU-only invariant tests for rectangular attention and nested pruning."""
import numpy as np
import torch

from experiments.kv_cache.experiments.level1_level2_execution_optimization.hidden_state_skip import (
    active_attention_relevance,
    NestedHiddenStateSchedule,
    make_rectangular_causal_mask,
)


def test_rectangular_mask_uses_absolute_query_positions():
    active = torch.tensor([0, 2, 5])
    mask = make_rectangular_causal_mask(None, active, 6, dtype=torch.float32, device=torch.device("cpu"))
    allowed = mask[0, 0] == 0
    expected = torch.tensor([
        [True, False, False, False, False, False],
        [True, True, True, False, False, False],
        [True, True, True, True, True, True],
    ])
    assert torch.equal(allowed, expected)


def test_rectangular_mask_respects_integer_key_padding_mask():
    active = torch.tensor([0, 2, 4])
    padding = torch.tensor([[1, 1, 0, 1, 1]], dtype=torch.long)
    mask = make_rectangular_causal_mask(padding, active, 5, dtype=torch.float32, device=torch.device("cpu"))
    allowed = mask[0, 0] == 0
    expected = torch.tensor([
        [True, False, False, False, False],
        [True, True, False, False, False],
        [True, True, False, True, True],
    ])
    assert torch.equal(allowed, expected)


def test_active_attention_relevance_maps_original_language_and_visual_positions():
    torch.manual_seed(13)
    full_length = 260
    active = torch.tensor([0, 1, 2, 257, 258, 259])
    q = torch.randn(1, 2, active.numel(), 4)
    k = torch.randn(1, 1, full_length, 4)
    keep = torch.ones(1, full_length, dtype=torch.long)
    keep[:, 9] = 0
    class Attention:
        scaling = 0.5
    got, row_error = active_attention_relevance(Attention(), q, k, keep, active, full_length)
    lang_q = q[:, :, 3:, :].float()
    logits = torch.matmul(lang_q, k.float().transpose(-1, -2)) * 0.5
    query_abs = torch.tensor([257, 258, 259])
    key_abs = torch.arange(full_length)
    allowed = (key_abs[None, :] <= query_abs[:, None]) & keep[0].bool()[None, :]
    probs = torch.softmax(logits.masked_fill(~allowed[None, None], torch.finfo(logits.dtype).min), dim=-1)
    expected = probs[..., 1:257].mean(dim=(0, 1, 2)).numpy()
    assert np.allclose(got, expected, atol=1e-7, rtol=1e-6)
    assert row_error < 1e-6


def test_rectangular_sdpa_matches_explicit_attention_reference():
    torch.manual_seed(4)
    q = torch.randn(1, 2, 3, 4)
    k = torch.randn(1, 2, 6, 4)
    v = torch.randn(1, 2, 6, 4)
    active = torch.tensor([0, 2, 5])
    mask = make_rectangular_causal_mask(None, active, 6, dtype=q.dtype, device=q.device)
    sdpa = torch.nn.functional.scaled_dot_product_attention(q, k, v, attn_mask=mask, is_causal=False)
    logits = q @ k.transpose(-1, -2) / (q.shape[-1] ** 0.5)
    explicit = torch.softmax(logits + mask, dim=-1) @ v
    assert torch.allclose(sdpa, explicit, atol=1e-6, rtol=1e-6)


def test_full_square_mask_preserves_input_restrictions_and_slices_queries():
    active = torch.tensor([0, 3])
    full = torch.zeros(1, 1, 4, 4)
    full[:, :, :, 1] = -torch.inf  # an arbitrary key exclusion to preserve
    out = make_rectangular_causal_mask(full, active, 4, dtype=torch.float32, device=torch.device("cpu"))
    allowed = out[0, 0] == 0
    assert allowed.shape == (2, 4)
    assert not allowed[:, 1].any()
    assert torch.equal(allowed[0], torch.tensor([True, False, False, False]))
    assert torch.equal(allowed[1], torch.tensor([True, False, True, True]))


def test_progressive_removal_is_nested_and_never_removes_mandatory_rows():
    full_length = 300
    eligible = torch.zeros(256, dtype=torch.bool).numpy()
    eligible[[1, 3, 5, 7, 9, 11, 13, 15]] = True
    relevance = torch.arange(256, dtype=torch.float32).numpy()
    schedule = NestedHiddenStateSchedule(full_length, eligible, relevance,
        schedule=((2, 0.25), (6, 0.50), (9, 0.75), (11, 1.0)))
    hidden = torch.randn(1, full_length, 12)
    prior_sets = []
    for layer in range(12):
        hidden = schedule.prune_after_layer(layer, hidden)
        prior_sets.append(set(schedule.active.tolist()))
        assert hidden.shape[1] == schedule.active.numel()
    assert [r.removed_count for r in schedule.records] == [2, 2, 2, 2]
    assert len(schedule.active) == full_length - 8
    assert set(range(0, full_length)) - set(schedule.active.tolist()) == set((np.where(eligible)[0] + 1).tolist())

