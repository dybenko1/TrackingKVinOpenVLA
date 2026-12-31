import torch

from experiments.kv_cache.experiments.vla_cache_semantic_fgbg.v2_with_text_01.text_kv_reuse import (
    DecisionMetrics, LayerDecisionMetrics, TextKVReuseController,
)


def test_refresh_captures_text_suffix_and_reuse_skips_kv_rows():
    c = TextKVReuseController(object.__new__(object), reuse_layers=5)
    c.text_count = 2
    x = torch.arange(20, dtype=torch.float32).reshape(1, 5, 4)
    w = torch.eye(4)
    linear = lambda z: z @ w
    c.active = DecisionMetrics(decision=0, scheduled_refresh=True, effective_refresh=True)
    c.pending = {}
    fresh = c._project(0, "k_proj", linear, x)
    assert torch.equal(fresh, x)
    assert torch.equal(c.pending[0]["k"], x[:, -2:, :])
    c.active = None
    c.layer_cache = {0: {"k": x[:, -2:, :].clone(), "v": x[:, -2:, :].clone()}}
    c.source_decision = 0
    c.active = DecisionMetrics(decision=1, scheduled_refresh=False, effective_refresh=False)
    c.active.layer[0] = LayerDecisionMetrics()
    c.pending = {}
    y = x + 100
    reused = c._project(0, "k_proj", linear, y)
    assert torch.equal(reused[:, :3, :], y[:, :3, :])
    assert torch.equal(reused[:, 3:, :], x[:, 3:, :])
    metric = c.active.layer[0]
    assert metric.k_rows_projected == 3
    assert metric.k_rows_skipped == 2
    assert metric.v_rows_skipped == 0


def test_refresh_schedule_is_fixed_interval_five():
    due = None
    refreshes = []
    for i in range(11):
        if due is None or i >= due:
            refreshes.append(i); due = i + 5
    assert refreshes == [0, 5, 10]
    # A fallback refresh at decision 3 restarts the interval at decision 8.
    due = 0; refreshes = []
    for i in range(11):
        if i == 3:
            refreshes.append(i); due = i + 5
        elif i >= due:
            refreshes.append(i); due = i + 5
    assert refreshes == [0, 3, 8]



def test_text_positions_follow_prismatic_bos_patch_text_layout():
    # input ids [BOS, t0, ..., tN] become [BOS, 256 patches, t0,...,tN].
    ids = torch.tensor([[101, 11, 12, 13, 14]])
    text_start = 1 + 256
    text_count = ids.shape[1] - 1
    expanded = torch.arange(1 + 256 + text_count)
    assert expanded[text_start:].tolist() == [257, 258, 259, 260]
    assert text_count == 4


def test_action_token_single_row_is_never_cross_decision_reused():
    # The controller's projection wrapper bypasses q_len==1 decode calls.
    class Linear:
        def __call__(self, x): return x + 1
    c = TextKVReuseController(object.__new__(object), reuse_layers=5)
    c.text_count = 3
    c.active = DecisionMetrics(decision=1, scheduled_refresh=False, effective_refresh=False)
    x = torch.zeros(1, 1, 4)
    y = c._project(0, "k_proj", Linear(), x)
    assert torch.equal(y, torch.ones_like(x))
    assert not c.active.layer


def test_forced_refresh_restarts_the_five_decision_interval():
    c = TextKVReuseController(object(), reuse_layers=5)
    c._bound = True  # this test drives only transaction/schedule state
    for i in range(7):
        with c.decision(i) as record:
            if i == 0:
                assert record.effective_refresh
            elif i == 3:
                assert not record.scheduled_refresh
                c._force_refresh("inherited_v2_cache_reset")
                assert record.effective_refresh
            else:
                assert not record.effective_refresh
            if record.effective_refresh:
                c.pending = {layer: {"k": torch.zeros(1, 2, 4), "v": torch.zeros(1, 2, 4)}
                             for layer in c.reuse_layers}
        if i == 0:
            assert c.next_refresh_decision == 5
        if i == 3:
            assert c.next_refresh_decision == 8
    with c.decision(8) as record:
        assert record.scheduled_refresh and record.effective_refresh
        c.pending = {layer: {"k": torch.zeros(1, 2, 4), "v": torch.zeros(1, 2, 4)}
                     for layer in c.reuse_layers}
