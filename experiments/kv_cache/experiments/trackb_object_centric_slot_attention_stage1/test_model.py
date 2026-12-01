import torch
from torch import nn

from experiments.kv_cache.experiments.trackb_object_centric_slot_attention_stage1.model import (
    ObjectCentricStudent, reconstruction_loss,
)


def test_slots_masks_and_reconstruction_shapes():
    model = ObjectCentricStudent(nn.Linear(1024, 1024), nn.LayerNorm(1024))
    x = torch.randn(2, 261, 1024)
    out = model(x)
    assert out["slot_vectors"].shape == (2, 8, 256)
    assert out["masks"].shape == (2, 8, 256)
    assert out["assignment"].shape == (2, 256, 8)
    assert out["reconstruction"].shape == (2, 256, 1024)
    assert torch.allclose(out["masks"].sum(1), torch.ones(2, 256), atol=1e-6)
    assert torch.allclose(out["assignment"].sum(-1), torch.ones(2, 256), atol=1e-5)


def test_loss_gradients_only_student_trainable_parts():
    block = nn.Linear(1024, 1024)
    norm = nn.LayerNorm(1024)
    model = ObjectCentricStudent(block, norm)
    for p in model.final_norm.parameters():
        assert not p.requires_grad
    out = model(torch.randn(1, 261, 1024))
    loss = reconstruction_loss(out, torch.randn(1, 256, 1024))
    assert torch.isfinite(loss)
    loss.backward()
    assert any(p.grad is not None for p in model.block24.parameters())
    assert any(p.grad is not None for p in model.slots.parameters())
    assert any(p.grad is not None for p in model.decoder.parameters())
    assert all(p.grad is None for p in model.final_norm.parameters())


def test_mask_only_inference_matches_training_decoder_masks():
    model=ObjectCentricStudent(nn.Linear(1024,1024),nn.LayerNorm(1024)).eval()
    x=torch.randn(1,261,1024)
    with torch.no_grad():
        training_path=model(x)
        inference_path=model(x,mask_only=True)
    assert inference_path["reconstruction"] is None
    assert "slot_features" not in inference_path
    assert torch.equal(training_path["masks"],inference_path["masks"])
