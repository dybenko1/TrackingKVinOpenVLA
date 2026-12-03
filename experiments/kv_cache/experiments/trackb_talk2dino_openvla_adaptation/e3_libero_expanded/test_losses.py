import torch
from losses import category_grounding_loss, feature_preservation_loss, task_union_loss, total_objective


def test_losses_are_finite_and_backpropagate():
    logits = torch.randn(3, 2, 256, requires_grad=True)
    y = torch.rand(3, 2, 256)
    y[0, 1] = 0
    valid = torch.ones(3, 256); valid[1, 10:20] = 0
    qv = torch.tensor([[1, 1], [1, 0], [1, 1]], dtype=torch.bool)
    cat, _ = category_grounding_loss(logits, y, valid, qv)
    union, _ = task_union_loss(logits, y.max(dim=1).values, valid, qv)
    student = torch.randn(3, 256, 1024, requires_grad=True)
    teacher = torch.randn_like(student)
    pres = feature_preservation_loss(student, teacher)
    total = total_objective(cat, union, pres)
    assert torch.isfinite(total)
    total.backward()
    assert logits.grad is not None and logits.grad.abs().sum() > 0
    assert student.grad is not None and student.grad.abs().sum() > 0
    assert teacher.grad is None


def test_empty_targets_and_invalid_regions_are_stable():
    logits = torch.full((2, 256), -80.0, requires_grad=True)
    y = torch.zeros_like(logits)
    valid = torch.zeros_like(logits); valid[0, :32] = 1
    loss, _ = __import__('losses').fractional_asymmetric_bce_dice(logits, y, valid)
    assert torch.isfinite(loss)
    loss.backward()
    assert torch.isfinite(logits.grad).all()


def test_role_balancing_excludes_unknown_and_absent_queries():
    logits = torch.zeros(2, 4, 16, requires_grad=True)
    target = torch.zeros_like(logits)
    target[:, 0, :4] = 1.0       # manipulated
    target[:, 1, 4:8] = 1.0      # destination
    target[:, 2, 8:12] = 1.0     # second destination query
    qvalid = torch.tensor([[1, 1, 1, 0], [1, 1, 0, 0]], dtype=torch.bool)
    roles = torch.tensor([[0, 1, 1, -1], [0, 1, -1, -1]])
    loss, details = category_grounding_loss(logits, target, torch.ones(2, 16), qvalid, roles)
    assert torch.isfinite(loss)
    assert details['valid_query_rows'].item() == 5
    assert details['valid_images'].item() == 2
    loss.backward()
    assert logits.grad is not None and torch.isfinite(logits.grad).all()


if __name__ == '__main__':
    test_losses_are_finite_and_backpropagate()
    test_empty_targets_and_invalid_regions_are_stable()
    test_role_balancing_excludes_unknown_and_absent_queries()
    print('3 loss tests passed')
