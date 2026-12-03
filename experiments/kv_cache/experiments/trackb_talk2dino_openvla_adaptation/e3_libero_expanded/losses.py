"""Numerically stable, fractional-occupancy E3 LIBERO loss components."""
from __future__ import annotations

import torch
import torch.nn.functional as F


def fractional_asymmetric_bce_dice(logits, target, valid=None, positive_weight=4.0,
                                   bce_weight=0.70, dice_weight=0.30, eps=1.0):
    """Per-image balanced BCE and soft Dice, then mean across valid examples.

    `target` may contain fractional occupancy in [0,1]. `valid` is a binary or
    fractional weight mask (e.g. ignored/crowd regions). Empty category rows
    are excluded from Dice but still contribute valid background BCE.
    """
    logits = logits.float()
    target = target.float().clamp(0, 1)
    valid = torch.ones_like(target) if valid is None else valid.float().clamp(0, 1)
    if logits.shape != target.shape or valid.shape != target.shape:
        raise ValueError(f"shape mismatch logits={logits.shape} target={target.shape} valid={valid.shape}")
    pos_w = 1.0 + (float(positive_weight) - 1.0) * target
    pixel_bce = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
    denom = (valid * pos_w).sum(dim=-1).clamp_min(1.0)
    bce = ((pixel_bce * valid * pos_w).sum(dim=-1) / denom)
    probs = torch.sigmoid(logits)
    inter = (probs * target * valid).sum(dim=-1)
    dice_denom = ((probs + target) * valid).sum(dim=-1)
    dice = 1.0 - (2.0 * inter + eps) / (dice_denom + eps)
    present = (target * valid).sum(dim=-1) > 1e-6
    dice = torch.where(present, dice, torch.zeros_like(dice))
    per_example = float(bce_weight) * bce + float(dice_weight) * dice
    # A batch with only absent categories still has a defined background BCE.
    return per_example.mean(), {"bce": bce.mean().detach(), "dice": dice.mean().detach(),
                                "present_examples": present.float().sum().detach()}


def category_grounding_loss(logits, target, valid=None, query_valid=None, query_role_ids=None):
    """Role-balanced mean over visible independent query masks; shape [B,Q,P].

    Within each image, valid query losses are averaged inside semantic roles,
    then the present roles are averaged. Unknown/absent/ambiguous queries are
    excluded rather than interpreted as background.
    """
    if logits.ndim != 3:
        raise ValueError("category logits must be [B,Q,P]")
    b, q, p = logits.shape
    v = torch.ones_like(target) if valid is None else valid[:, None, :].expand_as(target)
    pair_mask = torch.ones((b, q), device=logits.device, dtype=torch.bool)
    if query_valid is not None:
        pair_mask &= query_valid.bool()
    present = ((target.float() * v.float()).sum(-1) > 1e-6) & pair_mask
    role_ids = (torch.full((b, q), -1, device=logits.device, dtype=torch.long)
                if query_role_ids is None else query_role_ids.long())
    if role_ids.shape != (b, q):
        raise ValueError(f"query_role_ids must have shape {(b,q)}, got {role_ids.shape}")
    # Recompute only labeled, visible query rows. First reduce queries within
    # role; then reduce roles within each image to prevent common roles or
    # tasks with many fixture queries from dominating.
    image_losses = []
    valid_rows = 0
    for bi in range(b):
        role_losses = []
        for role_id in torch.unique(role_ids[bi][pair_mask[bi] & present[bi]]):
            query_losses = []
            for qi in torch.nonzero(pair_mask[bi] & present[bi] & (role_ids[bi] == role_id), as_tuple=False).flatten():
                l, _ = fractional_asymmetric_bce_dice(logits[bi, qi], target[bi, qi], v[bi, qi])
                query_losses.append(l)
            if query_losses:
                role_losses.append(torch.stack(query_losses).mean())
                valid_rows += len(query_losses)
        if role_losses:
            image_losses.append(torch.stack(role_losses).mean())
    if image_losses:
        loss = torch.stack(image_losses).mean()
    else:
        # Keep differentiability for all-background/no-query samples.
        loss = logits.sum() * 0.0
    return loss, {"valid_query_rows": torch.tensor(valid_rows, device=logits.device),
                  "valid_images": torch.tensor(len(image_losses), device=logits.device)}


def task_union_loss(category_logits, task_target, valid=None, query_valid=None):
    """Apply original max-over-independent-query aggregation before BCE/Dice."""
    if category_logits.ndim != 3:
        raise ValueError("category_logits must be [B,Q,P]")
    if query_valid is not None:
        masked = category_logits.masked_fill(~query_valid[:, :, None].bool(), -torch.inf)
        no_query = ~query_valid.bool().any(dim=1)
        union_logits = masked.max(dim=1).values
        if no_query.any():
            union_logits[no_query] = category_logits[no_query].max(dim=1).values
    else:
        union_logits = category_logits.max(dim=1).values
    return fractional_asymmetric_bce_dice(union_logits, task_target, valid)


def feature_preservation_loss(student, teacher):
    if student.shape != teacher.shape or student.ndim != 3:
        raise ValueError(f"expected matching [B,P,D] features, got {student.shape}/{teacher.shape}")
    s = F.normalize(student.float(), dim=-1)
    t = F.normalize(teacher.detach().float(), dim=-1)
    return (1.0 - (s * t).sum(-1)).mean()


def total_objective(category, task, preservation):
    return 0.35 * category + 0.45 * task + 0.20 * preservation
