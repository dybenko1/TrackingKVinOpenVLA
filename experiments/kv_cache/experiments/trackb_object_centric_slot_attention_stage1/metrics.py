from __future__ import annotations

import numpy as np


def _ari(true_labels: np.ndarray, pred_labels: np.ndarray) -> float:
    true_labels = np.asarray(true_labels, np.int64).reshape(-1)
    pred_labels = np.asarray(pred_labels, np.int64).reshape(-1)
    if true_labels.size < 2: return float("nan")
    _, ti = np.unique(true_labels, return_inverse=True)
    _, pi = np.unique(pred_labels, return_inverse=True)
    table = np.zeros((ti.max()+1, pi.max()+1), dtype=np.int64)
    np.add.at(table, (ti, pi), 1)
    comb2 = lambda x: x * (x - 1) / 2
    sum_cells = comb2(table).sum()
    sum_rows = comb2(table.sum(1)).sum()
    sum_cols = comb2(table.sum(0)).sum()
    total = comb2(true_labels.size)
    expected = sum_rows * sum_cols / total if total else 0.
    maximum = .5 * (sum_rows + sum_cols)
    return float((sum_cells - expected) / (maximum - expected)) if maximum != expected else 1.


def weighted_binary_metrics(pred_fg: np.ndarray, target_fg: np.ndarray):
    p = np.asarray(pred_fg, np.float64).reshape(-1)
    y = np.clip(np.asarray(target_fg, np.float64).reshape(-1), 0, 1)
    tp = float(np.sum(p * y)); fp = float(np.sum(p * (1 - y)))
    fn = float(np.sum((1 - p) * y)); tn = float(np.sum((1 - p) * (1 - y)))
    recall = tp / max(tp + fn, 1e-12)
    bg_precision = tn / max(tn + fn, 1e-12)
    bg_coverage = float(np.mean(1 - p))
    bg_iou = tn / max(tn + fp + fn, 1e-12)
    return {"tp": tp, "fp": fp, "fn": fn, "tn": tn, "fg_recall": recall,
            "bg_precision": bg_precision, "bg_coverage": bg_coverage, "bg_iou": bg_iou}


def evaluate_image_masks(masks: np.ndarray, gt_roles: np.ndarray, relevant: np.ndarray, valid: np.ndarray):
    """Role-union object discovery diagnostics; GT channels are not instance IDs."""
    masks = np.asarray(masks, np.float32).reshape(8, 256)
    gt = np.asarray(gt_roles, np.float32).reshape(-1, 256)
    rel = np.asarray(relevant, np.float32).reshape(256)
    val = np.asarray(valid, np.float32).reshape(256) > 0.5
    assignment = np.argmax(masks, axis=0)
    soft_ious = []; small_ious=[]; gt_slot_overlap=[]
    role_metrics = []
    for ri, target in enumerate(gt):
        target = np.clip(target, 0, 1) * val
        if target.sum() <= 0: continue
        best = 0.; slot_ious=[]
        for slot in range(8):
            pred = masks[slot] * val
            inter = np.minimum(pred, target).sum()
            union = np.maximum(pred, target).sum()
            iou=float(inter / max(union, 1e-12));slot_ious.append(iou);best = max(best, iou)
        soft_ious.append(best)
        if target.sum()<4:small_ious.append(best)
        gt_slot_overlap.append(slot_ious)
        role_metrics.append({"role_index": ri, "iou": best,
                             "occupied_fractional_patches": float(target.sum()),
                             "slots_iou_at_least_0_5": int(np.sum(np.asarray(slot_ious)>=.5))})
    role_labels = np.zeros(256, dtype=np.int64)
    if len(gt):
        # Overlap pixels are excluded from ARI as ambiguous role assignments.
        active = gt >= .5
        occupancy = active.sum(axis=0)
        unambiguous = (occupancy <= 1) & val
        for ri in range(len(gt)):
            role_labels[active[ri] & (occupancy == 1)] = ri + 1
        ari = _ari(role_labels[unambiguous], assignment[unambiguous]) if unambiguous.sum() > 1 else float("nan")
    else:
        ari = float("nan")
    # Oracle task-FG/BG subset search is diagnostic only and not used by the model.
    usable = val & np.isfinite(rel)
    target = np.clip(rel[usable], 0, 1)
    hard = np.argmax(masks[:, usable], axis=0)
    subset_ids = np.arange(256, dtype=np.uint16)
    bits = ((subset_ids[:, None] >> np.arange(8, dtype=np.uint16)) & 1).astype(np.float32)
    pred = bits[:, hard]
    tp = (pred * target[None]).sum(1); fp = (pred * (1-target[None])).sum(1)
    fn = ((1-pred) * target[None]).sum(1); tn = ((1-pred) * (1-target[None])).sum(1)
    rec = tp / np.maximum(tp + fn, 1e-12)
    bg_cov = np.mean(1-pred, axis=1) if pred.shape[1] else np.zeros(256)
    oracle = {}
    for threshold in (.95, .98, .99):
        candidates = np.flatnonzero(rec >= threshold)
        if len(candidates):
            idx = candidates[np.argmax(bg_cov[candidates])]
            oracle[f"fg_recall_at_least_{threshold:.2f}"] = {
                "subset_bitmask": int(subset_ids[idx]), "fg_recall": float(rec[idx]),
                "bg_coverage": float(bg_cov[idx]),
                "tp":float(tp[idx]),"fp":float(fp[idx]),"fn":float(fn[idx]),"tn":float(tn[idx]),
                "bg_precision": float(tn[idx] / max(tn[idx] + fn[idx], 1e-12)),
                "bg_iou": float(tn[idx] / max(tn[idx] + fp[idx] + fn[idx], 1e-12))}
        else:
            oracle[f"fg_recall_at_least_{threshold:.2f}"] = None
    probs = masks / np.maximum(masks.sum(axis=0, keepdims=True), 1e-12)
    slot_entropy = -np.sum(probs * np.log(np.maximum(probs, 1e-12)), axis=0)
    pair_iou=[]
    for a in range(8):
        for b in range(a+1,8):
            inter=np.minimum(masks[a],masks[b]).sum(); union=np.maximum(masks[a],masks[b]).sum()
            pair_iou.append(float(inter/max(union,1e-12)))
    if gt_slot_overlap:
        overlap_matrix=np.asarray(gt_slot_overlap)
        slot_merges=int(sum(np.sum(overlap_matrix[:,s]>=.2)>=2 for s in range(8)))
        roles_split=float(np.mean(np.maximum(0,(overlap_matrix>=.2).sum(1)-1)))
    else:
        slot_merges=0;roles_split=0.
    return {"role_best_overlap_mean": float(np.mean(soft_ious)) if soft_ious else float("nan"),
            "role_best_overlap_count": len(soft_ious), "fg_ari_roles_proxy": ari,
            "object_discovery_recall_iou_0_5":float(np.mean(np.asarray(soft_ious)>=.5)) if soft_ious else float("nan"),
            "small_role_best_overlap_mean":float(np.mean(small_ious)) if small_ious else float("nan"),
            "small_role_count":len(small_ious),"undersegmented_role_rate_iou_lt_0_1":float(np.mean(np.asarray(soft_ious)<.1)) if soft_ious else float("nan"),
            "oversegmented_slots_per_role_iou_0_2":roles_split,"slots_merging_multiple_roles_iou_0_2":slot_merges,
            "role_metrics": role_metrics, "slot_pixel_counts": np.bincount(assignment, minlength=8).tolist(),
            "mean_slot_assignment_entropy":float(np.mean(slot_entropy)),
            "mean_pairwise_soft_mask_iou":float(np.mean(pair_iou)),
            "oracle_slot_subset": oracle,
            }


def summarize_rows(rows):
    keys = ["role_best_overlap_mean", "fg_ari_roles_proxy"]
    return {k: float(np.nanmean([r[k] for r in rows])) if rows else None for k in keys}
