"""Budget-matched D1 selection and D2 nested-removal priority helpers."""
from __future__ import annotations
import numpy as np
from experiments.kv_cache.experiments.level1_level2_execution_optimization.temporal_selection import (
    budget_matched_refresh, rank_normalize,
)


def source_aligned_drift(current_block23: np.ndarray, source_block23: np.ndarray) -> np.ndarray:
    """Compute per-patch 1-cosine drift to the actual K/V-source feature."""
    cur=np.asarray(current_block23,dtype=np.float32);src=np.asarray(source_block23,dtype=np.float32)
    if cur.shape!=(256,1024) or src.shape!=(256,1024):
        raise ValueError(f"Expected current/source block23 features [256,1024], got {cur.shape}/{src.shape}")
    if not np.isfinite(cur).all() or not np.isfinite(src).all():raise ValueError("Nonfinite block23 features")
    cn=np.linalg.norm(cur,axis=-1);sn=np.linalg.norm(src,axis=-1)
    if np.any(cn<=1e-12) or np.any(sn<=1e-12):raise ValueError("Zero-norm block23 feature")
    cosine=np.sum((cur/cn[:,None])*(src/sn[:,None]),axis=-1)
    return np.clip(1.0-cosine,0.0,2.0).astype(np.float32)


def d1_budget_matched_choice(scores: np.ndarray, prior_streak: np.ndarray,
        relevance: np.ndarray, drift: np.ndarray, gripper: np.ndarray,
        *, detection_valid: bool, alpha: float, threshold: float,
        attention_fraction: float, streak_limit: int,
        top_background_fn) -> dict:
    """Replace only S1's optional attention ranking while preserving its budget."""
    s=np.asarray(scores,dtype=np.float32);streak=np.asarray(prior_streak,dtype=np.int16)
    rel=np.asarray(relevance,dtype=np.float32);dr=np.asarray(drift,dtype=np.float32);grip=np.asarray(gripper,dtype=bool)
    if s.ndim!=2 or s.shape[1]!=256 or not np.isfinite(s).all():raise ValueError("scores must be finite [queries,256]")
    if streak.shape!=(256,) or rel.shape!=(256,) or dr.shape!=(256,) or grip.shape!=(256,):raise ValueError("all selector vectors must have 256 entries")
    semantic=s.max(axis=0)>=float(threshold);mandatory_fg=semantic|grip
    if not detection_valid:
        return {"foreground":semantic,"background":~mandatory_fg,"gripper_protected":grip,
            "mandatory_foreground":mandatory_fg,"attention_protected":np.zeros(256,bool),
            "bg_streak_before":streak.copy(),"bg_streak_current":np.zeros(256,np.int16),
            "bg_streak_refresh":np.zeros(256,bool),"fresh":np.ones(256,bool),"reused":np.zeros(256,bool),
            "bg_streak_after":np.zeros(256,np.int16),"detector_fallback":True,
            "counts":{"foreground":int(semantic.sum()),"attention_protected":0,"bg_streak_refresh":0,
                "streak_attention_overlap":0,"streak_foreground_overlap":0,"fresh_union":256,"reused":0,
                "gripper_protected":int(grip.sum()),"gripper_additional":int((grip&~semantic).sum()),
                "detector_fallback":1},"d1":{"budget":0,"baseline_attention_count":0,"alpha":float(alpha)}}
    if not 0<=float(attention_fraction)<=1 or not 0<float(threshold)<1 or streak_limit<1:raise ValueError("Invalid selector configuration")
    now=np.where(~mandatory_fg,streak+1,0).astype(np.int16);due=now>=int(streak_limit)
    baseline_attention,_=top_background_fn(rel,mandatory_fg,float(attention_fraction))
    result=budget_matched_refresh(semantic,grip,due,np.asarray(baseline_attention,bool),rel,dr,float(alpha))
    fresh=result["fresh"];reused=result["reused"];after=now.copy();after[fresh]=0
    overlaps={"streak_attention_overlap":int((due&result["optional"]).sum()),
        "streak_foreground_overlap":int((due&semantic).sum())}
    return {"foreground":semantic,"background":~mandatory_fg,"gripper_protected":grip,
        "mandatory_foreground":mandatory_fg,"attention_protected":result["optional"],
        "bg_streak_before":streak.copy(),"bg_streak_current":now,"bg_streak_refresh":due,
        "fresh":fresh,"reused":reused,"bg_streak_after":after,"detector_fallback":False,
        "counts":{"foreground":int(semantic.sum()),"attention_protected":int(result["optional"].sum()),
            "bg_streak_refresh":int(due.sum()),**overlaps,"fresh_union":int(fresh.sum()),"reused":int(reused.sum()),
            "gripper_protected":int(grip.sum()),"gripper_additional":int((grip&~semantic).sum()),"detector_fallback":0},
        "d1":{"alpha":float(alpha),"matched_optional_budget":int(result["budget"]),
            "optional_selected_count":int(result["optional"].sum()),
            "baseline_optional_count":int(result["original_optional"].sum()),
            "overlap_with_baseline_optional":int(result["overlap_original_optional"]),
            "changed_optional_tokens":int(np.logical_xor(result["optional"],result["original_optional"]).sum()),
            "eligible_count":int(result["eligible"].sum()),
            "mean_selected_attention_rank":float(result["relevance_rank"][result["optional"]].mean()) if result["optional"].any() else None,
            "mean_selected_drift_rank":float(result["drift_rank"][result["optional"]].mean()) if result["optional"].any() else None}}


def d2_priority(relevance: np.ndarray, drift: np.ndarray, eligible: np.ndarray,
                *, ordering: str, alpha: float=.5) -> np.ndarray:
    """Return ranks where low priority is removed first at fixed C2 boundaries."""
    rel=np.asarray(relevance,dtype=np.float32);dr=np.asarray(drift,dtype=np.float32);mask=np.asarray(eligible,dtype=bool)
    if rel.shape!=(256,) or dr.shape!=(256,) or mask.shape!=(256,):raise ValueError("D2 vectors must have 256 entries")
    if ordering not in ("attention_only","drift_only","combined"):raise ValueError(f"Unknown D2 ordering {ordering}")
    rr=rank_normalize(rel,mask);dd=rank_normalize(dr,mask)
    if ordering=="attention_only":return rr.astype(np.float32)
    if ordering=="drift_only":return dd.astype(np.float32)
    if not 0<=float(alpha)<=1:raise ValueError("alpha must be in [0,1]")
    out=float(alpha)*rr+(1-float(alpha))*dd;out[~mask]=0
    return out.astype(np.float32)
