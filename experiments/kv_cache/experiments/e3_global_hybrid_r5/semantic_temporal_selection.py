"""Source-aligned feature gate for the E3 rolling per-token cache.

This module only composes selection masks. It does not modify policy inference,
cache projection, attention, or source storage. The live runner owns source
feature updates and must update a token's feature only when that token's K/V
was actually recomputed.
"""
from __future__ import annotations
import numpy as np


def normalize_rows(x, eps=1e-12):
    x=np.asarray(x,dtype=np.float32)
    if x.ndim!=2 or not np.isfinite(x).all():
        raise ValueError(f"Expected finite [tokens,dim] features, got {x.shape}")
    norms=np.linalg.norm(x,axis=-1,keepdims=True)
    if np.any(norms<=eps):raise ValueError("Zero-norm feature row")
    return x/norms


def cosine_by_token(current, source):
    cur=normalize_rows(current);old=normalize_rows(source)
    if cur.shape!=old.shape:raise ValueError(f"Current/source feature shape mismatch: {cur.shape} != {old.shape}")
    return np.sum(cur*old,axis=-1,dtype=np.float32)


def compose_temporal_selection(*, semantic_scores, threshold, bg_streak,
        current_features, source_features, similarity_threshold,
        attention_scores=None, attention_fraction=0.0, attention_ranker=None,
        streak_limit=5, mandatory_protection=None):
    """Return auditable E3 semantic + temporal + optional task-attention mask.

    `semantic_scores` follows the existing E3 RAW probability convention.
    Attention remains ranked over semantic/gripper background only, so the
    temporal gate does not change its established candidate denominator.
    BG streak counts semantic/gripper background observations; every selected
    row resets its streak, including temporal and attention refreshes.
    """
    scores=np.asarray(semantic_scores,dtype=np.float32)
    streak=np.asarray(bg_streak,dtype=np.int16)
    if scores.ndim!=2 or scores.shape[1]!=256 or streak.shape!=(256,):
        raise ValueError(f"Expected [queries,256] scores and [256] streak, got {scores.shape}/{streak.shape}")
    if not np.isfinite(scores).all():raise ValueError("Nonfinite semantic scores")
    if not 0<float(threshold)<1 or not 0<float(similarity_threshold)<=1:
        raise ValueError("Invalid semantic or feature-similarity threshold")
    if int(streak_limit)<1 or np.any(streak<0):raise ValueError("Invalid BG streak state")
    semantic_fg=scores.max(axis=0)>=float(threshold)
    mandatory=np.zeros(256,dtype=bool) if mandatory_protection is None else np.asarray(mandatory_protection,dtype=bool)
    if mandatory.shape!=(256,):raise ValueError(f"Expected mandatory protection [256], got {mandatory.shape}")
    mandatory_fg=semantic_fg|mandatory
    bg=~mandatory_fg
    similarity=cosine_by_token(current_features,source_features)
    unsafe=bg&(similarity<float(similarity_threshold))
    if float(attention_fraction)>0:
        if attention_scores is None or attention_ranker is None:
            raise ValueError("Enabled task relevance requires previous attention and the established ranker")
        attention,_=attention_ranker(attention_scores,mandatory_fg,float(attention_fraction))
        attention=np.asarray(attention,dtype=bool)
        if attention.shape!=(256,) or np.any(attention&~bg):
            raise RuntimeError("Attention ranker selected a non-background token")
    else:
        attention=np.zeros(256,dtype=bool)
    streak_now=np.where(bg,streak.astype(np.int32)+1,0).astype(np.int16)
    streak_due=streak_now>=int(streak_limit)
    fresh=mandatory_fg|unsafe|attention|streak_due
    streak_after=streak_now.copy();streak_after[fresh]=0
    reused=~fresh
    if np.any(reused&(mandatory_fg|unsafe|attention|streak_due)):
        raise RuntimeError("Selection union left a protected token reusable")
    return {"semantic_fg":semantic_fg,"mandatory_fg":mandatory_fg,"background":bg,
        "feature_similarity":similarity,"temporally_unsafe":unsafe,
        "attention_protected":attention,"bg_streak_before":streak.copy(),
        "bg_streak_current":streak_now,"bg_streak_refresh":streak_due,
        "fresh":fresh,"reused":reused,"bg_streak_after":streak_after,
        "counts":{"semantic_fg":int(semantic_fg.sum()),"mandatory_fg":int(mandatory_fg.sum()),
            "temporally_unsafe":int(unsafe.sum()),"attention_protected":int(attention.sum()),
            "bg_streak_refresh":int(streak_due.sum()),
            "temporal_attention_overlap":int((unsafe&attention).sum()),
            "temporal_streak_overlap":int((unsafe&streak_due).sum()),
            "mandatory_temporal_overlap":int((mandatory_fg&unsafe).sum()),
            "fresh_union":int(fresh.sum()),"reused":int(reused.sum())}}
