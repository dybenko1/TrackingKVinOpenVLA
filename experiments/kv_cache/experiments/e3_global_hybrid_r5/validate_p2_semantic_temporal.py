#!/usr/bin/env python3
"""Lightweight deterministic integrity checks for P2 mask composition."""
import numpy as np
from semantic_temporal_selection import compose_temporal_selection, cosine_by_token

def main():
    rng=np.random.default_rng(123)
    src=rng.normal(size=(256,32)).astype(np.float32)
    cur=src.copy();scores=np.zeros((4,256),np.float32);scores[0,:20]=.8
    prior=np.zeros(256,np.int16);prior[40:45]=4
    # One background token has drifted; five streak-due tokens are also BG.
    cur[25]*=-1
    out=compose_temporal_selection(semantic_scores=scores,threshold=.475,
        bg_streak=prior,current_features=cur,source_features=src,
        similarity_threshold=.98,streak_limit=5)
    assert out['semantic_fg'].sum()==20
    assert out['temporally_unsafe'][25]
    assert out['bg_streak_refresh'][40:45].all()
    assert out['fresh'][25] and out['fresh'][40:45].all()
    assert not out['reused'][25] and not out['reused'][40:45].any()
    assert np.all(out['bg_streak_after'][out['fresh']]==0)
    assert np.array_equal(out['fresh'],out['mandatory_fg']|out['temporally_unsafe']|out['attention_protected']|out['bg_streak_refresh'])
    try:
        compose_temporal_selection(semantic_scores=scores,threshold=.475,bg_streak=prior,
            current_features=cur,source_features=src[:255],similarity_threshold=.98)
    except ValueError:pass
    else:raise AssertionError('Shape mismatch was not rejected')
    print({'status':'passed','semantic_fg':int(out['semantic_fg'].sum()),
        'temporal_unsafe':int(out['temporally_unsafe'].sum()),
        'streak_due':int(out['bg_streak_refresh'].sum()),
        'fresh_union':int(out['fresh'].sum()),'reused':int(out['reused'].sum())})

if __name__=='__main__':main()
