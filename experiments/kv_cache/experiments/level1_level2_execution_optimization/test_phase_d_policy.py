import numpy as np

from experiments.kv_cache.experiments.level1_level2_execution_optimization.phase_d_policy import (
    d1_budget_matched_choice,d2_priority,source_aligned_drift,
)
from experiments.kv_cache.experiments.stage3e_attention_relevance import protect_top_background


def test_d1_alpha_one_reproduces_s1_attention_and_budget():
    rng=np.random.default_rng(19);scores=rng.random((4,256),dtype=np.float32)
    relevance=rng.random(256,dtype=np.float32);drift=rng.random(256,dtype=np.float32)
    gripper=np.zeros(256,bool);gripper[42:51]=True;streak=np.zeros(256,np.int16);streak[70:82]=4
    choice=d1_budget_matched_choice(scores,streak,relevance,drift,gripper,detection_valid=True,
        alpha=1,threshold=.475,attention_fraction=.2,streak_limit=5,
        top_background_fn=protect_top_background)
    sem=scores.max(0)>=.475;due=(~(sem|gripper))&(streak+1>=5)
    baseline,_=protect_top_background(relevance,sem|gripper,.2)
    expected=sem|gripper|due|baseline
    assert np.array_equal(choice["fresh"],expected)
    assert choice["d1"]["matched_optional_budget"]==int((baseline&~(sem|gripper|due)).sum())


def test_d1_budget_match_and_fallback_partition():
    rng=np.random.default_rng(20);scores=rng.random((3,256),dtype=np.float32)
    args=(scores,np.zeros(256,np.int16),rng.random(256,dtype=np.float32),rng.random(256,dtype=np.float32),np.zeros(256,bool))
    normal=d1_budget_matched_choice(*args,detection_valid=True,alpha=.5,threshold=.475,
        attention_fraction=.2,streak_limit=5,top_background_fn=protect_top_background)
    gripper=args[4];semantic=args[0].max(0)>=.475;due=np.zeros(256,bool)
    baseline,_=protect_top_background(args[2],semantic|gripper,.2)
    expected_budget=int((baseline&~(semantic|gripper|due)).sum())
    assert normal["d1"]["matched_optional_budget"]==expected_budget
    assert normal["fresh"].sum()+normal["reused"].sum()==256
    assert np.array_equal(normal["fresh"]|normal["reused"],np.ones(256,bool))
    failed=d1_budget_matched_choice(*args,detection_valid=False,alpha=.5,threshold=.475,
        attention_fraction=.2,streak_limit=5,top_background_fn=protect_top_background)
    assert failed["fresh"].all() and not failed["reused"].any()


def test_d2_priority_uses_only_eligible_and_orders_expected_direction():
    eligible=np.zeros(256,bool);eligible[:4]=True
    relevance=np.arange(256,dtype=np.float32);drift=np.zeros(256,np.float32);drift[:4]=[.1,.4,.2,.3]
    att=d2_priority(relevance,drift,eligible,ordering="attention_only")
    temporal=d2_priority(relevance,drift,eligible,ordering="drift_only")
    combined=d2_priority(relevance,drift,eligible,ordering="combined",alpha=.5)
    assert np.array_equal(np.argsort(att[:4]),np.array([0,1,2,3]))
    assert np.array_equal(np.argsort(temporal[:4]),np.array([0,2,3,1]))
    assert np.all(att[~eligible]==0) and np.all(temporal[~eligible]==0) and np.all(combined[~eligible]==0)


def test_source_aligned_cosine_drift():
    source=np.ones((256,1024),np.float32);current=source.copy();current[1]*=-1
    drift=source_aligned_drift(current,source)
    assert drift.shape==(256,) and drift[0]<1e-6 and drift[1]>1.99
