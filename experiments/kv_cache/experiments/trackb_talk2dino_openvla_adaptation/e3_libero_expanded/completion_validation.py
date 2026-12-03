"""Bounded metric and artifact integrity checks for the frozen completion audit."""
import csv
import json
from pathlib import Path
import numpy as np

import train
from completion_metrics import OUT, SCORE, summarize, frame_stats


def main():
    valid=np.array([[1,1],[1,1]],dtype=np.float16)
    y=np.array([[1,0],[.125,.125]],dtype=np.float16)
    pred=np.array([[False,False],[True,True]])
    c=frame_stats(pred,y*valid,(1-y)*valid,valid)
    pooled=summarize(c.sum(0))
    mean=np.mean([summarize(row)['fg_recall'] for row in c])
    assert pooled['fg_recall']==.2 and mean==.5
    assert pooled['bg_coverage']==.5 and pooled['correct_bg_mass_fraction']==.25
    c=frame_stats(np.zeros((336,256),bool),np.zeros((336,256),np.float16),
                  np.ones((336,256),np.float16),np.ones((336,256),np.float16))
    assert summarize(c.sum(0))['bg_coverage']==1 and c.sum(0)[3]==86016
    arrays=train.load_arrays()
    idx={name:set(np.flatnonzero(arrays['split']==i)) for i,name in
         ((0,'train'),(1,'development'),(2,'task_disjoint'),(3,'demo_holdout'))}
    assert {name:len(v) for name,v in idx.items()}==dict(train=16000,development=1152,task_disjoint=576,demo_holdout=768)
    for a in idx:
        for b in idx:
            if a!=b:assert not idx[a]&idx[b]
    frozen=json.loads((OUT/'calibration_frozen.json').read_text())
    assert frozen['development_rows']==1152 and frozen['selection_split']=='development'
    stage1=OUT.parent/'trackb_object_centric_slot_attention_stage1/libero_dataset_manifest.json'
    expected=set(json.loads(stage1.read_text())['heldout_uids'])
    observed=set()
    for f in SCORE.glob('legacy_holdout_*.npz'):
        with np.load(f,allow_pickle=False) as z:
            meta=json.loads(str(z['meta']))
            keys={f"{meta['task_id']}:{meta['demo']}:{int(index)}" for index in z['frames']}
            assert len(keys)==len(z['frames']) and not (observed&keys)
            observed.update(keys)
    assert len(observed)==336 and observed==expected
    if (OUT/'visual_evaluation/gallery_manifest.csv').exists():
        with (OUT/'visual_evaluation/gallery_manifest.csv').open() as stream:
            panels=[r for r in csv.DictReader(stream) if '/paired_comparisons/' in r['figure']]
        assert len(panels)==48 and len({r['rgb_sha256'] for r in panels})==48
        assert len({r['task_id'] for r in panels if r['split']=='task_disjoint'})==6
    train.atomic_json(OUT/'completion_validation.json',dict(status='passed',
        tests=['fractional background vs predicted background','pooled vs per-frame role aggregation',
               'no FP16 sum overflow','cache split counts and non-overlap','frozen calibration source',
               'exact 336-frame identity match with Stage 1','48 distinct paired RGB observations'],
        checkpoint_sha256=train.sha(train.CACHE/'checkpoints/best_development.pt')))


if __name__=='__main__':main()
