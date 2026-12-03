"""Paired grouped metrics, worst observations and runtime-query sensitivity."""
from collections import defaultdict
import csv
import json

import numpy as np
import train
from completion_metrics import OUT, Targets, frame_stats, summarize, scores, csv_write


def main():
    arrays=train.load_arrays()
    records=json.loads((train.CACHE/'records.json').read_text())
    calib=json.loads((OUT/'calibration_frozen.json').read_text())['frozen']
    with (OUT/'consolidated_evaluation_metrics.csv').open() as stream:
        settings=[r for r in csv.DictReader(stream) if r['split'] in ('task_disjoint','demo_holdout')]
    selected=('e2','previous_e3','epoch26','epoch30','global','role_specific','original_expanded','adapted_e2')
    grouped=[];worst=[];sensitivity=[]
    for split in ('demo_holdout','task_disjoint'):
        loaded={model:scores(model,split) for model in selected if model not in calib}
        ix=loaded['epoch26']['indices'];target=Targets(arrays,ix)
        raw_roles=np.asarray(arrays['query_role_ids'][ix])
        query_slots=np.arange(target.query_valid.shape[1])[None,:]<np.array([len(records[i]['queries']) for i in ix])[:,None]
        group=defaultdict(list)
        for b,i in enumerate(ix):
            r=records[i]
            group[('task',r['suite'],r['task_id'],'')].append(b)
            group[('demo',r['suite'],r['task_id'],r['demo'])].append(b)
        for r in settings:
            model=r['model'];kind=r['map']
            if r['split']!=split or model not in selected:continue
            maps=loaded['epoch26' if model in calib else model][kind]
            threshold=float(r['threshold']);manip=float(r.get('manip_threshold') or threshold)
            tau=np.where(raw_roles==0,manip,threshold)[:,:,None]
            mask=((maps>=tau)&target.query_valid[:,:,None]).any(1)
            count=frame_stats(mask,target.fg,target.bg,target.valid)
            for (level,suite,task,demo),indices in group.items():
                result=summarize(count[indices].sum(0))
                diag={}
                for j,name in enumerate(train.ROLE_NAMES[:3]):
                    w=target.role[indices,j]
                    area=w.sum(-1)
                    covered=(w*mask[indices]).sum(-1)
                    keep=area>0
                    diag[name+'_pooled_recall']=float(covered.sum()/area.sum()) if keep.any() else None
                    diag[name+'_mean_recall']=float(np.mean(covered[keep]/area[keep])) if keep.any() else None
                grouped.append(dict(split=split,model=model,map=kind,unit=level,suite=suite,task=task,demo=demo,n=len(indices),**result,**diag))
            per=[summarize(row) for row in count]
            for j in sorted(range(len(per)),key=lambda i:(per[i]['fg_recall'] if per[i]['fg_recall'] is not None else 1,i))[:10]:
                rec=records[ix[j]]
                worst.append(dict(split=split,model=model,map=kind,uid=rec['uid'],task=rec['task_id'],
                                  demo=rec['demo'],frame=rec['frame_index'],**per[j]))
            if kind=='raw':
                # Same frozen thresholds. This separates any contribution of an
                # oracle query visibility filter from the real runtime prompt set.
                deployed=((maps>=tau)&query_slots[:,:,None]).any(1)
                sensitivity.append(dict(split=split,model=model,map='raw',n=len(ix),
                    visibility_gated_cells_added=int((deployed&~mask).sum()),**target.evaluate(deployed,True)))
    csv_write(OUT/'expanded_task_demo_metrics.csv',grouped)
    csv_write(OUT/'worst_observations.csv',worst)
    csv_write(OUT/'runtime_query_visibility_sensitivity.csv',sensitivity)


if __name__=='__main__':main()
