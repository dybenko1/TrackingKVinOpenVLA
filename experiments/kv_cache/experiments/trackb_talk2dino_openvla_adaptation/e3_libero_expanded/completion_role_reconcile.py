"""Reconcile the published role table and summaries without changing their thresholds."""
import csv
import json
import re
from pathlib import Path
import numpy as np

import train
from completion_metrics import OUT,SCORE,csv_write,frame_stats,scores,summarize
from completion_role_audit import RoleAudit

MAPPING={'original_block__e2_mlp':'e2','adapted_block__expanded_mlp':'epoch26',
         'adapted_block__e2_mlp':'adapted_e2','original_block__expanded_mlp':'original_expanded'}
PRIOR='242104220d53006f66ee63b57a5f96aee918b064'


def read_csv(path):
    with path.open() as stream:return list(csv.DictReader(stream))


def main():
    arrays=train.load_arrays()
    path=OUT/'summary.json'
    legacy=json.loads(path.read_text())
    correction={}
    for key,model in MAPPING.items():
        comb=legacy['combinations'][key]
        s=scores(model,'task_disjoint')
        metrics=RoleAudit(arrays,s['indices'])
        correction[key]={}
        for kind in ('raw','clean'):
            t=comb['development_frozen_thresholds'][kind]['threshold']
            out=metrics.summary(metrics.mask(s[kind],t),s[kind],t)
            correction[key][kind]={r['role']:r for r in out}
    legacy['corrected_role_analysis']={'source_commit_of_original_fields':PRIOR,
       'scope':'Same cached task-disjoint queries, labels and frozen thresholds; true fractional-valid weights.',
       'original_fields_preserved':True,'by_combination':correction}
    train.atomic_json(path,legacy)
    roles_path=OUT/'role_metrics.csv'
    updated=[]
    for r in read_csv(roles_path):
        item=correction[r['combination']][r['score_map']][r['role']]
        updated.append({**r,'original_published_pooled_statistic':r.get('original_published_pooled_statistic',r['pooled_union_recall']),
           'mean_visible_frame_union_recall':item['mean_visible_frame_recall'],
           'pooled_union_recall':item['pooled_role_recall'],'complete_instance_misses':None,
           **{k:v for k,v in item.items() if k!='role'}})
    for r in updated:r.pop('complete_instance_misses')
    csv_write(roles_path,updated)

    # Provide the original and audited selection under one frozen operating point
    # on the historical regimes using the already computed raw per-query maps.
    choice=json.loads((OUT/'checkpoint_selection_audit.json').read_text())
    chosen=choice['union_tiebreak_winner']
    threshold=choice['union_tiebreak_threshold']
    label={'epoch00':'e2','epoch26':'epoch26','epoch30':'epoch30'}.get(chosen)
    output=[]
    if label is None:
        raise RuntimeError(f'{chosen} requires cached block continuation on the legacy regimes')
    for prefix,split,n in [('historical','historical_benchmark',60),('holdout','previous_holdout',336)]:
        fractions=[];binary=[]
        for f in sorted(SCORE.glob(f'legacy_{prefix}_*.npz')):
            with np.load(f,allow_pickle=False) as z:
                if json.loads(str(z['meta']))['split']=='development':continue
                y=np.asarray(z['y'],np.float64);v=np.asarray(z['valid'],np.float64)
                mask=z[f'{label}_raw'].max(1)>=threshold
                fractions.extend(frame_stats(mask,y*v,(1-y)*v,v))
                bv=v>.5;by=y>=.5
                binary.extend(frame_stats(mask,bv&by,bv&~by,bv))
        assert len(fractions)==n
        output.append(dict(split=split,model='audited_checkpoint',map='raw',checkpoint=chosen,threshold=threshold,n=n,
           **summarize(np.sum(fractions,axis=0)),**{f'binary_{k}':v for k,v in summarize(np.sum(binary,axis=0)).items()}))
    csv_write(OUT/'audited_checkpoint_legacy_metrics.csv',output)

    index=OUT/'README.md'
    marker='- [Role protection and checkpoint audit](ROLE_AND_CHECKPOINT_AUDIT.md)'
    current=index.read_text()
    if marker not in current:index.write_text(current.rstrip()+'\n'+marker+'\n')
    report=OUT/'EXPERIMENT_REPORT.md'
    block='\n[Audited frozen checkpoint on both legacy benchmarks](audited_checkpoint_legacy_metrics.csv).\n'
    if block.strip() not in report.read_text():report.write_text(report.read_text().rstrip()+'\n'+block)
    for md in (index,OUT/'ROLE_AND_CHECKPOINT_AUDIT.md',report,
               OUT/'visual_evaluation/README.md',OUT/'visual_evaluation/partial_protection.md'):
        for matches in re.findall(r'\]\(([^()]+)\)|src="([^"]+)"',md.read_text()):
            name=next(x for x in matches if x)
            if '://' not in name and not (md.parent/name).is_file():raise FileNotFoundError(f'{md}: {name}')
    print('[ROLE_RECONCILIATION] original summaries preserved and corrected role fields and links verified',flush=True)


if __name__=='__main__':main()
