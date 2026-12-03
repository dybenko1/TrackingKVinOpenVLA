"""Audit masks and choose inference operating points from development only."""
import csv
import json
from pathlib import Path

import numpy as np
import train

SCORE = train.CACHE / 'completion'
OUT = train.OUT
ROLES = train.ROLE_NAMES
FLOORS = {'fg_recall': .98, 'bg_precision': .995,
          'destination_object_mean_recall': .95, 'task_fixture_mean_recall': .90}
SPLITS = ('development', 'demo_holdout', 'task_disjoint')


def ratio(a, b):
    return float(a/b) if b else None


def csv_write(path, rows):
    if not rows:
        raise ValueError(f'No rows to write to {path}')
    temporary = path.with_suffix('.tmp')
    with temporary.open('w', newline='') as stream:
        fields = list(dict.fromkeys(k for row in rows for k in row))
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def scores(model, split):
    with np.load(SCORE/f'{model}_{split}.npz', allow_pickle=False) as saved:
        return dict(saved)


def frame_stats(mask, fg, bg, valid):
    total = lambda x: x.sum(axis=-1,dtype=np.float64)
    tp = total(fg*mask)
    fp = total(bg*mask)
    fn = total(fg)-tp
    tn = total(bg)-fp
    return np.stack([tp,fp,fn,tn,total(valid)], axis=-1)


def summarize(counts):
    tp,fp,fn,tn,n = counts
    return dict(fg_recall=ratio(tp,tp+fn), fg_precision=ratio(tp,tp+fp),
                fg_iou=ratio(tp,tp+fp+fn), bg_precision=ratio(tn,tn+fn),
                bg_recall=ratio(tn,tn+fp), bg_iou=ratio(tn,tn+fn+fp),
                bg_coverage=ratio(tn+fn,n), correct_bg_mass_fraction=ratio(tn,n))


class Targets:
    def __init__(self, arrays, ix):
        self.valid = np.asarray(arrays['valid_fp16'][ix], np.float32)
        y = np.asarray(arrays['task_targets_fp16'][ix], np.float32)
        self.fg = self.valid*y
        self.bg = self.valid*(1-y)
        self.binary_y = y>=.5
        self.role = np.asarray(arrays['roles_fp16'][ix], np.float32)*self.valid[:,None]
        self.role_mass = self.role.sum(-1)
        self.normalized_role = self.role/np.maximum(self.role_mass[:,:,None],1e-12)
        self.instances = (np.asarray(arrays['instance_targets_fp16'][ix], np.float32)
                          *self.valid[:,None])
        self.instance_roles = np.asarray(arrays['instance_roles'][ix])
        self.instance_query = np.asarray(arrays['instance_query_ids'][ix])
        complete = np.asarray(arrays['instance_valid'][ix],bool)&self.instances.any(-1)
        self.instance_rows, self.instance_cols = np.where(complete & np.isin(self.instance_roles,[0,1,2]))
        self.instance_cells = self.instances[self.instance_rows,self.instance_cols]>0
        self.query_valid = np.asarray(arrays['query_valid'][ix],bool)
        self.query_role = np.asarray(arrays['query_role_ids'][ix])

    def evaluate(self, mask, all_metrics=False):
        counts = frame_stats(mask,self.fg,self.bg,self.valid)
        out = summarize(counts.sum(0,dtype=np.float64))
        weights = self.role_mass
        by_frame = np.einsum('brp,bp->br',self.normalized_role,mask)
        for col,name in enumerate(ROLES):
            visible = weights[:,col]>0
            out[f'{name}_mean_recall'] = float(by_frame[visible,col].mean()) if visible.any() else None
            out[f'{name}_pooled_recall'] = ratio((by_frame[:,col]*weights[:,col]).sum(),weights[:,col].sum())
            out[f'{name}_visible_frames'] = int(visible.sum())
        misses = ~(mask[self.instance_rows]&self.instance_cells).any(-1)
        out['union_complete_misses'] = int(misses.sum())
        roles = self.instance_roles[self.instance_rows,self.instance_cols]
        for i,name in enumerate(ROLES[:3]):
            out[f'{name}_union_misses'] = int((misses&(roles==i)).sum())
        if all_metrics:
            valid = self.valid>.5
            binary = frame_stats(mask,self.binary_y&valid,~self.binary_y&valid,valid)
            out.update({f'binary_{k}':v for k,v in summarize(binary.sum(0)).items()})
            per = [summarize(row) for row in counts]
            for k in per[0]:
                values = [row[k] for row in per if row[k] is not None]
                out[f'frame_mean_{k}'] = float(np.mean(values)) if values else None
        return out

    def query_max(self, maps, subset=None):
        valid = self.query_valid if subset is None else self.query_valid & subset
        return np.where(valid[:,:,None], maps, -np.inf).max(1)

    def instance_query_stats(self, maps, mask, manip_threshold, other_threshold):
        ir,ic=self.instance_rows,self.instance_cols
        q=self.instance_query[ir,ic]
        matched=(q>=0)&self.query_valid[ir,np.maximum(q,0)]
        query=np.maximum(q,0)
        level=np.where(self.query_role[ir,query]==0,manip_threshold,other_threshold)
        w=self.instances[ir,ic]
        own=(maps[ir,query]>=level[:,None])&matched[:,None]
        own_mass=np.sum(w*own,axis=-1)
        union_mass=np.sum(w*mask[ir],axis=-1)
        area=w.sum(-1)
        result={}
        for ri,name in enumerate(ROLES[:3]):
            sel=self.instance_roles[ir,ic]==ri
            scored=sel&matched
            result[f'{name}_valid_instances']=int(sel.sum())
            result[f'{name}_unmatched_instances']=int((sel&~matched).sum())
            result[f'{name}_own_query_misses']=int((scored&(own_mass==0)).sum())
            result[f'{name}_own_query_recall']=ratio(own_mass[scored].sum(),area[scored].sum())
            result[f'{name}_instance_union_recall']=ratio(union_mass[sel].sum(),area[sel].sum())
        return result


def calibrate(dev, target):
    maps = dev['raw']
    global_map = target.query_max(maps)
    manip = target.query_role==0
    manip_score = target.query_max(maps,manip)
    other_score = target.query_max(maps,~manip)
    global_rows, role_rows = [], []
    for t in np.arange(350, 551)/1000:
        mask=global_map>=t
        global_rows.append(dict(manip_threshold=t,other_threshold=t,**target.evaluate(mask),
                                **target.instance_query_stats(maps,mask,t,t)))
    for other in (.419,.424,.429,.434,.439):
        for m in np.arange(360, 431, 2)/1000:
            mask=(manip_score>=m)|(other_score>=other)
            role_rows.append(dict(manip_threshold=m,other_threshold=other,**target.evaluate(mask),
                                  **target.instance_query_stats(maps,mask,m,other)))
    csv_write(OUT/'conservative_threshold_sweep.csv',global_rows)
    csv_write(OUT/'role_specific_threshold_sweep.csv',role_rows)
    choices = {}
    for mode, rows in [('global',global_rows),('role_specific',role_rows)]:
        for g in (.98,.985,.99,.995):
            feasible = [r for r in rows if all(r[k] is not None and r[k]>=v for k,v in FLOORS.items())
                        and r['manipulated_object_mean_recall']>=g]
            rank = lambda r:(r['bg_coverage'],-r['manipulated_object_union_misses'],r['manipulated_object_mean_recall'])
            choices[f'{mode}_{g}'] = {'feasible_count':len(feasible),'maximum_coverage':max(feasible,key=rank,default=None),
                'maximum_coverage_zero_manipulated_misses':max((r for r in feasible if r['manipulated_object_union_misses']==0),key=rank,default=None),
                'maximum_coverage_zero_relevant_misses':max((r for r in feasible if r['union_complete_misses']==0),key=rank,default=None),
                'maximum_coverage_zero_manipulated_own_misses':max((r for r in feasible if r['manipulated_object_own_query_misses']==0),key=rank,default=None)}
    # Fixed deployment candidate rule shared by both search spaces.
    chosen = {}
    for mode in ('global','role_specific'):
        for g in (.995,.99,.985,.98):
            result = choices[f'{mode}_{g}']['maximum_coverage']
            if result is not None:
                chosen[mode] = dict(target=g,**result)
                break
    payload = {'schema_version':2,'selection_split':'development', 'development_rows':len(maps),
               'floors':FLOORS,'development_options':choices,'frozen':chosen}
    frozen_file=OUT/'calibration_frozen.json'
    if frozen_file.is_file():
        old=json.loads(frozen_file.read_text())['frozen']
        key=lambda x:{mode:(r['manip_threshold'],r['other_threshold']) for mode,r in x.items()}
        if key(old)!=key(chosen):raise RuntimeError('Metrics audit would change previously frozen thresholds')
    train.atomic_json(OUT/'calibration_frozen.json',payload)
    return payload


def repair_annotations(target):
    path = OUT/'annotation_validation.json'
    audit = json.loads(path.read_text())
    audit['development_role_floor_counter_correction'] = (
        'prepare.py looked up plural reporting keys in a singular role dictionary. '
        'Counts are recomputed from aligned cached role occupancy times valid mass. '
        'Training used the singular channels directly.')
    for i,(key,name) in enumerate(zip(('manipulated_objects','destination_objects','task_relevant_fixtures'),ROLES[:3])):
        visible = target.role_mass[:,i]>0
        audit['development_role_floor_measurability'][key] = dict(metric_role=name,
            measurable=bool(visible.any()), development_visible_rows=int(visible.sum()),
            valid_fractional_patch_mass=float(target.role_mass[:,i].sum()))
    train.atomic_json(path,audit)


def main():
    arrays = train.load_arrays()
    dev = scores('epoch26','development')
    target = Targets(arrays,dev['indices'])
    repair_annotations(target)
    path = OUT/'calibration_frozen.json'
    payload = json.loads(path.read_text()) if path.exists() else {}
    if payload.get('schema_version')!=2:payload=calibrate(dev,target)
    prior = json.loads((OUT/'summary.json').read_text())
    names = dict(e2='original_block__e2_mlp',epoch26='adapted_block__expanded_mlp',
                 adapted_e2='adapted_block__e2_mlp',original_expanded='original_block__expanded_mlp')
    rows, drift = [], []
    extra = ('epoch30','previous_e3','openvla_original')
    extra_thresholds = {}
    for name in extra:
        raw_file = SCORE/f'{name}_development.npz'
        if raw_file.exists():
            model_dev = scores(name,'development')
            ix=dev['indices']
            selected = train.select_operating({**model_dev,
                 'query_raw':model_dev['raw'],'query_clean':model_dev['clean'],
                 'query_valid':target.query_valid,'query_role_ids':target.query_role,
                 'instances':np.asarray(arrays['instance_targets_fp16'][ix]),
                 'instance_valid':np.asarray(arrays['instance_valid'][ix]),
                 'instance_roles':target.instance_roles,'instance_query_ids':target.instance_query,
                 'raw':target.query_max(model_dev['raw']),
                 'clean':target.query_max(model_dev['clean']), 'task':np.asarray(arrays['task_targets_fp16'][dev['indices']]),
                 'valid':target.valid,'roles':np.asarray(arrays['roles_fp16'][dev['indices']])})
            extra_thresholds[name] = {key:v['threshold'] for key,v in selected.items()}
    for split in SPLITS:
        for name in (*names,*extra,'epoch10','epoch20'):
            if not (SCORE/f'{name}_{split}.npz').exists(): continue
            maps = scores(name,split)
            labels = Targets(arrays,maps['indices'])
            d = maps['drift']
            for role,w in [('all_valid',labels.valid), *[(n,labels.role[:,j]) for j,n in enumerate(ROLES)]]:
                select = w>0
                if not select.any():continue
                mean = np.average(d[select],weights=w[select])
                q = np.quantile(d[select],[.1,.5,.9,.99])
                drift.append(dict(model=name,split=split,role=role,patches=int(select.sum()),
                   weighted_mean_cosine_similarity=1-mean,weighted_mean_cosine_distance=mean,
                   p10=float(q[0]),median=float(q[1]),p90=float(q[2]),p99=float(q[3])))
            if name not in (*names,*extra):continue
            thresholds = ({kind:r['threshold'] for kind,r in prior['combinations'][names[name]]['development_frozen_thresholds'].items()}
                if name in names else extra_thresholds[name])
            for kind,threshold in thresholds.items():
                mask = labels.query_max(maps[kind])>=threshold
                rows.append(dict(split=split,model=name,map=kind,threshold=threshold,n=len(mask),
                                 **labels.evaluate(mask,True),**labels.instance_query_stats(maps[kind],mask,threshold,threshold)))
            if name=='epoch26':
                for mode,opt in payload['frozen'].items():
                    manip = labels.query_role==0
                    mask = ((labels.query_max(maps['raw'],manip)>=opt['manip_threshold'])|
                            (labels.query_max(maps['raw'],~manip)>=opt['other_threshold']))
                    rows.append(dict(split=split,model=mode,map='raw',threshold=opt['other_threshold'],
                                     manip_threshold=opt['manip_threshold'],n=len(mask),**labels.evaluate(mask,True),
                                     **labels.instance_query_stats(maps['raw'],mask,opt['manip_threshold'],opt['other_threshold'])))
    csv_write(OUT/'consolidated_evaluation_metrics.csv',rows)
    csv_write(OUT/'demonstration_holdout_metrics.csv',[row for row in rows if row['split']=='demo_holdout'])
    csv_write(OUT/'feature_drift_metrics.csv',drift)
    payload['evaluations'] = [r for r in rows if r['model'] in ('e2','epoch26','global','role_specific')]
    train.atomic_json(OUT/'calibration_comparison.json',payload)


if __name__=='__main__':
    main()
