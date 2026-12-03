"""Additional legacy comparisons using saved score arrays without model inference."""
from collections import defaultdict
import csv
import json
import numpy as np

from completion_metrics import OUT, SCORE, csv_write, frame_stats, summarize

ROLE_ALIASES={'manipulated_objects':'manipulated_object','destination_objects':'destination_object',
              'task_relevant_fixtures':'task_fixture','robot_arm':'robot_arm','robot_gripper':'robot_gripper',
              'robot_mount':'robot_mount','context_objects':'context_object'}


def role_pairs(z, meta, queries):
    if 'roles' in z:
        return [(ROLE_ALIASES.get(role,role),z['roles'][:,k])
                for k,role in enumerate(meta['role_keys'])]
    masks=z['query_gt']
    by_role=defaultdict(list)
    for k,q in enumerate(queries):
        keys=q.get('gt_keys',[])
        if len(keys)==1:
            by_role[ROLE_ALIASES.get(keys[0],keys[0])].append(masks[:,k])
    return [(role,np.maximum.reduce(masks)) for role,masks in sorted(by_role.items())]


def update_legacy():
    calibration=json.loads((OUT/'calibration_frozen.json').read_text())['frozen']
    task_demo=[]
    detailed=[]
    for prefix,split in [('historical','historical_benchmark'),('holdout','previous_holdout')]:
        file=OUT/f'{split}_metrics.csv'
        with (OUT/f'{split}_per_frame.csv').open() as stream:
            old=list({(r['model'],r['map'],r['operating_point']):r for r in csv.DictReader(stream)}.values())
        packed=defaultdict(list)
        for path in sorted(SCORE.glob(f'legacy_{prefix}_*.npz')):
            with np.load(path,allow_pickle=False) as z:
                meta=json.loads(str(z['meta']))
                queries=json.loads(str(z['queries']))
                if meta['split']=='development':continue
                y=np.asarray(z['y'],np.float32)
                v=np.asarray(z['valid'],np.float32)
                roi=role_pairs(z,meta,queries)
                masks={}
                for r in old:
                    model,kind,setting=r['model'],r['map'],r['operating_point']
                    k=f'{model}_{kind}'
                    if k not in z:continue
                    t=float(r['threshold'])
                    maps=z[k]
                    masks[(model,kind,setting,t,None)]=(maps.max(1)>=t,maps>=t)
                for mode,levels in calibration.items():
                    t=levels['other_threshold'];mt=levels['manip_threshold']
                    qmask=z['epoch26_raw']>=np.array([mt if q['role']=='manipulated_object' else t for q in queries])[None,:,None]
                    masks[(mode,'raw','expanded_frozen',t,mt)]=(qmask.any(1),qmask)
                masks[('oracle','raw','binary_occupancy_reference',.5,None)]=(y>=.5,None)
                for setting,(pred,qmask) in masks.items():
                    model,kind,protocol,t,mt=setting
                    c=frame_stats(pred,y*v,(1-y)*v,v)
                    b=frame_stats(pred,(y>=.5)&(v>.5),(y<.5)&(v>.5),v>.5)
                    packed[setting].append((c,b))
                    task_demo.append(dict(split=split,model=model,map=kind,operating_point=protocol,
                         suite=meta['suite'],task_id=meta['task_id'],demo=meta['demo'],n=len(c),
                         **summarize(c.sum(0))))
                    for role,gt in roi:
                        gt=gt*v
                        area=gt.sum(1)
                        keep=area>0
                        part=(gt*pred).sum(1)
                        if keep.any():
                            detailed.append(dict(split=split,model=model,map=kind,operating_point=protocol,
                                metric='role_union',role=role,suite=meta['suite'],task_id=meta['task_id'],demo=meta['demo'],
                                visible_frames=int(keep.sum()),occupied_mass=float(area.sum()),covered_mass=float(part.sum()),
                                pooled_recall=float(part.sum()/area.sum()),mean_visible_recall=float(np.mean(part[keep]/area[keep])),
                                zero_protection_visible_frames=int(np.sum(keep&(part==0)))))
                    if qmask is None or 'query_gt' not in z:continue
                    for q,info in enumerate(queries):
                        gt=z['query_gt'][:,q]*v
                        area=gt.sum(1)
                        keep=area>0
                        part=(gt*qmask[:,q]).sum(1)
                        if keep.any():
                            detailed.append(dict(split=split,model=model,map=kind,operating_point=protocol,
                               metric='own_query',role=info['role'],query=info['phrase'],suite=meta['suite'],
                               task_id=meta['task_id'],demo=meta['demo'],visible_frames=int(keep.sum()),
                               occupied_mass=float(area.sum()),covered_mass=float(part.sum()),
                               pooled_recall=float(part.sum()/area.sum()),mean_visible_recall=float(np.mean(part[keep]/area[keep])),
                               zero_protection_visible_frames=int(np.sum(keep&(part==0)))))
        new=[]
        for (model,kind,setting,t,mt),parts in packed.items():
            c=np.concatenate([x[0] for x in parts]);b=np.concatenate([x[1] for x in parts])
            per=[summarize(row) for row in c]
            avg={f'frame_mean_{k}':float(np.mean([r[k] for r in per if r[k] is not None]))
                 for k in per[0] if any(r[k] is not None for r in per)}
            new.append(dict(split=split,model=model,map=kind,operating_point=setting,threshold=t,
                           manip_threshold=mt,n=len(c),**summarize(c.sum(0)),
                           **{f'binary_{k}':v for k,v in summarize(b.sum(0)).items()},**avg))
        csv_write(file,new)
    csv_write(OUT/'legacy_role_diagnostics.csv',detailed)
    csv_write(OUT/'legacy_task_demo_metrics.csv',task_demo)


if __name__=='__main__':update_legacy()
