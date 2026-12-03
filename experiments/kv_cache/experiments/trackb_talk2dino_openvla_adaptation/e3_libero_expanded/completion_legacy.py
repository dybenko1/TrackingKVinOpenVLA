"""Evaluate historical observations using their original oracle and query lists."""
import copy
import importlib.util
import json
import sys

import numpy as np
import torch

import train
from completion_metrics import SCORE, OUT, csv_write, frame_stats, summarize
from completion_scores import save_maps


def legacy_module():
    path=__import__('pathlib').Path(__file__).resolve().parents[1]/'evaluate_final.py'
    spec=importlib.util.spec_from_file_location('e3_legacy_reference',path)
    source=importlib.util.module_from_spec(spec)
    sys.modules[spec.name]=source
    spec.loader.exec_module(source)
    return source


def ops(calibration, model, kind):
    return calibration['combinations'][model]['development_frozen_thresholds'][kind]['threshold']


def main():
    old=legacy_module()
    native,runner=old.setup()
    segments,_,historical_hash=runner.input_segments()
    e2dir=old.CACHE
    legacy_summary=json.loads((old.OUT/'summary.json').read_text())
    calibration=json.loads((OUT/'summary.json').read_text())
    e1=json.loads((old.OUT/'E1_calibration.json').read_text())['calibration']
    device=torch.device('cuda')
    _,_,original,norm,e2,_=train.init_models(device)
    clip,_=native.load_clip_tower(device)
    previous_path=e2dir/'checkpoints/e3/best_block24_projection.pt'
    previous=torch.load(previous_path,map_location='cpu',weights_only=False)
    expanded=torch.load(train.CACHE/'checkpoints/best_development.pt',map_location='cpu',weights_only=False)
    final=torch.load(train.CACHE/'checkpoints/final.pt',map_location='cpu',weights_only=False)
    e2_payload=torch.load(train.E2,map_location='cpu',weights_only=False)
    models={'e2':(original,norm,e2),'openvla_original':(original,norm,native.load_projection(device)[0].float())}
    for name,ck in [('previous_e3',previous),('epoch26',expanded),('epoch30',final)]:
        block,side_norm,projection=map(copy.deepcopy,(original,norm,e2))
        block.load_state_dict(ck['block'] if 'block' in ck else ck['block24'],strict=True)
        if 'block24_norm' in ck:side_norm.load_state_dict(ck['block24_norm'],strict=True)
        projection.load_state_dict(ck['projection'],strict=True)
        models[name]=(block,side_norm,projection)
    models['original_expanded']=(original,norm,models['epoch26'][2])
    models['adapted_e2']=(models['epoch26'][0],norm,e2)
    epoch30_threshold={}
    with (OUT/'consolidated_evaluation_metrics.csv').open() as f:
        import csv
        for row in csv.DictReader(f):
            if row['model']=='epoch30' and row['split']=='development':
                epoch30_threshold[row['map']]=float(row['threshold'])
    development={}
    with torch.inference_mode():
        def infer(tag,src,cache,queries,metadata,baseline=None,extras=None):
            path=SCORE/f'legacy_{tag}.npz'
            if path.exists():return path
            text=old.query_text(queries,clip,native,device,torch)
            z=np.load(cache,allow_pickle=False)
            seq=z['block23_tokens']
            out={**src,'meta':np.asarray(json.dumps(metadata)),'queries':np.asarray(json.dumps(queries))}
            if len(seq)!=len(src['valid']):raise ValueError(f'Feature rows differ for {tag}')
            for name,(block,ln,projector) in models.items():
                block.eval();ln.eval();projector.eval()
                raw,clean=[],[]
                for i in range(0,len(seq),4):
                    if name in ('e2','openvla_original') and 'final_features' in z:
                        patches=torch.as_tensor(z['final_features'][i:i+4],device=device,dtype=torch.float32)
                        attention=torch.as_tensor(z['attention_logits'][i:i+4],device=device,dtype=torch.float32)
                    else:
                        seq_batch=torch.as_tensor(seq[i:i+4],device=device,dtype=torch.float32)
                        b,attention=train.compute_attention(block,seq_batch)
                        patches=ln(b)[:,5:].float()
                    r,c=old.scores(projector,text,patches,attention,torch)
                    raw.append(r.cpu().numpy());clean.append(c.cpu().numpy())
                out[f'{name}_raw']=np.concatenate(raw)
                out[f'{name}_clean']=np.concatenate(clean)
            if baseline:
                with np.load(baseline,allow_pickle=False) as b:
                    for kind in ('raw','clean'):
                        out[f'meta_{kind}']=np.asarray(b[f'a_{kind}'],np.float32)
                        out[f'openvla_original_{kind}']=np.asarray(b[f'b_{kind}'],np.float32)
            if extras:out.update(extras)
            save_maps(path,**out)
            print(f'[LEGACY] {tag} {len(seq)}',flush=True)
            return path
        histor=[]
        for i,seg in enumerate(segments):
            a=seg['arrays']
            slug=old.re.sub(r'[^A-Za-z0-9_-]','_',seg['task_id'])
            histor.append(infer(f'historical_{i:02}',dict(rgb=a['rgb'],y=a['relevant_gt'],valid=a['valid'],
                frames=np.asarray(seg['selected_indices']),roles=a['role_gt']),
                e2dir/'features/benchmark'/f'{slug}.npz',seg['queries'],
                {k:seg[k] for k in ('task_id','suite','demo','split','role_keys','sha256')},
                runner.OUT/'score_maps'/seg['path'].name))
        previous_files=[]
        manifest=json.loads((e2dir/'dataset_manifest.json').read_text())
        for task in manifest['tasks']:
            for rec in task['splits'].get('new_heldout',[]):
                slug=old.re.sub(r'[^A-Za-z0-9_-]','_',task['task_id'])
                with np.load(rec['cache'],allow_pickle=False) as a:
                    previous_files.append(infer(f'holdout_{len(previous_files):02}',
                        dict(rgb=a['rgb'],y=a['relevant'],valid=a['valid'],frames=a['frame_indices'],query_gt=a['gt']),
                        e2dir/'features/new_heldout'/slug/f"{rec['demo']}.npz",json.loads(str(a['queries_json'].item())),
                        dict(task_id=task['task_id'],suite=task['suite'],demo=rec['demo'],split='previous_holdout',
                             hdf5_sha256=rec['source_hdf5_sha256'])))
    def threshold(name,kind):
        if name in ('e2','previous_e3'):
            ck=e2_payload if name=='e2' else previous
            return ck['dev_metrics'][kind]['operating_points']['0.98']['threshold']
        if name=='epoch30':return epoch30_threshold[kind]
        if name=='openvla_original':return e1['B_openvla_final24'][kind]['recall_0.98']['threshold']
        if name=='meta':return e1['A_original_meta_final24'][kind]['recall_0.98']['threshold']
        return ops(calibration,{'epoch26':'adapted_block__expanded_mlp','adapted_e2':'adapted_block__e2_mlp',
                             'original_expanded':'original_block__expanded_mlp'}[name],kind)
    historic_dev=[]
    for f in histor:
        with np.load(f,allow_pickle=False) as z:
            if json.loads(str(z['meta']))['split']=='development':historic_dev.append(dict(z))
    assert sum(len(z['valid']) for z in historic_dev)==30
    for name in (*models,'meta'):
        for kind in ('raw','clean'):
            k=f'{name}_{kind}'
            val=np.concatenate([z['valid'] for z in historic_dev])
            y=np.concatenate([z['y'] for z in historic_dev])
            p=np.concatenate([z[k].max(1) for z in historic_dev])
            curve=[(t,summarize(frame_stats(p>=t,val*y,val*(1-y),val).sum(0))) for t in np.arange(.35,.751,.001)]
            available=[x for x in curve if x[1]['fg_recall']>=.98]
            if available:development[k]=float(max(available,key=lambda x:x[1]['bg_coverage'])[0])
    train.atomic_json(OUT/'historical_threshold_provenance.json',
        dict(manifest_sha256=historical_hash,development_rows=30,prior_protocol=legacy_summary['metrics'],
             historically_calibrated_thresholds=development))
    for split,files,expected in [('historical_benchmark',histor,60),('previous_holdout',previous_files,336)]:
        rows=[]; counts={};binary={};frames=0
        for f in files:
            with np.load(f,allow_pickle=False) as z:
                meta=json.loads(str(z['meta']))
                if meta['split']=='development':continue
                frames+=len(z['valid'])
                y=z['y'];v=z['valid'];bv=v>.5;by=y>=.5
                for name in (*models,'meta'):
                    for kind in ('raw','clean'):
                        k=f'{name}_{kind}'
                        if k not in z:continue
                        p=z[k].max(1)
                        ths={'frozen_source':threshold(name,kind)}
                        if split=='historical_benchmark' and k in development:ths['historical_dev30']=development[k]
                        for setting,th in ths.items():
                            pred=p>=th
                            c=frame_stats(pred,y*v,(1-y)*v,v)
                            b=frame_stats(pred,by&bv,~by&bv,bv)
                            group=(name,kind,setting)
                            counts.setdefault(group,[]).extend(c)
                            binary.setdefault(group,[]).extend(b)
                            for i,frame in enumerate(z['frames']):
                                rows.append(dict(model=name,map=kind,operating_point=setting,threshold=th,
                                   frame=int(frame),**{k:v for k,v in meta.items() if k!='role_keys'},**summarize(c[i])))
        if frames!=expected:raise ValueError((split,frames,expected))
        aggregates=[]
        for (name,kind,setting),c in counts.items():
            binary_values=summarize(np.sum(binary[name,kind,setting],axis=0))
            per=[summarize(row) for row in c]
            means={f'frame_mean_{k}':float(np.mean([x[k] for x in per if x[k] is not None]))
                   for k in per[0] if any(x[k] is not None for x in per)}
            tau=next(row['threshold'] for row in rows if (row['model'],row['map'],row['operating_point'])==(name,kind,setting))
            aggregates.append(dict(split=split,model=name,map=kind,operating_point=setting,threshold=tau,n=len(c),
                **summarize(np.sum(c,axis=0)),**{f'binary_{k}':v for k,v in binary_values.items()},**means))
        csv_write(OUT/f'{split}_metrics.csv',aggregates)
        csv_write(OUT/f'{split}_per_frame.csv',rows)


if __name__=='__main__':main()
