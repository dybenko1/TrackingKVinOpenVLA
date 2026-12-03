"""Render audited binary masks and enumerate own-query and union misses."""
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

import train
from completion_metrics import OUT, SCORE, ROLES, Targets, csv_write, frame_stats, scores, summarize

GALLERY=OUT/'visual_evaluation'
FIG=GALLERY/'figures'
FONT_PATH='/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf'
def font(size):
    try:
        return ImageFont.truetype(FONT_PATH,size)
    except OSError:
        return ImageFont.load_default(size=size)


FONT=font(15)
SMALL=font(13)
COLORS=np.array([[18,120,70],[219,43,53],[242,199,39],[50,130,238],[75,75,75]],np.uint8)


def pct(v):
    return 'n/a' if v is None or not np.isfinite(v) else f'{v:.1%}'


def upscale(x):
    return np.repeat(np.repeat(np.asarray(x).reshape(16,16),14,axis=0),14,axis=1)


def panel(path,rgb,y,v,images,title,subtitle,highlight=None):
    rgb=np.asarray(Image.fromarray(rgb).resize((224,224),Image.Resampling.BICUBIC))
    truth=y>=.5
    columns=[('Oracle',truth,'Reference: occupancy >= 0.5'),*images]
    width=224
    top=106
    canvas=Image.new('RGB',(width*(len(columns)+1), top+4*width),'#111827')
    d=ImageDraw.Draw(canvas)
    d.text((8,8),title,font=FONT,fill='white')
    d.text((8,28),subtitle,font=SMALL,fill='white')
    d.text((8,65),'Original RGB',font=FONT,fill='white')
    canvas.paste(Image.fromarray(rgb),(0,top))
    if highlight is not None:
        grid=np.asarray(highlight).reshape(16,16)
        for row,col in zip(*np.where(grid)):
            left,upper=14*col,top+14*row
            d.rectangle((left,upper,left+13,upper+13),outline='white',width=2)
        d.text((5,86),'White outline: missed query object',font=SMALL,fill='white')
    for i,(label,mask,description) in enumerate(columns,1):
        x=i*width
        d.text((x+4,47),label,font=FONT,fill='white')
        d.text((x+4,67),description,font=SMALL,fill='white')
        full=upscale(mask)
        error=np.where(v>.5,np.where(truth,np.where(mask,3,1),np.where(mask,2,0)),4)
        clr=COLORS[upscale(error)]
        overlay=np.asarray(np.round(.43*rgb+.57*clr),np.uint8)
        for row,image in enumerate((rgb*full[:,:,None],rgb*~full[:,:,None],
                                    np.repeat((255*full).astype(np.uint8)[:,:,None],3,axis=2),overlay)):
            canvas.paste(Image.fromarray(image),(x,top+width*row))
    for i,label in enumerate(('Foreground only','Background only','Binary mask','Error overlay')):
        d.text((8,top+i*width+(0 if i else width-24)),label,font=FONT,fill='white',stroke_width=2,stroke_fill='black')
    path.parent.mkdir(parents=True,exist_ok=True)
    canvas.save(path,optimize=True)


def metrics_line(mask,y,v,roles=None):
    m=summarize(frame_stats(mask,y*v,(1-y)*v,v))
    line=f"FR {pct(m['fg_recall'])} BP {pct(m['bg_precision'])} BC {pct(m['bg_coverage'])}"
    if roles is not None:
        results=[]
        for role in roles:
            results.append(pct(float((role*mask).sum()/role.sum())) if role is not None and role.sum()>0 else 'n/a')
        line+=f'\nManip recall {results[0]}  Dest recall {results[1]}'
    return line


def query_panel(path, rgb, target_rows, maps, qvalid, qr, threshold, union, queries, uid):
    rgb=np.asarray(Image.fromarray(rgb).resize((224,224),Image.Resampling.BICUBIC))
    ids=np.flatnonzero(qvalid)
    canvas=Image.new('RGB',(224*5,52+248*len(ids)),'#111827')
    d=ImageDraw.Draw(canvas)
    d.text((8,10),uid,font=FONT,fill='white')
    for j,k in enumerate(ids):
        gt=target_rows[k]
        prop=maps[k]
        own=prop>=threshold
        mass=float(gt.sum())
        own_recall=float((own*gt).sum()/mass) if mass else None
        own_precision=float((own*gt).sum()/own.sum()) if own.any() else None
        union_recall=float((union*gt).sum()/mass) if mass else None
        label=f"{ROLES[qr[k]] if 0<=qr[k]<len(ROLES) else 'unmapped'} / {queries[k]['phrase']}   own R {pct(own_recall)} P {pct(own_precision)}   union R {pct(union_recall)}"
        d.text((8,43+j*248),label,font=SMALL,fill='white')
        color=np.stack([prop,np.zeros_like(prop),1-prop],-1)
        pictures=(rgb,rgb*upscale(gt>=.5)[:,:,None],upscale_rgb(color),
                  rgb*upscale(own)[:,:,None],rgb*upscale(union)[:,:,None])
        for i,im in enumerate(pictures):canvas.paste(Image.fromarray(im),(i*224,62+j*248))
    path.parent.mkdir(parents=True,exist_ok=True)
    canvas.save(path,optimize=True)


def upscale_rgb(a):
    a=(np.clip(a,0,1).reshape(16,16,3)*255).astype(np.uint8)
    return np.repeat(np.repeat(a,14,axis=0),14,axis=1)


def case_select(groups, n=12):
    # Retain task coverage first, then nearest to low/median/high rank.
    groups={key:sorted(items,key=lambda x:(x[0],x[1])) for key,items in groups.items()}
    result=[]
    while len(result)<n and any(groups.values()):
        for i,key in enumerate(sorted(groups)):
            items=groups[key]
            if len(result)==n:break
            if not items:continue
            pick=(0,len(items)//2,len(items)-1)[(i+len(result)//max(1,len(groups)))%3]
            result.append(items.pop(pick)[1])
    return result


def main():
    arrays=train.load_arrays()
    records=json.loads((train.CACHE/'records.json').read_text())
    prior=json.loads((OUT/'summary.json').read_text())['combinations']
    cal=json.loads((OUT/'calibration_frozen.json').read_text())['frozen']
    thresholds={'e2':prior['original_block__e2_mlp']['final']['raw']['threshold'],
                'epoch26':.429,'adapted_e2':prior['adapted_block__e2_mlp']['final']['raw']['threshold'],
                'original_expanded':prior['original_block__expanded_mlp']['final']['raw']['threshold']}
    import csv
    with (OUT/'consolidated_evaluation_metrics.csv').open() as s:
        thresholds['previous_e3']=float(next(r['threshold'] for r in csv.DictReader(s)
                                           if r['model']=='previous_e3' and r['map']=='raw'))
    manifest=[]
    links=defaultdict(list)
    failures=[]
    strat=defaultdict(Counter)
    for split in ('demo_holdout','task_disjoint'):
        pred={name:scores(name,split) for name in thresholds}
        ix=pred['epoch26']['indices']
        target=Targets(arrays,ix)
        score_union={n:target.query_max(v['raw']) for n,v in pred.items()}
        masks={n:score_union[n]>=t for n,t in thresholds.items()}
        for mode,cfg in cal.items():
            m=target.query_role==0
            raw=pred['epoch26']['raw']
            masks[mode]=((target.query_max(raw,m)>=cfg['manip_threshold'])|
                         (target.query_max(raw,~m)>=cfg['other_threshold']))
        groups=defaultdict(list)
        for b,gidx in enumerate(ix):
            rec=records[gidx]
            rank=(target.fg[b]*masks['epoch26'][b]).sum()/max(1e-12,target.fg[b].sum())
            groups[rec['task_id']].append((rank,b))
        chosen=case_select(groups)
        if split=='task_disjoint':
            for b,j in zip(target.instance_rows,target.instance_cols):
                role=int(target.instance_roles[b,j])
                if role not in (0,1):continue
                rec=records[ix[b]]
                instance=next(x for x in rec['instance_annotations'] if x['instance_index']==j)
                q=int(target.instance_query[b,j]);w=target.instances[b,j];cells=w>0
                mass=float(w.sum());area=int(instance.get('visible_pixel_count',0))
                size='small' if mass<4 else 'medium' if mass<16 else 'large'
                own={};union={}
                for name in thresholds:
                    own[name]=float((w*(pred[name]['raw'][b,q]>=thresholds[name])).sum()/mass) if q>=0 else None
                    union[name]=float((w*masks[name][b]).sum()/mass)
                    for field,value in [('task',rec['task_id']),('demo',rec['task_id']+'/'+rec['demo']),
                           ('category',instance['canonical_object_type']),('size',size),('occupied_cells',int(cells.sum())),
                           ('mixed_patch',bool(np.any((target.instances[b]>0).sum(0)[cells]>1)))]:
                        bucket=strat[(name,ROLES[role],field,str(value))]
                        bucket.update(n=1,own_misses=int(own[name]==0),union_misses=int(union[name]==0),unmatched=int(q<0))
                        bucket.update(own_recall_sum=own[name] or 0,union_recall_sum=union[name])
                if not any(own[n]==0 or union[n]==0 for n in ('e2','epoch26')) and q>=0:continue
                union_q=np.where(target.query_valid[b,:,None],pred['epoch26']['raw'][b],-np.inf).argmax(0)
                winner=Counter({int(i):float(w[union_q==i].sum()) for i in np.unique(union_q[cells])}).most_common(1)[0][0]
                query=pred['epoch26']['raw'][b,q] if q>=0 else None
                e2_query=pred['e2']['raw'][b,q] if q>=0 else None
                robot=target.role[b,5]>0
                failures.append(dict(row_index=int(ix[b]),instance_index=int(j),uid=rec['uid'],task_id=rec['task_id'],demo=rec['demo'],
                        frame=rec['frame_index'],instance=instance['canonical_instance_id'],role=ROLES[role],
                        category=instance['canonical_object_type'],query=rec['queries'][q]['phrase'] if q>=0 else None,
                        visible_pixels=area,patch_mass=mass,occupied_cells=int(cells.sum()),size=size,
                        score_max=float(query[cells].max()) if query is not None else None,
                        score_mean=float(np.average(query[cells],weights=w[cells])) if query is not None else None,
                        e2_score_max=float(e2_query[cells].max()) if e2_query is not None else None,
                        e2_score_mean=float(np.average(e2_query[cells],weights=w[cells])) if e2_query is not None else None,
                        dominant_query=rec['queries'][winner]['phrase'],complete_union_recovery_threshold=float(score_union['epoch26'][b,cells].max()),
                        shared_gripper_patch=bool((cells&robot).any()),mixed_patch=bool(np.any((target.instances[b]>0).sum(0)[cells]>1)),
                        contact_or_occlusion='unverified; shared patch is not physical contact',
                        **{n+'_own_recall':x for n,x in own.items()},**{n+'_union_recall':x for n,x in union.items()},
                        **{n+'_union_recall':float((w*masks[n][b]).sum()/mass) for n in cal}))
            # Same RGB is rendered once per failure group even when multiple instances fail.
        failure_groups=defaultdict(set)
        if split=='task_disjoint':
            local={int(row):b for b,row in enumerate(ix)}
            for f in failures:
                failure_groups[local[f['row_index']]].add(f['role'])
        requests=[(b,'paired_comparisons') for b in chosen]
        requests.extend((b,'threshold_comparisons') for b in chosen[::3])
        requests.extend((b,'manipulated_object_failures' if role==ROLES[0] else 'destination_failures')
                        for b,roles in failure_groups.items() for role in roles)
        for b,which in requests:
            rec=records[ix[b]];rgb=np.asarray(Image.open(rec['image_path']).convert('RGB'));uid=rec['uid']
            y=np.asarray(arrays['task_targets_fp16'][ix[b]],float);v=target.valid[b]
            name=f'{split}_{int(ix[b])}.png'
            ms=('e2','epoch26',*cal) if which=='threshold_comparisons' else ('e2','previous_e3','epoch26')
            images=[]
            for n in ms:
                desc=metrics_line(masks[n][b],y,v,target.role[b,:2])
                op=f'{thresholds[n]:.3f}' if n in thresholds else f"{cal[n]['manip_threshold']:.3f}/{cal[n]['other_threshold']:.3f}"
                images.append((f'{n} RAW {op}',masks[n][b],desc))
            path=FIG/which/name
            focus=ROLES[0] if which=='manipulated_object_failures' else ROLES[1] if which=='destination_failures' else None
            occupied=[target.instances[b,f['instance_index']]>0 for f in failures
                      if focus is not None and f['row_index']==int(ix[b]) and f['role']==focus]
            highlight=np.logical_or.reduce(occupied) if occupied else None
            panel(path,rgb,y,v,images,uid,'Green: correct BG | Red: missed FG | Yellow: excess FG | Blue: protected FG',highlight)
            links[which].append(path.relative_to(GALLERY).as_posix())
            manifest.append({'split':split,'uid':uid,'task_id':rec['task_id'],'demo':rec['demo'],
                             'frame':rec['frame_index'],'rgb_sha256':rec['rgb_sha256'],'figure':str(path.relative_to(GALLERY))})
        for b in chosen[::2]:
            rec=records[ix[b]]
            path=FIG/'individual_queries'/f'{split}_{int(ix[b])}.png'
            query_panel(path,np.asarray(Image.open(rec['image_path']).convert('RGB')),
                np.asarray(arrays['query_targets_fp16'][ix[b]],float)*target.valid[b][None],
                pred['epoch26']['raw'][b],target.query_valid[b],target.query_role[b],.429,
                masks['epoch26'][b],rec['queries'],rec['uid'])
            links['individual_queries'].append(path.relative_to(GALLERY).as_posix())
    for prefix,split in [('historical','historical_benchmark'),('holdout','previous_holdout')]:
        groups=defaultdict(list)
        for f in sorted(SCORE.glob(f'legacy_{prefix}_*.npz')):
            with np.load(f,allow_pickle=False) as z:
                meta=json.loads(str(z['meta']))
                if meta['split']=='development':continue
                ys=z['y'];vs=z['valid'];predictions=z['epoch26_raw'].max(1)>=.429
                for b,(y,v,pred) in enumerate(zip(ys,vs,predictions)):
                    rank=summarize(frame_stats(pred,y*v,(1-y)*v,v))['fg_recall']
                    groups[meta['task_id']].append((rank or 0,(f,b)))
        with (OUT/f'{split}_per_frame.csv').open() as f:
            tau={r['model']:float(r['threshold']) for r in csv.DictReader(f)
                 if r['map']=='raw' and r['operating_point']=='frozen_source'}
        for f,b in case_select(groups):
            with np.load(f,allow_pickle=False) as z:
                meta=json.loads(str(z['meta']))
                y=z['y'][b];v=z['valid'][b];rgb=z['rgb'][b]
                from completion_legacy_detail import role_pairs
                legacy_roles={role:mask[b]*v for role,mask in role_pairs(z,meta,json.loads(str(z['queries'])))}
                images=[]
                for n in ('e2','previous_e3','epoch26'):
                    mask=z[n+'_raw'][b].max(0)>=tau[n]
                    images.append((f'{n} RAW {tau[n]:.3f}',mask,metrics_line(mask,y,v,
                        [legacy_roles.get(role) for role in ROLES[:2]])))
                frame=int(z['frames'][b]);uid=f"{meta['task_id']} / {meta['demo']} / {frame}"
                path=FIG/'paired_comparisons'/f'{split}_{f.stem}_{frame:03}.png'
                panel(path,rgb,y,v,images,uid,'Historical oracle. Green correct BG | Red missed FG | Yellow excess FG | Blue protected FG')
                links['paired_comparisons'].append(path.relative_to(GALLERY).as_posix())
                manifest.append(dict(split=split,uid=uid,task_id=meta['task_id'],demo=meta['demo'],frame=frame,
                    rgb_sha256=hashlib.sha256(rgb.tobytes()).hexdigest(),figure=str(path.relative_to(GALLERY))))
    csv_write(OUT/'failure_analysis.csv',failures)
    csv_write(OUT/'object_size_stratified_metrics.csv',
              [dict(model=k[0],role=k[1],dimension=k[2],stratum=k[3],**v,
                    mean_instance_own_recall=v['own_recall_sum']/(v['n']-v['unmatched']) if v['n']>v['unmatched'] else None,
                    mean_instance_union_recall=v['union_recall_sum']/v['n']) for k,v in sorted(strat.items())])
    csv_write(GALLERY/'gallery_manifest.csv',manifest)
    lines=['# Paired RGB visual audit','','Rows show binary native patches with nearest-neighbor display. Binary oracle uses 50% occupancy. Numeric summaries use fractional occupancy.',
           'Green = correct background, red = missed foreground, yellow = excess foreground, blue = correct foreground.','']
    for key,values in links.items():
        lines.extend(['## '+key.replace('_',' ').capitalize(),''])
        for path in values:
            assert (GALLERY/path).is_file()
            lines.append(f'[<img src="{path}" width="260">]({path})')
        lines.append('')
    (GALLERY/'README.md').write_text('\n'.join(lines)+'\n')
    (GALLERY/'gallery_version.json').write_text(json.dumps({'version':2,'paired_panels':48})+'\n')
    notes=['# Complete object misses','',
           'Published misses use the matching query. A union miss requires zero occupied patches protected by any query. Visible but unmatched instances are retained separately.',
           'Contact, occlusion and manipulation phase are not determined from patch overlap. Shared gripper patches are reported as a geometric diagnostic.','']
    for model in ('e2','epoch26'):
        for role in ROLES[:2]:
            rows=[r for r in failures if r['role']==role]
            total=sum(v['n'] for k,v in strat.items() if k[0]==model and k[1]==role and k[2]=='size')
            own=[r for r in rows if r[model+'_own_recall']==0]
            union=[r for r in rows if r[model+'_union_recall']==0]
            tasks=Counter(r['task_id'] for r in own)
            notes.append(f'- {model} {role}: {len(own)}/{total} scored own-query misses, {len(union)}/{total} union misses; own-query misses by task: {dict(tasks)}.')
    notes.extend(['','[Failure table](failure_analysis.csv) · [Stratification and denominators](object_size_stratified_metrics.csv) · [Paired gallery](visual_evaluation/README.md)'])
    (OUT/'failure_analysis_report.md').write_text('\n'.join(notes)+'\n')


if __name__=='__main__':main()
