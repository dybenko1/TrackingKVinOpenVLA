"""Development-only checkpoint reselection and independent role protection audit."""
from collections import defaultdict
import csv
import json

import numpy as np
from PIL import Image, ImageDraw

import train
from completion_metrics import OUT, SCORE, ROLES, FLOORS, Targets, csv_write, scores
from completion_visuals import FONT, SMALL, FIG, GALLERY, pct, upscale, metrics_line

LIMITS=(0,.25,.50,.75,.90,.95,.98)
MODELS={'epoch00':'e2','epoch10':'epoch10','epoch20':'epoch20','epoch26':'epoch26','epoch30':'epoch30'}


class RoleAudit:
    def __init__(self, arrays, ix):
        self.labels=Targets(arrays,ix)
        self.w=self.labels.role.astype(np.float64)
        self.areas=self.w.sum(-1)
        self.v=self.labels.valid
        self.iw=np.asarray(arrays['instance_targets_fp16'][ix],np.float32)*self.v[:,None]
        vis=np.asarray(arrays['instance_valid'][ix],bool)&self.iw.any(-1)
        self.bi,self.ii=np.where(vis)
        self.iw=self.iw[self.bi,self.ii].astype(np.float64)
        self.iarea=self.iw.sum(-1)
        self.ir=np.asarray(arrays['instance_roles'][ix])[self.bi,self.ii]
        self.q=np.asarray(arrays['instance_query_ids'][ix])[self.bi,self.ii]
        safe=np.maximum(self.q,0)
        self.qmatched=(self.q>=0)&self.labels.query_valid[self.bi,safe]

    def row_arrays(self, mask, role):
        rf=self.areas[:,role]>0
        covered=np.einsum('bp,bp->b',self.w[:,role],mask)
        iid=self.ir==role
        ins=np.sum(self.iw[iid]*mask[self.bi[iid]],axis=-1)/self.iarea[iid]
        return rf,covered[rf]/self.areas[rf,role],ins

    def summary(self, mask, raw, tau=.429, manip_tau=None):
        union=np.sum(self.iw*mask[self.bi],axis=-1)
        safe_q=np.maximum(self.q,0)
        qthr=np.full(len(self.q),tau,dtype=np.float64)
        if manip_tau is not None:
            qthr[self.labels.query_role[self.bi,safe_q]==0]=manip_tau
        own=np.sum(self.iw*(raw[self.bi,safe_q]>=qthr[:,None])*self.qmatched[:,None],axis=-1)
        cases=[]
        for role,name in enumerate(ROLES):
            rf,frame,instance=self.row_arrays(mask,role)
            ins=self.ir==role
            matched=ins&self.qmatched
            row=dict(role=name,visible_frames=int(rf.sum()),visible_instances=int(ins.sum()),
                pooled_role_recall=float(np.average(frame,weights=self.areas[rf,role])) if len(frame) else None,
                mean_visible_frame_recall=float(frame.mean()) if len(frame) else None,
                mean_visible_instance_recall=float(instance.mean()) if len(instance) else None,
                invalid_or_unavailable_queries=int((ins&~self.qmatched).sum()),
                complete_own_query_misses=int((matched&(own==0)).sum()),
                pooled_own_query_recall=float(own[matched].sum()/self.iarea[matched].sum()) if matched.any() else None)
            for label,values in [('role_frame',frame),('instance',instance)]:
                for limit in LIMITS:
                    suffix='zero' if limit==0 else f'below_{int(limit*100)}'
                    row[f'{label}_{suffix}']=int(((values==0) if limit==0 else (values<limit)).sum())
                row[f'{label}_partial']=int(((values>0)&(values<1)).sum())
            cases.append(row)
        return cases

    def mask(self, maps, threshold, manip_threshold=None):
        qs=np.where(self.labels.query_valid[:,:,None],maps,-np.inf)
        if manip_threshold is None:return qs.max(1)>=threshold
        cutoffs=np.where(self.labels.query_role==0,manip_threshold,threshold)
        return (qs>=cutoffs[:,:,None]).any(1)


def selection(arrays):
    d=scores('epoch26','development');ix=d['indices'];audit=RoleAudit(arrays,ix)
    ys=np.asarray(arrays['task_targets_fp16'][ix])
    roles=np.asarray(arrays['roles_fp16'][ix])
    def exact(maps, t):
        pred=audit.mask(maps,t)
        ss=audit.summary(pred,maps,t)
        return {**audit.labels.evaluate(pred), 'threshold':float(t),
                'complete_relevant_union_misses':int(sum(r['instance_zero'] for r in ss[:4])),
                'complete_relevant_own_misses':int(sum(r['complete_own_query_misses']+r['invalid_or_unavailable_queries'] for r in ss[:4])),
                'independent_roles':ss[:4]}
    grid=np.linspace(.35,.75,401)
    candidates=[]
    for epoch,key in MODELS.items():
        m=scores(key,'development')
        if not np.array_equal(m['indices'],ix):raise ValueError('Development row order differs')
        maps=m['raw']
        sweep=train.sweep_fractional_metrics(audit.labels.query_max(maps),ys,audit.v,roles,grid)
        eligible=[r for r in sweep if r['fg_recall']>=.98 and r['bg_precision']>=.995
                  and r['manipulated_object_recall']>=.98 and r['destination_object_recall']>=.95 and r['task_fixture_recall']>=.90]
        if not eligible:
            candidates.append(dict(checkpoint=epoch,eligible=0))
            continue
        original=max(eligible,key=lambda r:(r['bg_coverage'],r['secondary_role_recall'],-r['threshold']))
        max_coverage=max(r['bg_coverage'] for r in eligible)
        best_rows=[]
        for r in eligible:
            if r['bg_coverage']!=max_coverage:continue
            combined=exact(maps,r['threshold'])
            best_rows.append((r,combined))
        best=min(best_rows,key=lambda item:(item[1]['complete_relevant_union_misses'], item[0]['threshold']))
        reproduction=exact(maps,original['threshold'])
        candidates.append(dict(checkpoint=epoch,eligible=len(eligible),original_threshold=original['threshold'],
             original=original, original_misses=reproduction['complete_relevant_own_misses'],
             replacement_threshold=best[0]['threshold'], replacement=best[1], max_coverage=max_coverage))
    eligible=[r for r in candidates if r['eligible']]
    original=max(eligible,key=lambda r:(r['original']['bg_coverage'],-r['original_misses'],-int(r['checkpoint'][5:])))
    updated=max(eligible,key=lambda r:(r['max_coverage'],-r['replacement']['complete_relevant_union_misses'],-int(r['checkpoint'][5:])))
    saved=json.loads((OUT/'training_summary.json').read_text())['best_development']
    reproduced=exact(d['raw'],.429)
    original_point=next(r for r in candidates if r['checkpoint']=='epoch26')
    eligible_429=all(reproduced[k] is not None and reproduced[k]>=floor for k,floor in FLOORS.items()) and reproduced['manipulated_object_mean_recall']>=.98
    events=[json.loads(r) for r in (OUT/'development_events.jsonl').read_text().splitlines() if r.strip()]
    # Mid-epoch weights were overwritten by later resumable checkpoints.
    weights=sorted(p.name for p in (train.CACHE/'checkpoints').glob('*.pt'))
    result=dict(original_reference_commit='242104220d53006f66ee63b57a5f96aee918b064',
       selection_split='development',development_rows=len(ix),threshold_grid=[.35,.75,.001],checkpoint_inventory=weights,
       partial_events_archived=[{k:e.get(k) for k in ('event','epoch','optimizer_step','development')} for e in events],
       partial_checkpoint_weights_available=False,published_choice=saved,
       epoch26_checkpoint_sha256=train.sha(train.CACHE/'checkpoints/best_development.pt'),
       epoch26_raw_0429_reproduced=reproduced,epoch26_raw_0429_eligible=eligible_429,
       epoch26_grid_reproduced_choice=original_point.get('original_threshold'),
       checkpoint_candidates=candidates,reproduced_winner=original['checkpoint'],
       reproduced_winner_threshold=original['original_threshold'],union_tiebreak_winner=updated['checkpoint'],
       union_tiebreak_threshold=updated['replacement_threshold'])
    train.atomic_json(OUT/'checkpoint_selection_audit.json',result)
    csv_write(OUT/'checkpoint_selection_development.csv',[
       dict(checkpoint=r['checkpoint'],eligible=r['eligible'],original_threshold=r.get('original_threshold'),
            union_tiebreak_threshold=r.get('replacement_threshold'),coverage=r.get('max_coverage'),
            original_own_misses=r.get('original_misses'),
            union_misses=r.get('replacement',{}).get('complete_relevant_union_misses')) for r in candidates])
    return result


def matched_points(audit, base, newer, base_cut):
    bmask=audit.mask(base,base_cut)
    p=audit.labels.query_max(newer)
    grid=np.r_[0.,np.unique(p[np.isfinite(p)]).astype(np.float64),1.]
    weights=audit.areas[:,0]>0
    def get(mask):
        _,frame,ins=audit.row_arrays(mask,0)
        row=dict(pooled_recall=float(np.average(frame,weights=audit.areas[weights,0])),
                 frame_mean=float(frame.mean()),instance_mean=float(ins.mean()),
                 zero_frame=-int((frame==0).sum()),zero_instance=-int((ins==0).sum()))
        for t in LIMITS[1:]:
            row[f'frame_below_{int(t*100)}']=-int((frame<t).sum())
            row[f'instance_below_{int(t*100)}']=-int((ins<t).sum())
        return row
    from functools import lru_cache
    @lru_cache(maxsize=None)
    def at(i):return get(p>=grid[i])
    rows=[]
    baseline=get(bmask)
    for metric,value in baseline.items():
        lo,hi=0,len(grid)-1
        if at(0)[metric]+1e-12<value:continue
        while lo<hi:
            mid=(lo+hi+1)//2
            if at(mid)[metric]+1e-12>=value:lo=mid
            else:hi=mid-1
        actual=at(lo)[metric]
        if metric.startswith('zero_') or '_below_' in metric:value,actual=-value,-actual
        rows.append(dict(metric=metric,e2_target=value,epoch26_achieved=actual,
                         epoch26_descriptive_threshold=grid[lo],**audit.labels.evaluate(p>=grid[lo])))
    return rows


def render_partial(path, rgb, footprint, panels, title, subtitle):
    rgb=np.asarray(Image.fromarray(rgb).resize((224,224),Image.Resampling.BICUBIC))
    out=Image.new('RGB',(4*224,2*270+48),'#111827')
    draw=ImageDraw.Draw(out)
    draw.text((7,5),title,font=FONT,fill='white')
    draw.text((7,25),subtitle,font=SMALL,fill='white')
    patch=upscale(footprint>0)
    for i,(label,pred) in enumerate(panels):
        x,y=(i%4)*224,(i//4)*270+48
        if pred is None:
            visual=rgb.copy()
            label_lines=[label]
        elif i==1:
            visual=rgb*patch[:,:,None]
            label_lines=[label]
        else:
            visual=np.asarray(rgb*.40,np.uint8)
            mask=upscale(pred)
            visual[mask]=rgb[mask]
            missed=patch&~mask
            visual[missed]=np.asarray(.40*rgb[missed]+.60*np.array([250,49,45]),np.uint8)
            f=float((footprint*pred).sum()/footprint.sum())
            label_lines=[label,f'Object retained: {pct(f)}']
        for j,line in enumerate(label_lines):draw.text((x+4,y+2+16*j),line,font=SMALL,fill='white')
        out.paste(Image.fromarray(visual),(x,y+35))
    path.parent.mkdir(parents=True,exist_ok=True)
    out.save(path,optimize=True)


def main():
    arrays=train.load_arrays()
    select=selection(arrays)
    cal=json.loads((OUT/'calibration_frozen.json').read_text())['frozen']
    prior=json.loads((OUT/'summary.json').read_text())['combinations']
    current_report=OUT/'EXPERIMENT_REPORT.md'
    records=json.loads((train.CACHE/'records.json').read_text())
    rows=[];matching=[];gallery=[]
    nav=[]
    for split in ('development','demo_holdout','task_disjoint'):
        base=scores('e2',split);adapted=scores('epoch26',split)
        ix=base['indices'];audit=RoleAudit(arrays,ix)
        settings={}
        for tag,key,s in [('e2','original_block__e2_mlp',base),('epoch26','adapted_block__expanded_mlp',adapted)]:
            for kind in ('raw','clean'):
                threshold=prior[key]['development_frozen_thresholds'][kind]['threshold']
                settings[(tag,kind)]=(s[kind],threshold,None)
        for k,v in cal.items():settings[(k,'raw')]=(adapted['raw'],v['other_threshold'],v['manip_threshold'])
        chosen=MODELS[select['union_tiebreak_winner']]
        settings[('audited_checkpoint','raw')]=(scores(chosen,split)['raw'],select['union_tiebreak_threshold'],None)
        masks={}
        for (tag,kind),(maps,t,mt) in settings.items():
            masks[tag,kind]=audit.mask(maps,t,mt)
            rows.extend(dict(split=split,model=tag,map=kind,threshold=t,manip_threshold=mt,**r)
                        for r in audit.summary(masks[tag,kind],maps,t,mt))
        if split=='development':continue
        matching.extend(dict(split=split,**r) for r in matched_points(audit,base['raw'],adapted['raw'],settings['e2','raw'][1]))
        groups=defaultdict(list)
        for local,i in enumerate(ix):
            area=audit.areas[local,0]
            if area<=0:continue
            rec=records[i]
            recall=float((audit.w[local,0]*masks['epoch26','raw'][local]).sum()/area)
            groups[rec['task_id']].append((recall,local))
        worst_global=sorted([x for r in groups.values() for x in r])[:6]
        selected=sorted({j for _,j in worst_global}|{min(r)[1] for r in groups.values()})
        tc=settings['epoch26','raw'][1];te=settings['e2','raw'][1]
        for b in selected:
            rec=records[ix[b]]
            footprint=audit.w[b,0]
            qi=audit.labels.query_role[b]==0
            e2own=np.where(qi[:,None]&audit.labels.query_valid[b,:,None],base['raw'][b],-np.inf).max(0)>=te
            e3own=np.where(qi[:,None]&audit.labels.query_valid[b,:,None],adapted['raw'][b],-np.inf).max(0)>=tc
            panel=[('Original RGB',None),('Oracle visible manipulated pixels',footprint>0),
                   ('E2 manipulated query',e2own),('E2 final foreground union',masks['e2','raw'][b]),
                   ('E3 manipulated query',e3own),('E3 final foreground union',masks['epoch26','raw'][b]),
                   ('E3 conservative global union',masks['global','raw'][b]),('E3 role-specific union',masks['role_specific','raw'][b])]
            path=FIG/'partial_protection'/f'{split}_{ix[b]}.png'
            render_partial(path,np.asarray(Image.open(rec['image_path']).convert('RGB')),footprint,panel,
                           rec['uid'],'Red: missed valid occupancy cells. Highlighted patch geometry does not localize individual pixels.')
            nav.append(str(path.relative_to(GALLERY)))
            gallery.append(dict(split=split,uid=rec['uid'],task=rec['task_id'],demo=rec['demo'],frame=rec['frame_index'],
                 phase='not inferred from a single observation',figure=str(path.relative_to(GALLERY)),
                 epoch26_union_recall=float((footprint*masks['epoch26','raw'][b]).sum()/footprint.sum())))
    csv_write(OUT/'role_protection_audit.csv',rows)
    csv_write(OUT/'matched_operating_points_audit.csv',matching)
    csv_write(GALLERY/'partial_protection_manifest.csv',gallery)
    index=GALLERY/'partial_protection.md'
    index.write_text('# Partial manipulated-object protection\n\nWorst frames per task plus six lowest-recall observations per split. Red marks occupied patches omitted by the indicated mask.\n\n'+
       '\n'.join(f'[<img src="{path}" width="300">]({path})' for path in nav)+'\n')
    gallery_index=GALLERY/'README.md'
    existing=gallery_index.read_text().split('\n## Partial manipulated-object protection\n')[0].rstrip()
    gallery_index.write_text(existing+'\n\n## Partial manipulated-object protection\n\n[Worst partial-protection panels](partial_protection.md)\n')
    reference=[r for r in rows if r['split']=='task_disjoint' and r['map']=='raw' and r['model'] in ('e2','epoch26') and r['role'] in ROLES[:3]]
    notes=['# Role protection and checkpoint selection audit','',
           '[Corrected role distributions](role_protection_audit.csv) · [Checkpoint audit](checkpoint_selection_audit.json) · [Descriptive operating points](matched_operating_points_audit.csv) · [Partial protection gallery](visual_evaluation/partial_protection.md).','',
           'Selection originally used equal-weight visible-frame means inside the threshold sweep. Only final role reporting duplicated a pooled statistic. The historical checkpoint tie-break used own-query misses, including unavailable queries. The alternative uses final-foreground-union instance misses.',
           '',f"The epoch-26 RAW threshold 0.429 {'passed' if select['epoch26_raw_0429_eligible'] else 'failed'} the original development eligibility floors. Replaying the original choice across existing checkpoints selected {select['reproduced_winner']} at {select['reproduced_winner_threshold']:.3f}. Using the corrected union tie-break selected {select['union_tiebreak_winner']} at {select['union_tiebreak_threshold']:.3f}. The 50/125 event records remain available, while their individual weights are no longer present.",
           '', '| Model | Role | Pooled | Visible-frame mean | Visible-instance mean | Own query miss | Missing query | Union instance miss | Union role-frame miss |',
             '|---|---|---:|---:|---:|---:|---:|---:|---:|']
    for r in reference:
        notes.append('| '+' | '.join(map(str,[r['model'],r['role'],pct(r['pooled_role_recall']),pct(r['mean_visible_frame_recall']),
             pct(r['mean_visible_instance_recall']),r['complete_own_query_misses'],r['invalid_or_unavailable_queries'],r['instance_zero'],r['role_frame_zero']]))+' |')
    notes.extend(['','Matched operating points are descriptive on already examined evaluation images. None of their thresholds was used for selection.',
       'Stages such as approaching or grasping were not inferred from a single saved view. See paired-state physical contact in the failure audit.'])
    (OUT/'ROLE_AND_CHECKPOINT_AUDIT.md').write_text('\n'.join(notes)+'\n')
    marker='\n## Mandatory role protection and checkpoint selection audit\n'
    original=current_report.read_text().split(marker)[0].rstrip()
    current_report.write_text(original+marker+'\n'+'\n'.join(notes[2:])+'\n')
    print('[ROLE_AUDIT] checkpoint selection reproduced and partial-protection audit complete',flush=True)


if __name__=='__main__':main()
