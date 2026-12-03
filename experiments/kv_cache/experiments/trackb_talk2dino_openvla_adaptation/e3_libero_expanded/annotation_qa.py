#!/usr/bin/env python3
"""Render compact same-observation QA panels from amended fractional labels.

Panels show the deterministic first sample per new task, the smallest visible
destination example, and the closest manipulated-object/gripper patch example
when such a pair exists. The displayed labels remain native 16x16 targets.
"""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw

ROOT=Path('/opt/openvla/cache/worktrees/trackb-dense-grounding-v2')
OUT=ROOT/'experiments/kv_cache/outputs/trackb_talk2dino_openvla_e3_libero_expanded'
CACHE=Path('/opt/openvla/cache/datasets/trackb_talk2dino_openvla_e3_libero_expanded')
ROLE_COLORS=np.asarray([[40,220,70],[255,150,20],[220,40,200],[100,170,255],[255,50,50],[30,220,240],[200,200,200]],np.float32)
ROLE_NAMES=('manipulated','destination','fixture','context','arm','gripper','mount')

def dilate3(mask):
    out=mask.copy()
    for dy in (-1,0,1):
        for dx in (-1,0,1):
            out |= np.roll(np.roll(mask,dy,axis=0),dx,axis=1)
    return out

def panel(record, roles, task_fg, label, outpath):
    rgb=Image.open(record['image_path']).convert('RGB').resize((224,224),Image.Resampling.BICUBIC)
    # Fractional labels are thresholded only for legible QA display; all raw
    # fractions remain untouched in the NPZ and evaluation.
    grid=(roles>0).reshape(7,16,16);union=(task_fg.reshape(16,16)>0)
    overlay=np.asarray(rgb,dtype=np.float32).copy();colors=np.zeros((16,16,3),np.float32);den=np.zeros((16,16,1),np.float32)
    for i in range(7):colors+=grid[i,...,None]*ROLE_COLORS[i];den+=grid[i,...,None]
    colors=np.divide(colors,np.maximum(den,1),out=np.zeros_like(colors),where=den>0)
    colors=np.repeat(np.repeat(colors,14,axis=0),14,axis=1)
    union_px=np.repeat(np.repeat(union,14,axis=0),14,axis=1)
    overlay[union_px]=.55*overlay[union_px]+.45*colors[union_px]
    mask_img=Image.fromarray(np.uint8(np.clip(colors,0,255))).resize((224,224),Image.Resampling.NEAREST)
    overlay_img=Image.fromarray(np.uint8(np.clip(overlay,0,255)))
    canvas=Image.new('RGB',(672,272),'white');canvas.paste(rgb,(0,34));canvas.paste(mask_img,(224,34));canvas.paste(overlay_img,(448,34))
    draw=ImageDraw.Draw(canvas);title=f"{record['task_id']} | {record['demo']} | frame {record['frame_index']} | {label}"
    draw.text((4,5),title[:110],fill='black');draw.text((4,20),'RGB',fill='black');draw.text((228,20),'role-colored 16x16 targets',fill='black');draw.text((452,20),'task foreground overlay',fill='black')
    outpath.parent.mkdir(parents=True,exist_ok=True);canvas.save(outpath)

def main():
    manifest=json.loads((OUT/'dataset_manifest.json').read_text());records=manifest['records']
    labels=np.load(manifest['labels_archive'],allow_pickle=False)
    q=np.asarray(labels['roles_fp16'],np.float32);fg=np.asarray(labels['task_targets_fp16'],np.float32)
    rows=[(i,r) for i,r in enumerate(records) if r['split']=='train_new']
    bytask={}
    for i,r in rows:bytask.setdefault(r['task_id'],[]).append((i,r))
    selected=[];outdir=OUT/'annotation_qa'
    for task,items in sorted(bytask.items()):
        items.sort(key=lambda z:(z[1]['demo'],int(z[1]['frame_index'])))
        picks=[('representative_first',items[0])]
        dst=[z for z in items if float(q[z[0],1].sum())>0]
        if dst:picks.append(('smallest_visible_destination',min(dst,key=lambda z:(float(q[z[0],1].sum()),z[1]['demo'],int(z[1]['frame_index'])))))
        contact=[]
        for z in items:
            m=q[z[0],0].reshape(16,16)>0;g=q[z[0],5].reshape(16,16)>0
            if m.any() and g.any():contact.append((int((dilate3(m)&g).sum()),z))
        if contact:
            dist,z=min(contact,key=lambda v:(-v[0],v[1][1]['demo'],int(v[1][1]['frame_index'])))
            picks.append((f'manipulator_gripper_patch_adjacency_{dist}',z))
        seen=set()
        for tag,(idx,r) in picks:
            key=(r['demo'],int(r['frame_index']))
            if key in seen:continue
            seen.add(key);name=f"{task.replace('/','__')}__{tag}.png";path=outdir/name
            panel(r,q[idx],fg[idx],tag,path)
            selected.append({'task_id':task,'suite':r['suite'],'demo':r['demo'],'frame_index':int(r['frame_index']),'selection_rule':tag,'uid':r['uid'],'path':str(path),'pixel_audit':r.get('pixel_audit'),'mapping_audit':r.get('mapping_audit'),'queries':r.get('queries'),'visible_destination_patch_equivalents':float(q[idx,1].sum()),'visible_manipulated_patch_equivalents':float(q[idx,0].sum()),'visible_gripper_patch_equivalents':float(q[idx,5].sum())})
    payload={'schema_version':1,'label_resolution':'fractional 16x16 patch targets, shown with nearest-neighbor upsampling','selection_rule':'per new task: deterministic first train_new row; minimum nonzero destination occupancy; closest manipulated/gripper patch adjacency if both visible','task_count':len(bytask),'panel_count':len(selected),'contact_proxy':'8-neighbor patch adjacency, not physical contact ground truth','examples':selected}
    p=outdir/'manifest.json';p.write_text(json.dumps(payload,indent=2,sort_keys=True,allow_nan=True)+'\n')
    print(json.dumps({'tasks':len(bytask),'panels':len(selected),'output':str(outdir)},indent=2))
if __name__=='__main__':main()
