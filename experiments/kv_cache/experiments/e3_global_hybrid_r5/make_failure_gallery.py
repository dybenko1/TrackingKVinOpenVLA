#!/usr/bin/env python3
"""Render actual replay RGB, simulator role occupancy, and logged reuse sets."""
import csv,json
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw

ROOT=Path(__file__).resolve().parents[4]
OUT=ROOT/'experiments/kv_cache/outputs/trackb_e3_global_hybrid_r5/failure_diagnosis'
BASE=ROOT/'experiments/kv_cache/outputs/trackb_e3_global_hybrid_r5'
G=OUT/'visual_gallery'; G.mkdir(parents=True,exist_ok=True)
scenarios=((4,0),(4,1),(4,2),(7,2),(7,0),(5,2)); rows=[]
role_names=('manipulated objects','destination objects','fixtures','task objects','robot arm','gripper','mount')
for tid,sid in scenarios:
    ep=json.loads((BASE/'bg_streak5/threshold_sweep/threshold_0p475'/f'episodes/task{tid}_state{sid}.json').read_text())
    meta=json.loads((OUT/f'reconstructed/tau_0p475/task{tid}_state{sid}/manifest.json').read_text())
    step=1 if len(ep['records'])>1 else 0
    rec=ep['records'][step]; item=meta['records'][step]
    with np.load(item['path'],allow_pickle=False) as z:
        rgb=np.asarray(z['policy_rgb'],dtype=np.uint8)
        roles=np.asarray(z['role_occupancy'],dtype=np.float32)
    reused=np.zeros(256,bool);reused[np.asarray(rec['reused_indices'],dtype=np.int64)]=True
    fg=np.clip(roles[:6].sum(0),0,1)>0
    exposed=reused&fg
    def grid(mask,color=(40,190,90),alpha=130):
        arr=np.zeros((16,16,4),np.uint8);arr[:]=[22,22,22,220]
        a=arr.reshape(256,4);a[mask]=[*color,alpha]
        return Image.fromarray(arr,'RGBA').resize((448,448),Image.Resampling.NEAREST)
    base=Image.fromarray(rgb).convert('RGB').resize((448,448),Image.Resampling.BICUBIC)
    panels=[]
    panels.append(('Replay RGB',base))
    p=base.convert('RGBA');p.alpha_composite(grid(fg,(30,170,70),110));panels.append(('Oracle task-role union (fractional > 0)',p.convert('RGB')))
    p=base.convert('RGBA');p.alpha_composite(grid(reused,(130,80,200),150));panels.append(('Actual reuse set',p.convert('RGB')))
    p=base.convert('RGBA');p.alpha_composite(grid(exposed,(230,40,40),170));panels.append(('Reused patches overlapping role labels',p.convert('RGB')))
    canvas=Image.new('RGB',(896,510),'white');draw=ImageDraw.Draw(canvas)
    title=f'Task {tid}/state {sid} — threshold .475 — replay step {step}; source success={ep.get("success")}'
    draw.text((8,6),title,fill='black')
    for i,(label,im) in enumerate(panels):
        x=(i%2)*448;y=30+(i//2)*240
        canvas.paste(im,(x,y));draw.text((x+4,y+4),label,fill='white',stroke_width=1,stroke_fill='black')
    path=G/f'task{tid}_state{sid}_step{step}_tau0475.png';canvas.save(path)
    rows.append({'task_id':tid,'state_id':sid,'threshold':0.475,'step':step,'rgb_sha256':item['rgb_sha256'],
        'state_sha256':item['sim_state_sha256'],'reused_token_count':int(reused.sum()),'role_exposed_token_count':int(exposed.sum()),
        'role_patch_mass_exposed':float(roles[:6, reused].sum()),'figure':str(path.relative_to(OUT))})
with (G/'gallery_manifest.csv').open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
with (G/'README.md').open('w') as f:
    f.write('# Replay diagnostic gallery\n\nThese panels use reconstructed RGB and simulator role labels paired by pre-action state. The overlay is a diagnostic of actual reused patch positions. It is not a learned semantic mask or a pixel-accurate object segmentation result.\n\n')
    for r in rows:f.write(f"## Task {r['task_id']} / state {r['state_id']}\n\n![Task {r['task_id']} state {r['state_id']}]({Path(r['figure']).name})\n\nReused tokens: {r['reused_token_count']}/256; reused tokens intersecting task-role occupancy: {r['role_exposed_token_count']}.\n\n")
print(json.dumps({'gallery':str(G),'panels':len(rows)}))
