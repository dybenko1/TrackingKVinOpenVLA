#!/usr/bin/env python3
"""CPU audit of role-mask motion and reuse at source/current patch positions."""
import csv,json
from pathlib import Path
import numpy as np
import matplotlib;matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path('/opt/openvla/cache/worktrees/trackb-dense-grounding-v2');OUT=ROOT/'experiments/kv_cache/outputs/trackb_e3_global_hybrid_r5/failure_diagnosis';BASE=ROOT/'experiments/kv_cache/outputs/trackb_e3_global_hybrid_r5'
CASES=((4,0),(4,1),(4,2),(7,2),(7,0),(5,2));TAUS=('0.475','0.500');ROLES=('manipulated_objects','destination_objects','task_relevant_fixtures','task_relevant_objects','robot_arm','robot_gripper','robot_mount')
def centroid(m):
 x=np.asarray(m,float).reshape(16,16);mass=x.sum()
 if mass<=1e-8:return (None,None,float(mass))
 yy,xx=np.mgrid[:16,:16];return (float((x*xx).sum()/mass),float((x*yy).sum()/mass),float(mass))
def main():
 rows=[];trans=[]
 for tau in TAUS:
  root=BASE/'bg_streak5/threshold_sweep'/f'threshold_{tau.replace(".","p")}'
  for tid,sid in CASES:
   ep=root/'episodes'/f'task{tid}_state{sid}.json';folder=OUT/'reconstructed'/f'tau_{tau.replace(".","p")}'/f'task{tid}_state{sid}'
   if not ep.exists() or not folder.exists():continue
   records=json.loads(ep.read_text())['records'];frames=[]
   for i,rec in enumerate(records):
    p=folder/f'{i:04d}.npz'
    if not p.exists():break
    with np.load(p,allow_pickle=False) as z:frames.append({'roles':z['role_occupancy'].astype(np.float32),'state':z['pre_action_state'].copy()})
   n=min(len(frames),len(records),12)
   for step in range(1,n):
    cur=frames[step]['roles'];prev=frames[step-1]['roles'];rec=records[step]
    src=np.asarray(rec['source_steps'],dtype=np.int64);reuse=np.zeros(256,bool);reuse[np.asarray(rec['reused_indices'],np.int64)]=True;source_roles=frames[np.clip(src,0,n-1)]['roles'] if False else None
    source_occ=np.stack([frames[int(s)]['roles'][:,i] for i,s in enumerate(src)],axis=1)
    sim_delta=float(np.linalg.norm(frames[step]['state']-frames[step-1]['state']))
    for ri,name in enumerate(ROLES):
     px,py,pm=centroid(prev[ri]);cx,cy,cm=centroid(cur[ri]);disp=float(np.hypot(cx-px,cy-py)) if None not in (px,py,cx,cy) else None
     a=prev[ri]>=.05;b=cur[ri]>=.05;union=int((a|b).sum());iou=float((a&b).sum()/union) if union else None
     src_m=source_occ[ri];curr_m=cur[ri];valid=reuse
     src_mass=float(src_m[valid].sum());cur_mass=float(curr_m[valid].sum());changed=float(np.abs(curr_m[valid]-src_m[valid]).sum())
     rows.append({'source_trajectory_threshold':tau,'task_id':tid,'state_id':sid,'step':step,'role':name,'policy_input_state_vector_L2_delta':sim_delta,'role_centroid_x_prev_patch':px,'role_centroid_y_prev_patch':py,'role_centroid_x_current_patch':cx,'role_centroid_y_current_patch':cy,'centroid_displacement_patch_units':disp,'role_mask_binary_IoU_adjacent':iou,'role_occupancy_prev':pm,'role_occupancy_current':cm,'actual_historical_reuse_tokens':int(reuse.sum()),'source_role_mass_within_reused_positions':src_mass,'current_role_mass_within_reused_positions':cur_mass,'fractional_role_mass_change_at_reused_positions':changed,'mean_source_age_reused':float((step-src[reuse]).mean()) if reuse.any() else None,'definition':'role-union occupancy at fixed 16x16 positions; not object tracking; state-vector norm mixes simulator coordinates'})
     trans.append({'threshold':tau,'task_id':tid,'state_id':sid,'step':step,'role':name,'centroid_displacement_patch_units':disp,'reused_role_mass_change':changed,'reused_role_mass':cur_mass,'reuse_tokens':int(reuse.sum())})
 p=OUT/'role_motion_dynamics_audit.csv'
 if rows:
  with p.open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)
 summary={'status':'complete' if rows else 'unavailable','paired_step_role_rows':len(rows),'scenarios':sorted({(r['source_trajectory_threshold'],r['task_id'],r['state_id']) for r in rows}),'phase_labels':'not assigned: saved records do not expose verified grasp/contact phase labels; mask motion is reported as a proxy only','supports_contact_claims':False}
 (OUT/'role_motion_dynamics_audit.json').write_text(json.dumps(summary,indent=2)+'\n')
 if rows:
  vals=[r for r in rows if r['role']=='manipulated_objects' and r['centroid_displacement_patch_units'] is not None]
  fig,ax=plt.subplots(figsize=(8,5))
  for tau in TAUS:
   q=[r for r in vals if r['source_trajectory_threshold']==tau];ax.scatter([r['centroid_displacement_patch_units'] for r in q],[r['fractional_role_mass_change_at_reused_positions'] for r in q],s=14,alpha=.6,label=f'source trajectory {tau}')
  ax.set_xlabel('adjacent manipulated-role centroid displacement (patch units)');ax.set_ylabel('fractional manipulated-role mass change at reused fixed positions');ax.set_title('Role-mask motion proxy vs stale-position exposure');ax.legend();ax.grid(alpha=.25);fig.tight_layout();fig.savefig(OUT/'figures'/'role_motion_reuse_dynamics.png',dpi=160);plt.close(fig)
 print(json.dumps(summary,indent=2))
if __name__=='__main__':main()
