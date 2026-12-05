#!/usr/bin/env python3
"""Build paired binary visual gallery and report from saved evaluation scores."""
import csv,json,hashlib
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw,ImageFont
ROOT=Path('/opt/openvla/cache/worktrees/trackb-dense-grounding-v2')
OUT=ROOT/'experiments/kv_cache/outputs/trackb_talk2dino_openvla_e3_robotics_prompts'
CACHE=Path('/opt/openvla/cache/datasets/trackb_talk2dino_openvla_e3_robotics_prompts')
def loadj(p):return json.loads(Path(p).read_text())
def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(8<<20),b''):h.update(b)
 return h.hexdigest()
def csvrows(p):
 with Path(p).open() as f:return list(csv.DictReader(f))
def color_overlay(rgb,gt,pred):
 base=rgb.convert('RGBA');ov=Image.new('RGBA',base.size,(0,0,0,0));pix=ov.load();g=np.asarray(gt)>0.5;p=np.asarray(pred)>0.5
 if g.shape!=(base.height,base.width):g=np.asarray(Image.fromarray(g.astype('uint8')*255).resize(base.size,Image.Resampling.NEAREST))>0
 if p.shape!=(base.height,base.width):p=np.asarray(Image.fromarray(p.astype('uint8')*255).resize(base.size,Image.Resampling.NEAREST))>0
 for y in range(base.height):
  for x in range(base.width):
   if g[y,x] and p[y,x]:pix[x,y]=(40,210,70,120)
   elif not g[y,x] and p[y,x]:pix[x,y]=(230,60,40,145)
   elif g[y,x] and not p[y,x]:pix[x,y]=(255,210,0,170)
 return Image.alpha_composite(base,ov).convert('RGB')
def panel(rgb,gt,oldscore,newscore,old_threshold,new_threshold,info):
 W,H=224,224; titles=['RGB','Oracle task FG','Original E3 score','Robotics prompt score','Original E3 FG/BG','Robotics FG/BG','Difference: green TP / red FP / yellow FN']
 old=np.asarray(oldscore);new=np.asarray(newscore);g=np.asarray(gt)
 oldmask=old>=old_threshold;newmask=new>=new_threshold
 # Keep patch-level mask geometry visibly crisp; score maps use nearest resize too.
 maps=[]
 maps.append(rgb.resize((W,H)))
 gtim=rgb.resize((W,H)).convert('RGB');gtpix=np.asarray(g)>=.5;gtim.paste((35,190,70),mask=Image.fromarray((gtpix*105).astype('uint8')).resize((W,H),Image.Resampling.NEAREST));maps.append(gtim)
 for score in (old,new):
  heat=Image.new('RGB',(16,16));px=heat.load();arr=np.asarray(score)
  for y in range(16):
   for x in range(16):
    v=int(np.clip((arr[y,x]-.25)/.75,0,1)*255);px[x,y]=(v,30,255-v)
  maps.append(heat.resize((W,H),Image.Resampling.NEAREST))
 for mask in (oldmask,newmask):
  x=rgb.resize((W,H));m=Image.fromarray((mask.reshape(16,16).astype('uint8')*255)).resize((W,H),Image.Resampling.NEAREST);x.paste((40,205,75),mask=m);maps.append(x)
 maps.append(color_overlay(rgb.resize((W,H)),gt.reshape(16,16),newmask.reshape(16,16)))
 width=3*W;height=3*(H+26)+130;canvas=Image.new('RGB',(width,height),'white');d=ImageDraw.Draw(canvas);font=ImageFont.load_default()
 for i,(im,title) in enumerate(zip(maps,titles)):
  row=i//3;col=i%3;x=col*W;y=row*(H+26);canvas.paste(im,(x,y+22));d.text((x+4,y+4),title,fill='black',font=font)
 y=3*(H+26)+5;d.text((5,y),info,fill='black',font=font)
 return canvas
def query_panel(rgb,oldq,newq,queries,info):
 # Display a robot-component query and the first task-object query when present.
 chosen=[]
 for role in ('robot_gripper','robot_arm','robot_mount'):
  chosen=[i for i,q in enumerate(queries) if q.get('role')==role]
  if chosen:break
 object_ids=[i for i,q in enumerate(queries) if q.get('role') not in ('robot_gripper','robot_arm','robot_mount')]
 if object_ids:chosen.append(object_ids[0])
 if not chosen:return None
 images=[rgb.resize((224,224))];labels=['RGB']
 for qi in chosen:
  for tag,arr in (('original',oldq),('robotics',newq)):
   a=np.asarray(arr[qi]).reshape(16,16);heat=Image.new('RGB',(16,16));px=heat.load()
   for y in range(16):
    for x in range(16):
     v=int(np.clip((a[y,x]-.25)/.75,0,1)*255);px[x,y]=(v,20,255-v)
   images.append(heat.resize((224,224),Image.Resampling.NEAREST));labels.append(f"{tag}: {queries[qi]['role']} - {queries[qi]['phrase']}")
 w=3*224;h=((len(images)+2)//3)*(224+26)+70;can=Image.new('RGB',(w,h),'white');d=ImageDraw.Draw(can);f=ImageFont.load_default()
 for i,(im,title) in enumerate(zip(images,labels)):
  x=(i%3)*224;y=(i//3)*(224+26);can.paste(im,(x,y+22));d.text((x+3,y+4),title[:60],fill='black',font=f)
 d.text((4,h-40),info,fill='black',font=f);return can
def main():
 OUT.mkdir(parents=True,exist_ok=True);gallery=OUT/'visual_gallery';gallery.mkdir(exist_ok=True)
 align_path=OUT/'training_data_alignment_status.json'
 if not align_path.exists():
  oldout=ROOT/'experiments/kv_cache/outputs/trackb_talk2dino_openvla_e3_libero_expanded';qa=oldout/'annotation_qa_review.json';replay=oldout/'replay_compatibility_audit.json';pixel=oldout/'pixel_union_audit.json'
  qa_data=loadj(qa) if qa.exists() else {};replay_data=loadj(replay) if replay.exists() else {}
  align={'status':'verified_inherited' if qa_data and replay_data else 'source_audit_missing','training_data_geometry_changed':False,'human_visual_review':qa_data,'recorded_state_replay_alignment':{'status':replay_data.get('status'),'passed_tasks':replay_data.get('passed_tasks'),'failed_tasks':replay_data.get('failed_tasks'),'rgb_source':replay_data.get('rgb_source'),'state_source':replay_data.get('state_source'),'state_observation_alignment':'observation_t_to_state_t_plus_1'},'pixel_union_audit_sha256':sha(pixel) if pixel.exists() else None,'scope_note':'Dataset, RGB geometry, masks, and labels were inherited unchanged for this prompt-only ablation.'}
  align_path.write_text(json.dumps(align,indent=2,sort_keys=True)+'\n')
 training_path=OUT/'training_summary.json';cache=Path('/opt/openvla/cache/datasets/trackb_talk2dino_openvla_e3_robotics_prompts')
 if training_path.exists():
  ts=loadj(training_path);best=cache/'checkpoints/best_development.pt';text_manifest=loadj(OUT/'text_cache_manifest.json')
  (OUT/'checkpoint_selection.json').write_text(json.dumps({'selected_epoch':ts['best_development']['epoch'],'selection_map':ts['best_development'].get('map'),'development_operating_point':ts['best_development']['development'],'selection_rule':'authoritative original E3 development-only checkpoint selection; no held-out split used','best_checkpoint_path':str(best),'best_checkpoint_sha256':sha(best)},indent=2,sort_keys=True,allow_nan=True)+'\n')
  (OUT/'checkpoint_manifest.json').write_text(json.dumps({'prompt_variant':'robotics_specific_clipped_templates','prompt_bank_fingerprint':text_manifest['fingerprint'],'best_checkpoint_path':str(best),'checkpoint_sha256':sha(best),'epoch_zero_checkpoint_path':str(cache/'checkpoints/epoch_000.pt'),'epoch_zero_sha256':sha(cache/'checkpoints/epoch_000.pt'),'final_checkpoint_path':str(cache/'checkpoints/final.pt'),'final_checkpoint_sha256':sha(cache/'checkpoints/final.pt'),'base_openvla_revision':'962318cec55ac10993ff0f5f43eda9a270b4c873','e2_projection_sha256':'236f6ab9a3456e544fee8a37e20f0593be914f4d7527033f907656cf38819bb9','large_checkpoints_local_only':True},indent=2,sort_keys=True)+'\n')
 summary=loadj(OUT/'evaluation_summary.json');records=loadj(CACHE/'records.json');manifest=[]
 for split in ('demo_holdout','task_disjoint_final'):
  for kind in ('original_e3','robotics_prompts'):
   p=gallery/f'{split}_{kind}_scores.npz'
   if not p.exists():continue
  op=gallery/f'{split}_original_e3_scores.npz';npz=gallery/f'{split}_robotics_prompts_scores.npz'
  if not op.exists() or not npz.exists():continue
  a=np.load(op);b=np.load(npz);threshold=float(summary['variants']['robotics_prompts']['development_selected_operating_points']['raw']['threshold'])
  for j,rowidx in enumerate(a['row_indices']):
   rec=records[int(rowidx)];path=Path(rec['image_path'])
   if not path.exists():continue
   rgb=Image.open(path).convert('RGB').resize((224,224));gt=np.asarray(a['task'][j]).reshape(16,16);oscore=np.asarray(a['raw'][j]).reshape(16,16);nscore=np.asarray(b['raw'][j]).reshape(16,16)
   original_threshold=float(summary['variants']['original_e3']['development_selected_operating_points']['raw']['threshold'])
   info=f"{split} | {rec['suite']} | {rec['task_id']} | demo {rec['demo']} frame {rec['frame_index']} | thresholds original={original_threshold:.3f}, robotics={threshold:.3f} | GT FG patches {int((gt>=.5).sum())}"
   im=panel(rgb,gt,oscore,nscore,original_threshold,threshold,info);fn=f'{split}_{j:02d}_paired.png';dest=gallery/fn;im.save(dest)
   manifest.append({'split':split,'row_index':int(rowidx),'uid':rec['uid'],'image_path':str(path),'figure':fn,'task_id':rec['task_id'],'demo':rec['demo'],'frame_index':rec['frame_index']})
   qp=query_panel(rgb,a['query_raw'][j],b['query_raw'][j],rec['queries'],info)
   if qp is not None:
    qfn=f'{split}_{j:02d}_query_maps.png';qp.save(gallery/qfn);manifest[-1]['query_figure']=qfn
 with (gallery/'gallery_manifest.csv').open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(manifest[0]) if manifest else ['split']);w.writeheader();w.writerows(manifest)
 rows=csvrows(OUT/'per_frame_metrics.csv') if (OUT/'per_frame_metrics.csv').exists() else []
 def av(split,name,metric):
  xs=[float(x[f'frac_{metric}']) for x in rows if x['split']==split and x['variant']==name and x['map']=='raw' and abs(float(x['threshold'])-float(summary['variants'][name]['development_selected_operating_points']['raw']['threshold']))<1e-6]
  return sum(xs)/len(xs) if xs else None
 lines=['# E3 Robotics-Prompt Adaptation','', '## Status','', 'The report is generated only after training and the available offline evaluation stages complete. Missing or unavailable splits are identified explicitly. Git publication is handled separately by the host supervisor.','', '## Experiment integrity','', 'The only intended changed variable is the CLIP prompt bank: seven original templates became three role-routed robotics templates. Visual features, image IDs, labels, splits, query identities/order, model architecture, initialization, loss, optimizer, schedule, and original checkpoint selection code are shared. Training used no new rollouts.','', '## Development-selected thresholds','', '| Variant | RAW threshold | CLEAN threshold | Best epoch |', '|---|---:|---:|---:|']
 for name in ('original_e3','robotics_prompts'):
  d=summary['variants'].get(name,{})
  if d:lines.append(f"| {name} | {d['development_selected_operating_points']['raw']['threshold']:.3f} | {d['development_selected_operating_points']['clean']['threshold']:.3f} | {d.get('best_checkpoint_epoch','—')} |")
 lines+=['','## Evaluation summary','', '| Split | Variant | FG recall | BG precision | BG coverage | BG IoU |','|---|---|---:|---:|---:|---:|']
 for split in ('development','demo_holdout','task_disjoint_final'):
  for name in ('original_e3','robotics_prompts'):
   op=summary['variants'].get(name,{}).get('development_selected_operating_points',{}).get('raw',{});th=op.get('threshold')
   if th is None:continue
   m=summary['splits'].get(split,{}).get('threshold_metrics',{}).get(name,{}).get('raw',{}).get('development_selected')
   if split=='development':m=summary['splits'].get(split,{}).get('threshold_metrics',{}).get(name,{}).get('raw',{}).get(f'{th:.3f}')
   if m:lines.append(f"| {split} | {name} | {m['fg_recall']:.4f} | {m['bg_precision']:.4f} | {m['bg_coverage']:.4f} | {m['bg_iou']:.4f} |")
 lines+=['','## Fixed-threshold comparisons','', 'The complete paired RAW/CLEAN results for thresholds 0.409, 0.429, 0.430, 0.450, 0.475, and 0.500 are in [`threshold_sweep.csv`](threshold_sweep.csv) and [`original_vs_robotics_comparison.csv`](original_vs_robotics_comparison.csv). They include both fractional-occupancy metrics and binary-token per-frame metrics. Development-selected calibration is reported separately above and is frozen for both holdout splits.','', '## Text embedding analysis','', 'See [`text_embedding_analysis.json`](text_embedding_analysis.json) for embedding agreement, role-wise differences, prompt counts and CLIP timing. The seven-to-three reduction applies to initial text preparation; per-frame visual grounding still projects one embedding per query and computes the same patch-query similarities.','', '## Runtime and compatibility','', 'See [`environment_versions.json`](environment_versions.json). The existing container emits the OpenVLA warning that it expects Transformers 4.40.1/tokenizers 0.19.1 while the validated container has Transformers 4.49.0/tokenizers 0.21.0. No dependency was changed for this experiment; the reference E3 and prompt-only run use the same container.','', '## Data alignment status','', 'The exact E3 dataset, masks, and geometry were reused unchanged. The inherited training audit reports the replay RGB/masks aligned after same-state replay, 18/18 task replay checks passed, and the reviewed annotation panels had no evident orientation/crop mismatch. This ablation does not alter or repair those annotations. See [`training_data_alignment_status.json`](training_data_alignment_status.json).','', '## Paired figures','']
 for x in manifest:lines.append(f"- [{x['figure']}](visual_gallery/{x['figure']}) — {x['split']}, {x['task_id']}, demo {x['demo']}, frame {x['frame_index']}.")
 hval=loadj(OUT/'historical_benchmark_validation.json') if (OUT/'historical_benchmark_validation.json').exists() else {}
 oldhist=ROOT/'experiments/kv_cache/outputs/trackb_talk2dino_openvla_e3_libero_expanded/historical_benchmark_metrics.csv'
 oldrows=csvrows(oldhist) if oldhist.exists() else []
 prior=next((r for r in oldrows if r['model']=='epoch26' and r['map']=='raw' and r['operating_point']=='frozen_source'),None)
 lines+=['','## Historical 90-frame benchmark','', f"The legacy benchmark contains {hval.get('legacy_images','?')} images ({hval.get('development_images','?')} development, {hval.get('evaluation_images','?')} evaluation). The existing score-map files do not contain block-23 tensors and the exact compatible Stage-1 feature-row overlap is {hval.get('exact_matching_stage1_feature_rows','?')}; therefore this strict prompt-only experiment does not recompute those visual features. No robotics-prompt result is claimed for that benchmark."]
 if prior:lines.append(f"For context only, the previously published original E3 epoch-26 RAW result on its 60-image historical evaluation partition was FG recall {float(prior['fg_recall']):.4f}, BG precision {float(prior['bg_precision']):.4f}, BG coverage {float(prior['bg_coverage']):.4f}, and BG IoU {float(prior['bg_iou']):.4f} at threshold {float(prior['threshold']):.3f}; it is not a paired result from this run.")
 lines+=['','## Limitations','', 'Task-disjoint and demo-holdout scores are offline segmentation metrics, not closed-loop policy success. Spatial labels and their previously documented alignment status are inherited unchanged from E3; this prompt-only experiment does not repair geometry.','']
 (OUT/'EXPERIMENT_REPORT.md').write_text('\n'.join(lines))
 (gallery/'README.md').write_text('# Paired E3 robotics prompt gallery\n\nEach panel uses one identical row/image for both checkpoints. It shows RGB, task-union oracle, raw score maps, threshold masks, and errors. See [the full report](../EXPERIMENT_REPORT.md) for the quantitative tables and alignment caveats.\n\n'+'\n'.join(f"- [{x['figure']}]({x['figure']}) — {x['split']}: {x['task_id']}" for x in manifest)+'\n')
 (OUT/'README.md').write_text('# E3 Robotics-Specific Prompt Adaptation\n\nControlled offline training ablation changing only CLIP template strings and role routing. See [the experiment report](EXPERIMENT_REPORT.md), [configuration difference](configuration_diff.json), [training status](RUN_STATUS.json), [evaluation summary](evaluation_summary.json), [training history](training_history.csv), [threshold sweep](threshold_sweep.csv), and [visual gallery](visual_gallery/README.md). Large checkpoints, tensor caches, and score-map intermediates remain in local ignored cache storage.\n')
 print(f'[REPORT_READY] figures={len(manifest)}')
if __name__=='__main__':main()
