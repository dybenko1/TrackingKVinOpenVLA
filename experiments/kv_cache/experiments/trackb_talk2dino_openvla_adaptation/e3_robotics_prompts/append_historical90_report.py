#!/usr/bin/env python3
"""Append the supplemental paired 90-frame result after it is complete."""
import json
from pathlib import Path
ROOT=Path('/opt/openvla/cache/worktrees/trackb-dense-grounding-v2')
OUT=ROOT/'experiments/kv_cache/outputs/trackb_talk2dino_openvla_e3_robotics_prompts'
REPORT=OUT/'EXPERIMENT_REPORT.md'
def main():
 summary=json.loads((OUT/'historical90_paired_summary.json').read_text())
 if summary.get('status')!='complete' or summary.get('evaluation')!=60: raise RuntimeError('Historical paired holdout is not complete')
 report=REPORT.read_text() if REPORT.exists() else '# E3 Robotics-Prompt Adaptation\n'
 for heading in ('\n## Historical 90-frame benchmark\n','\n## Supplemental paired historical 90-frame benchmark\n'):
  start=report.find(heading)
  if start>=0:
   end=report.find('\n## ',start+len(heading))
   report=report[:start]+(report[end:] if end>=0 else '')
 marker='\n## Historical paired 90-frame benchmark\n'
 lines=[marker,'', 'The existing benchmark supplied the exact saved RGB frames, task queries, oracle masks, and demonstration-level split, but no native block-23 tensors. To complete the paired comparison, a separate evaluation-only FP16 block-23 shard was extracted from those saved RGB frames using the same OpenVLA image processor and revision. No labels, training rows, or checkpoints were changed. Both checkpoints used the same feature shard. This is a documented narrow deviation from the original instruction to regenerate only the CLIP text cache; it did not affect training or model selection.','', 'Thresholds were selected using the 30 development images only and then frozen for the 60 demonstration-disjoint evaluation images. The table reports RAW pooled fractional occupancy. Fixed-threshold and per-frame metrics are in [`historical90_paired_per_frame.csv`](historical90_paired_per_frame.csv); extraction provenance is in [`historical90_features_manifest.json`](historical90_features_manifest.json).','', '| Variant | Dev threshold | Eval FG recall | Eval BG precision | Eval BG coverage | Eval BG IoU |','|---|---:|---:|---:|---:|---:|']
 for name in ('original_e3','robotics_prompts'):
  v=summary['variants'][name]; op=v['development_selected_operating_points']['raw'];m=v['evaluation_metrics']['raw']['pooled_fractional']
  lines.append(f"| {name} | {op['threshold']:.3f} | {m['fg_recall']:.4f} | {m['bg_precision']:.4f} | {m['bg_coverage']:.4f} | {m['bg_iou']:.4f} |")
 lines+=['','Role recalls (same evaluation frames):','']
 for name in ('original_e3','robotics_prompts'):
  vals=summary['variants'][name]['evaluation_metrics']['raw']['role_recall']
  lines.append('- **'+name+'**: '+', '.join(f'{k.removesuffix("_recall")} {v:.4f}' for k,v in vals.items() if v==v)+'.')
 lines+=['','The separate `historical_benchmark_validation.json` now records this supplemental paired result. This benchmark remains a previously inspected regression set, not untouched test data.','']
 REPORT.write_text(report.rstrip()+'\n'+'\n'.join(lines))
 audit=OUT/'historical_benchmark_validation.json';old=json.loads(audit.read_text()) if audit.exists() else {}
 old.update({'status':'supplemental_paired_evaluation_complete','decision':'Paired original-E3 versus robotics-prompt evaluation completed on the same 90 saved historical frames. The 30-image development split selected thresholds; the 60-image demonstration-held-out split is reported separately. An evaluation-only block-23 cache was generated identically for both frozen variants.','paired_feature_manifest':'historical90_features_manifest.json','paired_summary':'historical90_paired_summary.json','paired_per_frame_metrics':'historical90_paired_per_frame.csv','evaluation_only_visual_feature_extraction':True,'training_data_or_weights_changed':False,'protocol_deviation':'Generated one isolated 90-frame block-23 evaluation cache because the historical benchmark did not include cached visual features; applied identically to both frozen variants.'})
 audit.write_text(json.dumps(old,indent=2,sort_keys=True)+'\n')
 print('[HISTORICAL90_REPORT_APPENDED]')
if __name__=='__main__':main()
