#!/usr/bin/env python3
"""Audit the legacy 90-frame benchmark for already-cached matching features."""
import hashlib,json
from pathlib import Path
ROOT=Path('/opt/openvla/cache/worktrees/trackb-dense-grounding-v2')
OUT=ROOT/'experiments/kv_cache/outputs/trackb_talk2dino_openvla_e3_robotics_prompts'
MAN=ROOT/'experiments/kv_cache/outputs/trackb_talk2dino_openvla_multicategory/frame_manifest.json'
S1=Path('/opt/openvla/cache/datasets/object_centric_slot_attention_stage1/features')
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(8<<20),b''):h.update(b)
 return h.hexdigest()
def main():
 m=json.loads(MAN.read_text());frames=m['frame_records'];expected={(r['task_id'],r['demo'],int(r['selected_frame_index'])) for r in frames};rows=[]
 for split in ('development','heldout'):
  p=S1/split/'records.json'
  if p.exists():rows.extend(json.loads(p.read_text()))
 matches=[r for r in rows if (r.get('task_id'),r.get('demo'),int(r.get('frame_index',-2))) in expected]
 src={r['source_rgb_gt_map_file'] for r in frames};score_sources=[]
 for p in sorted(src):
  path=Path(p)
  if not path.exists():continue
  import numpy as np
  z=np.load(path,allow_pickle=True);keys=list(z.files)
  score_sources.append({'path':p,'sha256':sha(path),'keys':keys,'contains_native_block23':any('block23' in k for k in keys),'contains_rgb':any(k.lower() in ('rgb','image','images') for k in keys)})
 result={'status':'audited','legacy_manifest_sha256':sha(MAN),'legacy_images':len(frames),'development_images':sum(x.get('split')=='development' for x in frames),'evaluation_images':sum(x.get('split')=='evaluation' for x in frames),'exact_matching_stage1_feature_rows':len(matches),'stage1_feature_records_checked':len(rows),'score_map_source_count':len(src),'score_map_sources_exist':len(score_sources),'score_map_schema_examples':score_sources[:3],'legacy_primary_results_path':str(ROOT/'experiments/kv_cache/outputs/trackb_talk2dino_openvla_e3_libero_expanded/historical_benchmark_metrics.csv'),'decision':'Do not claim a new robotics-prompt result for this benchmark: exact compatible block-23 feature rows are absent, and regenerating visual features is outside the prompt-only ablation. Report legacy original-E3 results for context only; paired new-vs-original evaluation is unavailable for these 90 rows.'}
 (OUT/'historical_benchmark_validation.json').write_text(json.dumps(result,indent=2,sort_keys=True)+'\n');print(json.dumps(result,indent=2))
if __name__=='__main__':main()
