#!/usr/bin/env python3
import hashlib,json,os,sys
from pathlib import Path
ROOT=Path('/opt/openvla/cache/worktrees/trackb-dense-grounding-v2')
SRC=ROOT/'experiments/kv_cache/experiments/trackb_talk2dino_openvla_adaptation/e3_libero_expanded'
OUT=ROOT/'experiments/kv_cache/outputs/trackb_talk2dino_openvla_e3_robotics_prompts'
def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(1<<20),b''):h.update(b)
 return h.hexdigest()
def main():
 OUT.mkdir(parents=True,exist_ok=True);cfg=json.loads((SRC/'config.json').read_text());cfg['variant']='robotics_specific_clipped_templates';cfg['prompt_bank']='template_bank.json';cfg['source_training_config_sha256']=sha(SRC/'config.json');cfg['source_training_code_sha256']=sha(SRC/'train.py');cfg['template_bank_only_change']=True
 cfg['verified_actual_execution']={'effective_batch_size':64,'physical_batch_size':4,'max_epochs':30,'early_stopping_patience':6,'warmup_epochs':1,'seed':123,'trainable_precision':'float32','autocast':'not used by the authoritative train.py training loop; FP32 was actually executed','optimizer':'AdamW','scheduler':'original one-epoch warmup plus cosine decay','selection':'original development-only role/aggregate floor mechanism'}
 (OUT/'training_configuration.json').write_text(json.dumps(cfg,indent=2,sort_keys=True)+'\n')
 sys.path.insert(0,str(Path(__file__).resolve().parent))
 from robotics_prompt_bank import bank_payload
 bank=bank_payload()
 (OUT/'template_bank.json').write_text(json.dumps(bank,indent=2,sort_keys=True)+'\n')
 diff={'authoritative_reference_config':str(SRC/'config.json'),'source_experiment_commits':['242104220d53006f66ee63b57a5f96aee918b064','fce37b0e93398cd84c8d429e7fff0ca3f6f31bd8'],'intended_change':['CLIP prompt strings and role routing: 7 templates/query -> 3 templates/query','separate text embedding cache fingerprint and output/checkpoint paths'],'verified_reference_execution_detail':'The authoritative config documents BF16 autocast conditionally, but the actual original train.py loop contains no autocast context; this run preserves actual FP32 training behavior.','invariants':['dataset rows/order/splits/labels','visual feature and teacher arrays','OpenVLA/DINO and CLIP checkpoint','architecture and trainable parameters','objective/loss weights','optimizer/scheduler/batch/seed/early stopping','checkpoint selection','inference score and CLEAN implementations','query phrases, role IDs, validity, canonical IDs and ordering'],'not_changed_files':['original source implementation','original E3 checkpoints','original dataset/cache arrays']}
 (OUT/'configuration_diff.json').write_text(json.dumps(diff,indent=2,sort_keys=True)+'\n')
 print('[CONFIGURATION_WRITTEN]')
if __name__=='__main__':main()
