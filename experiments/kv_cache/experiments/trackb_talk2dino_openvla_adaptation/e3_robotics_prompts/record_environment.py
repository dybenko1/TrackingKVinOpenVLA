#!/usr/bin/env python3
import importlib.metadata,json,platform,sys,time
from pathlib import Path
OUT=Path('/opt/openvla/cache/worktrees/trackb-dense-grounding-v2/experiments/kv_cache/outputs/trackb_talk2dino_openvla_e3_robotics_prompts')
def main():
 names=('torch','numpy','transformers','tokenizers','timm','open_clip_torch','Pillow','scipy')
 versions={}
 for name in names:
  try:versions[name]=importlib.metadata.version(name)
  except importlib.metadata.PackageNotFoundError:versions[name]=None
 d={'python':sys.version,'platform':platform.platform(),'packages':versions,'container':'trackb-v1-coco-object-20261126','device':'NVIDIA Orin; CUDA was verified available in mandatory preflight','dependency_changes_during_experiment':False,'runtime_note':'OpenVLA loader warns it expects transformers 4.40.1/tokenizers 0.19.1; this existing validated container reports newer versions. No package changes were made. The reference E3 trainer and this run both execute in this same container/runtime.'}
 (OUT/'environment_versions.json').write_text(json.dumps(d,indent=2,sort_keys=True)+'\n');print(json.dumps(d,indent=2))
if __name__=='__main__':main()
