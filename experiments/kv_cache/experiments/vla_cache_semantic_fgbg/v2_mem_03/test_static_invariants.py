import csv,json,subprocess,sys,tempfile
from pathlib import Path
import numpy as np
import unittest

def test_streaks_survive_refresh_but_selector_unknown_is_invalidated():
 with tempfile.TemporaryDirectory() as tmp:
  p=Path(tmp);(p/'d'/'suite').mkdir(parents=True);(p/'partition.json').write_text(json.dumps({'tasks':[{'suite':'suite','task_id':0,'partition':'calibration','episode_ids':['suite/0_0']}]}));n=4
  fg=np.zeros((n,256),bool);fg[3,0]=True;grip=np.zeros_like(fg);rel=np.zeros_like(fg);bg=np.ones_like(fg);cat=np.full((n,256),3,np.uint8);cat[1]=255;cat[3,0]=1;delta=np.zeros((n,256),np.float32);delta[3,0]=.1
  np.savez(p/'d'/'suite'/'0_0.npz',foreground=fg,gripper=grip,task_relevant_background=rel,background_candidates=bg,categories=cat,consecutive_cosine_distance=delta,processed_by_layer=np.ones((n,32,256),bool),steps=np.arange(n))
  script=Path(__file__).with_name('analyze_static.py'); subprocess.run([sys.executable,str(script),'--derived',str(p/'d'),'--partition',str(p/'partition.json'),'--out',str(p/'out.csv')],check=True,capture_output=True)
  with (p/'out.csv').open() as f: rows=list(csv.DictReader(f))
  get=lambda kind,s:next(r for r in rows if r['kind']==kind and r['threshold']==str(s))
  assert int(get('semantic',3)['static_patches'])==511 # 256 at t2, 255 at t3
  assert int(get('eligible',1)['static_patches'])==767 # t0,t2 plus 255 at t3
  assert int(get('eligible',3)['static_patches'])==0
  assert int(get('eligible',1)['next_selector_unknown'])==256
  assert int(get('eligible',1)['next_foreground'])==1

class StaticInvariantTests(unittest.TestCase):
 def test_streaks_survive_refresh_and_unknown_selector_invalidates(self):
  test_streaks_survive_refresh_but_selector_unknown_is_invalidated()
