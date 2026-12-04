#!/usr/bin/env python3
"""Verify saved-action reconstruction determinism without any policy inference."""
import hashlib,json,sys,time
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[4]
OUT=ROOT/'experiments/kv_cache/outputs/trackb_e3_global_hybrid_r5/failure_diagnosis'
BASE=ROOT/'experiments/kv_cache/outputs/trackb_e3_global_hybrid_r5'
SCENARIOS=((4,0),(4,1),(4,2),(7,2),(7,0),(5,2))
THRESHOLD_DIRS={'0.409':BASE/'bg_streak5','0.475':BASE/'bg_streak5/threshold_sweep/threshold_0p475','0.500':BASE/'bg_streak5/threshold_sweep/threshold_0p500'}
def digest(x):return hashlib.sha256(np.ascontiguousarray(x).view(np.uint8)).hexdigest()
def main():
    sys.path.insert(0,'/opt/openvla');sys.path.insert(0,str(ROOT))
    from experiments.kv_cache.experiments.e3_global_hybrid_r5 import run as base
    from experiments.kv_cache.experiments.closed_loop_language_kv_reuse import seed_everything
    from experiments.kv_analysis.experiments.extract_libero_image import DEFAULT_STEP_ACTION
    result={'status':'running','method':'replay only the frozen saved policy_action vectors through LIBERO; no model/policy inference',
        'episodes':[],'started_unix':time.time()}
    p=OUT/'replay_determinism_validation.json';p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(result,indent=2)+'\n')
    for tau,root in THRESHOLD_DIRS.items():
      for tid,sid in SCENARIOS:
        src=json.load(open(root/f'episodes/task{tid}_state{sid}.json'))
        cap=json.load(open(OUT/f'reconstructed/tau_{tau.replace(".","p")}/task{tid}_state{sid}/manifest.json'))
        seed_everything(7);task,states,env=base.make_env_and_task(tid)
        rgb_mismatch=state_mismatch=0;done_mismatch=0;done_compared=0;initial_hash=None;final_done=None
        try:
          env.reset();obs=env.set_init_state(states[sid])
          for _ in range(10):obs,_,done,_=env.step(DEFAULT_STEP_ACTION)
          for step,(rec,meta) in enumerate(zip(src['records'],cap['records'])):
            raw=np.asarray(obs['agentview_image'],dtype=np.uint8);state=base.get_state_vector(env)
            with np.load(meta['path'],allow_pickle=False) as z:
              rgb_mismatch+=digest(raw)!=meta['rgb_sha256']
              state_mismatch+=digest(state)!=meta['sim_state_sha256']
            if step==0:initial_hash={'rgb_sha256':digest(raw),'sim_state_sha256':digest(state)}
            action=base._action_for_env({'policy_action':rec['policy_action']})
            obs,_,done,_=env.step(action.tolist());final_done=bool(done)
            expected=rec.get('done_after_action')
            if expected is not None:done_compared+=1;done_mismatch+=bool(expected)!=bool(done)
            if done and step+1<len(src['records']):raise RuntimeError(f'early done at step {step}')
        finally:env.close()
        row={'threshold':tau,'task_id':tid,'state_id':sid,'steps':len(src['records']),
            'all_reconstructed_rgb_hashes_match':rgb_mismatch==0,'rgb_mismatch_count':int(rgb_mismatch),
            'all_reconstructed_state_hashes_match':state_mismatch==0,'state_mismatch_count':int(state_mismatch),
            'source_terminal_comparisons':done_compared,'terminal_mismatch_count':int(done_mismatch),
            'terminal_match':None if done_compared==0 else done_mismatch==0,'replay_final_done':final_done,
            'source_episode_success':src.get('success'),'reconstructed_initial_hashes':initial_hash}
        result['episodes'].append(row);result['updated_unix']=time.time();p.write_text(json.dumps(result,indent=2)+'\n')
        print(json.dumps(row),flush=True)
    result['status']='complete';result['counts']={'episodes':len(result['episodes']),
        'rgb_exact':sum(x['all_reconstructed_rgb_hashes_match'] for x in result['episodes']),
        'sim_state_exact':sum(x['all_reconstructed_state_hashes_match'] for x in result['episodes']),
        'terminal_comparable':sum(x['terminal_match'] is not None for x in result['episodes']),
        'terminal_match':sum(x['terminal_match'] is True for x in result['episodes'])}
    result['updated_unix']=time.time();p.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result['counts'],indent=2))
if __name__=='__main__':main()
