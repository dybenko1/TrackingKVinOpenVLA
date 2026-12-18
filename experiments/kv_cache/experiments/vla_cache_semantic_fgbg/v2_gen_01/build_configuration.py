#!/usr/bin/env python3
import argparse, hashlib, json
from pathlib import Path

p=argparse.ArgumentParser();p.add_argument('--scenario-manifest',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
m=json.loads(a.scenario_manifest.read_text())
d={
 "experiment_id":"V2-GEN-01 + V2-MEM-02",
 "parent":"V2-E3-Gripper / V2-MEM-01; parent commit b4c19b5087d206094f67196fadecc0f52f2f4603",
 "policy_arms":{"F0-Original":"official suite-specific OpenVLA, no cache","V0-Cache":"official suite-specific OpenVLA with unmodified VLA-Cache","V2-E3-Gripper":"frozen E3 epoch-26 selector + frozen gripper detector + V2 layer-adaptive cache"},
 "sample":{"suite_count":4,"suites":["libero_spatial","libero_object","libero_goal","libero_10"],"scenarios":200,"episodes":600,"episodes_per_arm":200,"seed":7,"settling_steps":10,"states_per_task":5,"task_cluster_bootstrap_draws":20000},
 "suite_horizons":{"libero_spatial":220,"libero_object":280,"libero_goal":300,"libero_10":520},
 "frozen_v2":{"e3_epoch":26,"e3_threshold":0.475,"gripper_detector_threshold":0.10108617693185806,"drift_threshold":0.05570436269044876,"task_relevance_top_k":120,"attention_layer":15,"layer_schedule_growth":0.55,"layer_boundaries":[2,6,9,11]},
 "mem02":{"passive_capture":True,"fixed_reference_decisions":[10,40,80],"max_references_per_episode":4,"reference_fresh_cache":None,"selector_unchanged":True,"analyses":["A","B","C","D","E","F","G","H","I"]},
 "scenario_manifest_sha256":hashlib.sha256(a.scenario_manifest.read_bytes()).hexdigest(),
 "sampling_description":m["sampling"],"exclusions":m["excluded_historical_regression_cases"],
 "limitations":{"action_logit_margins":"Not captured; generation settings unchanged","task_identity":"Some sampled task identities overlap frozen E3/gripper training; see data_overlap_audit.json","latency":"Instrumentation is passive diagnostic; no speedup claim based on projection skips"}}
a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(d,indent=2,sort_keys=True)+"\n")
