#!/usr/bin/env python3
"""Freeze the V2-WITH-TEXT-01 episode and diagnostic campaign manifests."""
from __future__ import annotations
import argparse, hashlib, json
from pathlib import Path

ARMS = ["V2-Control", "V2-with-text-L5", "V2-with-text-L10", "V2-with-text-L20"]
SUITES = ["libero_spatial", "libero_object", "libero_goal", "libero_10"]

def sha(path: Path) -> str:
    h=hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda:f.read(1024*1024), b""): h.update(chunk)
    return h.hexdigest()

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--scenario-manifest",type=Path,required=True)
    p.add_argument("--checkpoint-manifest",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args(); a.output.mkdir(parents=True,exist_ok=True)
    sm=json.loads(a.scenario_manifest.read_text()); cm=json.loads(a.checkpoint_manifest.read_text())
    scenarios=sm["scenarios"]
    if len(scenarios)!=36: raise SystemExit(f"Expected exact 36 parent scenarios, got {len(scenarios)}")
    if len({(x["suite"],x["task_id"],x["initial_state_id"]) for x in scenarios})!=36:
        raise SystemExit("Duplicate/missing parent scenario identities")
    if sm.get("seed")!=7 or sm.get("settling_steps")!=10: raise SystemExit("Parent seed/settling settings changed")
    checkpoints={suite:cm["models"][suite]["snapshot_path"] for suite in SUITES}
    groups=[]
    for si,suite in enumerate(SUITES):
        rows=[x for x in scenarios if x["suite"]==suite]
        if len(rows)!=9: raise SystemExit(f"Expected 9 scenarios for {suite}, got {len(rows)}")
        for offset in range(4):
            arm=ARMS[(si+offset)%4]
            groups.append({"group_id":f"{suite}__{arm}","suite":suite,"arm":arm,
                "checkpoint":checkpoints[suite],"scenarios":[{"task_id":x["task_id"],"initial_state_id":x["initial_state_id"],"horizon":x["horizon"]} for x in rows]})
    diagnostic=[]
    for suite in SUITES:
        rows=[x for x in scenarios if x["suite"]==suite]
        # The exact parent manifest has three task identities per suite with
        # three states each. Round-robin states across those identities to
        # preselect five trajectories. On each, measure every age 0..4 so the
        # age analysis is within-episode rather than confounded across tasks.
        by_task={}
        for row in rows: by_task.setdefault(row["task_id"],[]).append(row)
        balanced=[]
        for state_ix in range(max(len(v) for v in by_task.values())):
            for task_id in sorted(by_task):
                if state_ix < len(by_task[task_id]): balanced.append(by_task[task_id][state_ix])
        for age,row in enumerate(balanced[:5]):
            for arm in ARMS[1:]:
                diagnostic.append({"suite":suite,"task_id":row["task_id"],
                    "initial_state_id":row["initial_state_id"],"arm":arm,
                    "policy_decisions":[0,1,2,3,4],"target_text_source_ages":[0,1,2,3,4]})
    plan={"experiment_id":"V2-WITH-TEXT-01","parent_experiment":"V2 E3-Gripper / KEEP-B V2-Control",
        "scenario_manifest":str(a.scenario_manifest),"scenario_manifest_sha256":sha(a.scenario_manifest),
        "checkpoint_manifest":str(a.checkpoint_manifest),"checkpoint_manifest_sha256":sha(a.checkpoint_manifest),
        "arm_order":"four-suite balanced rotation; one GPU process at a time",
        "planned_closed_loop_episodes":144,"groups":groups}
    (a.output/"campaign_plan.json").write_text(json.dumps(plan,indent=2)+"\n")
    (a.output/"checkpoint_map.json").write_text(json.dumps(checkpoints,indent=2)+"\n")
    diag={"protocol":"five manifest-order scenarios per suite selected by round-robin across the three task identities; each selected episode is sampled at decisions/source ages 0..4 for each text-reuse treatment; no outcomes used",
        "selected_episode_arm_pairs":len(diagnostic),"planned_counterfactual_samples":len(diagnostic)*5,"samples":diagnostic}
    (a.output/"diagnostic_manifest.json").write_text(json.dumps(diag,indent=2)+"\n")
    config={"experiment_id":"V2-WITH-TEXT-01","scientific_parent_commit":"e0e5a6bb608db14e7a028774563d2c8c33bf61c5",
      "arms":{"V2-Control":{"reuse_layers":0,"refresh_interval":1},
        "V2-with-text-L5":{"reuse_layers":5,"refresh_interval":5},
        "V2-with-text-L10":{"reuse_layers":10,"refresh_interval":5},
        "V2-with-text-L20":{"reuse_layers":20,"refresh_interval":5}},
      "refresh_policy":"decision 0 refresh, reuse 1-4, refresh 5, repeat; cache/prompt invalidation forces full text refresh and restarts interval",
      "attention":"manual eager LlamaAttention; no SDPA or FlashAttention 2",
      "preserved_v2_components":["E3 semantic FG/BG","gripper protection","task relevance","layer-adaptive visual reuse","32 decoder layers","Q, attention and MLP execution"],
      "scenario_manifest_sha256":plan["scenario_manifest_sha256"],"checkpoint_manifest_sha256":plan["checkpoint_manifest_sha256"],
      "suite_checkpoint_snapshots":checkpoints,"e3_checkpoint_sha256":"7ee1fe84b9cec2220d5a7bd3d9c5e3eb2c3a05e9b54679d0e065e671ed8564b4",
      "gripper_checkpoint_sha256":"89c1cda35d59f4bed720c63b76100c969df3650fee22c630a384c0cf07fb255f",
      "closed_loop_episodes":144,"diagnostic_samples":len(diagnostic)*5,"diagnostic_episode_arm_pairs":len(diagnostic),"seed":7,"settling_steps":10}
    (a.output/"experiment_configuration.json").write_text(json.dumps(config,indent=2)+"\n")
    print(json.dumps({"closed_loop_episodes":144,"groups":len(groups),"diagnostic_episode_arm_pairs":len(diagnostic),"diagnostic_samples":len(diagnostic)*5,
        "scenario_manifest_sha256":plan["scenario_manifest_sha256"],"checkpoint_manifest_sha256":plan["checkpoint_manifest_sha256"]},indent=2))

if __name__=="__main__": main()
