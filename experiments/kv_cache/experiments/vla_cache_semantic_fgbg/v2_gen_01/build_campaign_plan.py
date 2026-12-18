#!/usr/bin/env python3
"""Freeze balanced arm ordering and per-call scenario lists for the 600 run."""
import argparse, json
from pathlib import Path

ARM_ORDERS = {
    "libero_spatial": ["F0-Original", "V0-Cache", "V2-E3-Gripper"],
    "libero_object": ["V0-Cache", "V2-E3-Gripper", "F0-Original"],
    "libero_goal": ["V2-E3-Gripper", "F0-Original", "V0-Cache"],
    "libero_10": ["F0-Original", "V2-E3-Gripper", "V0-Cache"],
}

def main():
    p=argparse.ArgumentParser();p.add_argument("--scenario-manifest",type=Path,required=True);p.add_argument("--output",type=Path,required=True);a=p.parse_args()
    data=json.loads(a.scenario_manifest.read_text()); runs=[]
    for suite,order in ARM_ORDERS.items():
        scenarios=sorted((x for x in data["scenarios"] if x["suite"]==suite),key=lambda x:(x["block"],x["task_id"]))
        if len(scenarios)!=50: raise ValueError(f"{suite}: expected 50 scenarios, got {len(scenarios)}")
        for arm_index,arm in enumerate(order):
            runs.append({"run_index":len(runs)+1,"suite":suite,"arm":arm,"scenario_count":50,
                "scenario_ids":[f"{x['task_id']}:{x['initial_state_id']}" for x in scenarios],
                "block_order":[x["block"] for x in scenarios],"arm_order_within_suite":order,
                "order_position":arm_index+1})
    if len(runs)!=12 or sum(x["scenario_count"] for x in runs)!=600: raise ValueError("Expected 12 calls and 600 episodes")
    out={"campaign":"V2-GEN-01 + V2-MEM-02","total_calls":12,"total_episodes":600,
         "arm_order_rule":"Rotate arm execution order across the four suites to balance first/middle/last positions, while loading each suite-arm model once and retaining five manifest blocks within each process.","runs":runs}
    a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(out,indent=2)+"\n")

if __name__=="__main__": main()
