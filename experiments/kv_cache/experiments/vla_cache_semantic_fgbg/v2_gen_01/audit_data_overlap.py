#!/usr/bin/env python3
"""Audit exact LIBERO task-identity overlap against frozen training manifests."""
from __future__ import annotations
import argparse,json,re
from pathlib import Path

def canon(text):return re.sub(r"[^a-z0-9]+"," ",str(text).lower()).strip()
def task_text(text):
    text=str(text).split("/",1)[-1]
    m=re.search(r"_SCENE\d+_(.+)$",text)
    return m.group(1) if m else text
def task_set_e3(expanded,task_manifest):
    rows=[]
    for k in ("old_stage1_train_task_ids","e2_warm_start_training_task_ids","new_train_task_ids"):
        for value in task_manifest.get(k,[]):rows.append((k,str(value).split("/",1)[-1]))
    for item in expanded.get("new_train_tasks",[]):rows.append(("new_e3_train",str(item["task_id"]).split("/",1)[-1]))
    return rows
def main():
    p=argparse.ArgumentParser();p.add_argument("--scenario-manifest",type=Path,required=True);p.add_argument("--e3-dataset",type=Path,required=True);p.add_argument("--e3-task-manifest",type=Path,required=True);p.add_argument("--detector-dataset",type=Path,required=True);p.add_argument("--mem01-config",type=Path,required=True);p.add_argument("--output",type=Path,required=True);a=p.parse_args()
    scenarios=json.loads(a.scenario_manifest.read_text());e3=json.loads(a.e3_dataset.read_text());tasks=json.loads(a.e3_task_manifest.read_text());det=json.loads(a.detector_dataset.read_text());mem=json.loads(a.mem01_config.read_text())
    e3rows=task_set_e3(e3,tasks)
    detector_rows=[]
    for path in det.get("source_hdf5_sha256",{}):
        stem=Path(path).name
        detector_rows.append(stem.removesuffix("_demo.hdf5"))
    current=[]
    matches={"e3_training":[],"gripper_detector_training":[]}
    for suite,detail in scenarios["suites"].items():
        for task in detail["tasks"]:
            name=task.get("task_name") or task["instruction"]
            normal=canon(task_text(name))
            e3hits=[src+":"+slug for src,slug in e3rows if canon(task_text(slug))==normal]
            dethits=[slug for slug in detector_rows if canon(task_text(slug))==normal]
            row={"suite":suite,"task_id":int(task["task_id"]),"task_name":name,"instruction":task["instruction"],
                 "e3_training_task_identity_match":e3hits,"gripper_training_task_identity_match":dethits}
            current.append(row)
            if e3hits:matches["e3_training"].append(row)
            if dethits:matches["gripper_detector_training"].append(row)
    mem_scenarios={(int(x["task_id"]),int(x["initial_state_id"])) for x in mem.get("scenarios",[])}
    current_pairs={(int(x["task_id"]),int(x["initial_state_id"])) for x in scenarios["scenarios"] if x["suite"]=="libero_spatial"}
    output={"method":"Exact normalized task name/instruction matching against frozen manifests; no inference from object vocabulary alone.",
        "task_count":len(current),"e3_task_identity_overlap_count":len(matches["e3_training"]),
        "gripper_detector_task_identity_overlap_count":len(matches["gripper_detector_training"]),
        "e3_task_overlap":matches["e3_training"],"gripper_detector_task_overlap":matches["gripper_detector_training"],
        "prior_mem01_spatial_scenario_overlap_count":len(mem_scenarios & current_pairs),
        "prior_mem01_spatial_scenario_overlap":sorted([list(x) for x in mem_scenarios & current_pairs]),
        "limitations":["Task identity overlap is explicitly detected; current initial-state indexes are not equivalent to recorded demonstration frame indices.",
            "A no-match indicates no exact canonical task-identity match in the listed manifest, not proof of object-level or scene-level novelty."],
        "current_tasks":current}
    a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(output,indent=2)+"\n")
if __name__=="__main__":main()
