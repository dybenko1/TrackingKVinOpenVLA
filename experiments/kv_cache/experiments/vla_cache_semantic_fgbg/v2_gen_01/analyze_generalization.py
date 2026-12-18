#!/usr/bin/env python3
"""Matched suite/task generalization statistics for the frozen 600 episodes."""
from __future__ import annotations
import argparse,csv,json
from collections import defaultdict
from pathlib import Path
import numpy as np

ARMS=("F0-Original","V0-Cache","V2-E3-Gripper")
SUITES=("libero_spatial","libero_object","libero_goal","libero_10")
PAIRS=(("V2-E3-Gripper","F0-Original"),("V2-E3-Gripper","V0-Cache"),("V0-Cache","F0-Original"))

def write_csv(path,rows):
    path.parent.mkdir(parents=True,exist_ok=True)
    if not rows:path.write_text("");return
    fields=list(dict.fromkeys(k for r in rows for k in r))
    with path.open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=fields,lineterminator="\n");w.writeheader();w.writerows(rows)

def load(root):
    data={}
    for p in Path(root).rglob("*.json"):
        try:e=json.loads(p.read_text())
        except Exception:continue
        if e.get("episode_status")!="complete":continue
        if e.get("arm") not in ARMS or e.get("suite") not in SUITES:continue
        k=(e["suite"],int(e["task_id"]),int(e["initial_state_id"]),e["arm"])
        if k in data:raise ValueError(f"duplicate episode {k}")
        data[k]=e
    return data

def bootstrap_task_diff(task_values_by_suite,seed=20261216,draws=20000):
    rng=np.random.default_rng(seed);suites=sorted(task_values_by_suite)
    samples=[]
    for _ in range(draws):
        suite_means=[]
        for suite in suites:
            tasks=task_values_by_suite[suite]
            picked=rng.integers(0,len(tasks),size=len(tasks))
            suite_means.append(float(np.mean([tasks[i] for i in picked])))
        samples.append(float(np.mean(suite_means)))
    x=np.asarray(samples)
    return {"bootstrap_low_95":float(np.quantile(x,.05)),"bootstrap_high_95":float(np.quantile(x,.95)),
            "bootstrap_two_sided_low_95":float(np.quantile(x,.025)),"bootstrap_two_sided_high_95":float(np.quantile(x,.975))}

def analyze(data,out,require_complete=True):
    actual=set(data)
    if require_complete and len(actual)!=600:raise ValueError(f"expected 600 complete unique episodes, found {len(actual)}")
    scenario_rows=[]
    for (suite,task,state,arm),e in sorted(data.items()):
        scenario_rows.append({"suite":suite,"task_id":task,"initial_state_id":state,"arm":arm,
            "success":int(bool(e["success"])),"termination_reason":e.get("termination_reason"),
            "policy_decisions":e.get("policy_decisions"),"episode_wall_seconds":e.get("episode_wall_seconds"),
            "control_hz":e.get("control_hz"),"checkpoint":e.get("checkpoint"),"unnorm_key":e.get("unnorm_key")})
    matched=defaultdict(dict)
    for (suite,task,state,arm),e in data.items():matched[(suite,task,state)][arm]=e
    paired=[]
    task_diffs=defaultdict(lambda:defaultdict(dict))
    for scenario,arms in sorted(matched.items()):
        if set(arms)!=set(ARMS):continue
        suite,task,state=scenario
        for treatment,control in PAIRS:
            tr=int(bool(arms[treatment]["success"]));co=int(bool(arms[control]["success"]))
            row={"suite":suite,"task_id":task,"initial_state_id":state,"treatment":treatment,"control":control,
                 "treatment_success":tr,"control_success":co,"paired_difference":tr-co,
                 "paired_outcome":"both_succeed" if tr and co else "treatment_only" if tr else "control_only" if co else "both_fail",
                 "treatment_steps":arms[treatment].get("policy_decisions"),"control_steps":arms[control].get("policy_decisions")}
            paired.append(row);task_diffs[(treatment,control)][suite].setdefault(task,[]).append(tr-co)
    task_rows=[]
    for suite in SUITES:
        for task in range(10):
            episodes={arm:[e for (s,t,_,a),e in data.items() if s==suite and t==task and a==arm] for arm in ARMS}
            row={"suite":suite,"task_id":task}
            for arm in ARMS:
                row[f"{arm}_successes"]=sum(bool(e["success"]) for e in episodes[arm]);row[f"{arm}_n"]=len(episodes[arm])
                row[f"{arm}_rate"]=row[f"{arm}_successes"]/len(episodes[arm]) if episodes[arm] else None
            task_rows.append(row)
    suite_rows=[]
    for suite in SUITES+("overall",):
        subset=[r for r in scenario_rows if suite=="overall" or r["suite"]==suite]
        row={"suite":suite}
        for arm in ARMS:
            vals=[r["success"] for r in subset if r["arm"]==arm];row[f"{arm}_successes"]=int(sum(vals));row[f"{arm}_n"]=len(vals);row[f"{arm}_rate"]=float(np.mean(vals)) if vals else None
        suite_rows.append(row)
    pair_summary=[]
    for treatment,control in PAIRS:
        task_map={}
        for suite in SUITES:
            task_map[suite]=[]
            for task in range(10):
                vals=task_diffs[(treatment,control)][suite].get(task,[])
                if len(vals):task_map[suite].append(float(np.mean(vals)))
        # Require 10 task clusters for each suite before formal CI.
        if require_complete and any(len(task_map[s])!=10 for s in SUITES):raise ValueError(f"missing task clusters for {treatment} vs {control}")
        ci=bootstrap_task_diff(task_map)
        values=[r["paired_difference"] for r in paired if r["treatment"]==treatment and r["control"]==control]
        wins=sum(v==1 for v in values);losses=sum(v==-1 for v in values)
        outcomes=[r["paired_outcome"] for r in paired if r["treatment"]==treatment and r["control"]==control]
        pair_summary.append({"treatment":treatment,"control":control,"matched_scenarios":len(values),
            "mean_paired_difference":float(np.mean(values)) if values else None,"wins":wins,"losses":losses,
            "both_succeed":outcomes.count("both_succeed"),"both_fail":outcomes.count("both_fail"),
            "noninferiority_margin":-.05,"one_sided_95_lower_bound":ci["bootstrap_low_95"],
            "noninferiority_pass":bool(ci["bootstrap_low_95"]>-.05),**ci})
    sensitivity=[]
    for treatment,control in PAIRS:
        rows=[r for r in paired if r["treatment"]==treatment and r["control"]==control and not(r["suite"]=="libero_spatial" and r["task_id"] in (4,5,7))]
        sensitivity.append({"treatment":treatment,"control":control,"scenario_count":len(rows),
            "paired_success_difference":float(np.mean([r["paired_difference"] for r in rows])) if rows else None,
            "exclusion":"LIBERO-Spatial tasks 4,5,7 (all sampled initial states)"})
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    write_csv(out/"scenario_results.csv",scenario_rows);write_csv(out/"paired_success_analysis.csv",paired)
    write_csv(out/"task_summary.csv",task_rows);write_csv(out/"suite_summary.csv",suite_rows)
    summary={"complete_episodes":len(scenario_rows),"unique_scenarios":len(matched),"planned_episodes":600,
      "paired_comparisons":pair_summary,"sensitivity_excluding_prior_spatial_regression_tasks":sensitivity,
      "bootstrap":"20,000 resamples; resample task clusters within suite, keep matched initial states together; suite-equal overall average",
      "noninferiority_margin_absolute_percentage_points":5,
      "incomplete_scenarios_allowed":not require_complete}
    (out/"summary.json").write_text(json.dumps(summary,indent=2)+"\n")
    return summary

def main():
    p=argparse.ArgumentParser();p.add_argument("--episode-root",type=Path,required=True);p.add_argument("--output",type=Path,required=True);p.add_argument("--allow-incomplete",action="store_true");a=p.parse_args()
    analyze(load(a.episode_root),a.output,require_complete=not a.allow_incomplete)
if __name__=="__main__":main()
