#!/usr/bin/env python3
"""Select and run at most one evidence-gated D1 and D2 candidate.

Selection is locked to the already-specified regression-development tasks 4/5.
Task 7 is kept for a separate regression check and is never used by this gate.
The predeclared evidence thresholds are intentionally conservative because the
source trajectories have previously been inspected and are not a blind holdout.
"""
from __future__ import annotations

import csv
import json
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve()
ROOT = HERE.parents[4]
BASE = ROOT / "experiments/kv_cache/outputs/level1_level2_execution_optimization"
DOUT = BASE / "D_temporal_adaptive_execution"
STATUS = BASE / "phase_d_candidate_status.json"
LOG = BASE / "logs/phase_d_candidates.log"
C_STATUS = BASE / "C_level2_hidden_state_skipping/RUN_STATUS.json"
PARENT_STATUS = BASE / "persistent_pipeline_status.json"
OFFLINE_STATUS = DOUT / "RUN_STATUS.json"
RUNNER = HERE.parent / "run_phase_d_candidates.py"


def read_json(path: Path) -> dict:
    try:
        return json.loads(path.read_text())
    except Exception:
        return {}


def read_csv(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def atomic_json(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w") as f:
        json.dump(obj, f, indent=2, sort_keys=True, default=str)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def log(message: str) -> None:
    LOG.parent.mkdir(parents=True, exist_ok=True)
    with LOG.open("a") as f:
        f.write(f"[{time.strftime('%Y-%m-%d %H:%M:%S', time.gmtime())} UTC] {message}\n")
        f.flush()
        os.fsync(f.fileno())


def status(stage: str, **extra) -> None:
    atomic_json(STATUS, {"status": "running", "stage": stage,
        "worker_pid": os.getpid(), "updated_unix": time.time(),
        "log_path": str(LOG), **extra})


def mean(values: list[float]) -> float | None:
    return sum(values) / len(values) if values else None


def d1_evidence() -> dict:
    rows = read_csv(DOUT / "refresh_priority_ablation.csv")
    if not rows:
        raise RuntimeError("Missing D1 refresh_priority_ablation.csv")
    dev = [r for r in rows if int(r["task_id"]) in (4, 5)]
    by_alpha: dict[float, dict[tuple[int, int, int], dict]] = {}
    for r in dev:
        alpha = float(r["alpha"])
        by_alpha.setdefault(alpha, {})[(int(r["task_id"]), int(r["state_id"]), int(r["step"]))] = r
    baseline = by_alpha.get(1.0, {})
    if not baseline:
        raise RuntimeError("D1 development control alpha=1.0 is missing")
    output = []
    for alpha in (0.75, 0.50, 0.25, 0.0):
        candidate = by_alpha.get(alpha, {})
        keys = sorted(set(baseline) & set(candidate))
        if len(keys) != len(baseline):
            raise RuntimeError(f"D1 alpha={alpha} paired rows mismatch: {len(keys)}/{len(baseline)}")
        base_err=[]; cand_err=[]; rel_improvements=[]; scenario_improvements=[]
        role_deltas=[[] for _ in range(7)]
        for key in keys:
            b, c = baseline[key], candidate[key]
            if int(b["matched_optional_refresh_budget"]) != int(c["matched_optional_refresh_budget"]):
                raise RuntimeError(f"D1 candidate alpha={alpha} changed refresh budget at {key}")
            bv=b.get("measured_temporal_kv_error_mean_after_proxy", "")
            cv=c.get("measured_temporal_kv_error_mean_after_proxy", "")
            if bv not in (None, "") and cv not in (None, ""):
                bv=float(bv); cv=float(cv); base_err.append(bv); cand_err.append(cv)
                if bv > 1e-12: rel_improvements.append((bv-cv)/bv)
            br=json.loads(b["role_foreground_coverage"]); cr=json.loads(c["role_foreground_coverage"])
            for idx,(x,y) in enumerate(zip(br,cr)):
                if x is not None and y is not None: role_deltas[idx].append(float(y)-float(x))
        for scenario in sorted({(k[0],k[1]) for k in keys}):
            sk=[i for i,k in enumerate(keys) if (k[0],k[1])==scenario and i < len(base_err)]
            # Scenario-level score is calculated directly from paired valid rows.
            pairs=[]
            for key in keys:
                if (key[0],key[1]) != scenario: continue
                b=baseline[key].get("measured_temporal_kv_error_mean_after_proxy", "")
                c=candidate[key].get("measured_temporal_kv_error_mean_after_proxy", "")
                if b not in (None, "") and c not in (None, ""): pairs.append((float(b),float(c)))
            if pairs:
                scenario_improvements.append((mean([x for x,_ in pairs])-mean([y for _,y in pairs])) > 0)
        avg_b=mean(base_err); avg_c=mean(cand_err)
        relative=(avg_b-avg_c)/avg_b if avg_b and avg_b>0 else None
        min_role_delta=min((mean(v) for v in role_deltas if v),default=None)
        eligible=(relative is not None and relative >= 0.05 and
                  sum(scenario_improvements) >= 5 and len(scenario_improvements) >= 6 and
                  (min_role_delta is None or min_role_delta >= -0.01))
        output.append({"alpha":alpha,"paired_decisions":len(keys),"measured_error_decisions":len(base_err),
            "mean_temporal_kv_error_after_proxy_alpha1":avg_b,
            "mean_temporal_kv_error_after_proxy_candidate":avg_c,
            "relative_reduction":relative,"scenarios_with_lower_error":sum(scenario_improvements),
            "scenarios_with_measurements":len(scenario_improvements),
            "minimum_mean_role_foreground_coverage_delta":min_role_delta,
            "matched_budget_all_decisions":True,"candidate_gate_passed":bool(eligible)})
    eligible=[x for x in output if x["candidate_gate_passed"]]
    selected=sorted(eligible,key=lambda x:(-x["relative_reduction"],-x["alpha"]))[0] if eligible else None
    return {"development_scope":"tasks 4/5 across states 0/1/2; regression-calibrated, previously inspected",
        "regression_check_scope":"task 7 states 0/1/2, excluded from candidate selection",
        "candidate_gate":"at least 5% lower mean measured remaining temporal K/V error, improvement in >=5 of 6 development scenarios, no role foreground refresh coverage mean decrease exceeding 1 percentage point, and exact matched optional budgets",
        "control_alpha":1.0,"comparisons":output,
        "selected_alpha":selected["alpha"] if selected else None,
        "decision":"run_one_D1_candidate" if selected else "no_D1_candidate_met_predeclared_evidence_gate"}


def d2_evidence() -> dict:
    rows=read_csv(DOUT/"layer_ordering_ablation.csv")
    if not rows: raise RuntimeError("Missing D2 layer_ordering_ablation.csv")
    dev=[r for r in rows if int(r["task_id"]) in (4,5) and int(r["boundary_layer_index"])==2]
    by_order={}
    for r in dev:
        by_order.setdefault(r["ordering"],{})[(int(r["task_id"]),int(r["state_id"]),int(r["step"]))]=r
    base=by_order.get("attention_only",{})
    if not base: raise RuntimeError("D2 attention-only development control is missing")
    comparisons=[]
    for order in ("drift_only","combined"):
        cand=by_order.get(order,{})
        keys=sorted(set(base)&set(cand))
        if len(keys)!=len(base): raise RuntimeError(f"D2 ordering {order} paired rows mismatch")
        bvals=[];cvals=[];brec=[];crec=[];scenario_improvements=[]
        for key in keys:
            b,c=base[key],cand[key]
            if int(b["removed_candidate_count"])!=int(c["removed_candidate_count"]):
                raise RuntimeError(f"D2 ordering changed removal budget at {key}")
            if b.get("removed_mean_temporal_kv_error") not in (None, "") and c.get("removed_mean_temporal_kv_error") not in (None, ""):
                bvals.append(float(b["removed_mean_temporal_kv_error"]));cvals.append(float(c["removed_mean_temporal_kv_error"]))
                if b.get("top_decile_error_recall") not in (None, "") and c.get("top_decile_error_recall") not in (None, ""):
                    brec.append(float(b["top_decile_error_recall"]));crec.append(float(c["top_decile_error_recall"]))
        for scenario in sorted({(k[0],k[1]) for k in keys}):
            pairs=[]
            for key in keys:
                if (key[0],key[1])!=scenario: continue
                b=base[key].get("removed_mean_temporal_kv_error");c=cand[key].get("removed_mean_temporal_kv_error")
                if b not in (None, "") and c not in (None, ""):pairs.append((float(b),float(c)))
            if pairs:scenario_improvements.append(mean([b for b,_ in pairs])>mean([c for _,c in pairs]))
        avg_b=mean(bvals);avg_c=mean(cvals)
        relative=(avg_b-avg_c)/avg_b if avg_b is not None and avg_b>0 else None
        recall_delta=(mean(crec)-mean(brec)) if brec and crec else None
        eligible=(relative is not None and relative>=0.05 and sum(scenario_improvements)>=5 and
                  len(scenario_improvements)>=6 and (recall_delta is None or recall_delta<=0.0))
        comparisons.append({"ordering":order,"paired_development_frames":len(keys),
            "mean_temporal_kv_error_of_early_removed_tokens_attention_only":avg_b,
            "mean_temporal_kv_error_of_early_removed_tokens_candidate":avg_c,
            "relative_reduction":relative,"scenarios_with_lower_removed_error":sum(scenario_improvements),
            "scenarios_with_measurements":len(scenario_improvements),
            "top_decile_error_recall_delta":recall_delta,"matched_removal_budget_all_frames":True,
            "candidate_gate_passed":bool(eligible)})
    eligible=[x for x in comparisons if x["candidate_gate_passed"]]
    selected=sorted(eligible,key=lambda x:(-x["relative_reduction"],x["ordering"]))[0] if eligible else None
    return {"development_scope":"tasks 4/5 states 0/1/2; regression-calibrated, previously inspected",
        "regression_check_scope":"task 7 states 0/1/2, excluded from candidate selection",
        "primary_selection_boundary_layer":2,
        "candidate_gate":"at least 5% lower mean temporal K/V error among tokens removed at the first boundary, improvement in >=5 of 6 development scenarios, no increase in top-decile error recall, and exact matched removed-token budgets",
        "control_ordering":"attention_only","comparisons":comparisons,
        "selected_ordering":selected["ordering"] if selected else None,
        "decision":"run_one_D2_candidate" if selected else "no_D2_candidate_met_predeclared_evidence_gate"}


def run_logged(stage: str, command: list[str], attempts: int=1) -> None:
    last=None
    for attempt in range(1,attempts+1):
        status(stage,attempt=attempt,command=command)
        log(f"START {stage} attempt {attempt}/{attempts}: {' '.join(command)}")
        with LOG.open("a") as f:
            proc=subprocess.run(command,cwd=ROOT,stdin=subprocess.DEVNULL,stdout=f,stderr=subprocess.STDOUT)
            f.flush();os.fsync(f.fileno())
        last=proc.returncode;log(f"END {stage} attempt {attempt}/{attempts}: exit={last}")
        if last==0:return
    raise RuntimeError(f"{stage} failed after {attempts} attempt(s), exit={last}")


def main() -> int:
    LOG.parent.mkdir(parents=True,exist_ok=True)
    atomic_json(STATUS,{"status":"waiting","stage":"wait_for_C_and_D_offline","worker_pid":os.getpid(),
        "updated_unix":time.time(),"log_path":str(LOG),"resume_command":f"python {HERE}"})
    while True:
        c=read_json(C_STATUS);d=read_json(OFFLINE_STATUS)
        if c.get("status")=="complete" and d.get("status")=="offline_analysis_complete": break
        parent=read_json(PARENT_STATUS)
        # A stale C failure remains on disk while the parent performs a safe
        # retry. Do not mistake that for a final prerequisite failure.
        parent_failed=parent.get("status")=="failed_resumable"
        if d.get("status") in ("failed","failed_resumable") and parent_failed:
            atomic_json(STATUS,{"status":"blocked_resumable","stage":"wait_for_C_and_D_offline",
                "C_status":c,"D_status":d,"updated_unix":time.time(),"resume_command":f"python {HERE}","log_path":str(LOG)})
            log("D prerequisite reported recoverable failure while the primary supervisor is stopped; candidate work remains gated.")
            return 2
        if c.get("status") in ("failed","failed_resumable") and parent_failed:
            atomic_json(STATUS,{"status":"blocked_resumable","stage":"wait_for_C_and_D_offline",
                "C_status":c,"D_status":d,"parent_status":parent,"updated_unix":time.time(),
                "resume_command":f"python {HERE}","log_path":str(LOG)})
            log("C prerequisite reported recoverable failure and the primary supervisor is stopped; candidate work remains gated.")
            return 2
        time.sleep(30)
    log("C and offline D analysis complete; evaluating the predeclared candidate gates.")
    d1=d1_evidence();d2=d2_evidence()
    selection={"status":"selection_complete","selection_method":"predeclared development-only evidence gates",
        "D1":d1,"D2":d2,"task7_used_for_selection":False,
        "regression_calibration_caveat":"Tasks 4/5 were previously examined in the established regression benchmark; they are not an independent holdout.",
        "updated_unix":time.time()}
    atomic_json(DOUT/"candidate_selection.json",selection)
    candidates=[]
    if d1["selected_alpha"] is not None:candidates.append(("d1",d1["selected_alpha"],None))
    if d2["selected_ordering"] is not None:candidates.append(("d2",None,d2["selected_ordering"]))
    if not candidates:
        atomic_json(STATUS,{"status":"complete_no_candidates","stage":"offline_candidate_review",
            "selection":selection,"reason":"Neither D1 nor D2 met the predeclared evidence gate; no additional policy scenarios launched.",
            "updated_unix":time.time(),"log_path":str(LOG)})
        atomic_json(DOUT/"RUN_STATUS.json",{"status":"offline_complete_no_candidates","stage":"D_candidate_selection",
            "selection":"candidate_selection.json","updated_unix":time.time()})
        log("No D candidate met the gate; closed-loop candidate rollouts correctly skipped.")
        return 0
    outcomes=[]
    for kind,alpha,ordering in candidates:
        label=(f"D1_alpha_{alpha:.2f}" if kind=="d1" else f"D2_{ordering}")
        args=[sys.executable,str(RUNNER),"--kind",kind]
        if kind=="d1":args += ["--alpha",f"{alpha:.2f}"]
        else:args += ["--ordering",ordering]
        try:
            run_logged(f"{label}_live_smoke",args+["--smoke"])
            validation=read_json(DOUT/"validation"/label/"smoke_validation.json")
            if validation.get("status")!="passed": raise RuntimeError(f"{label} smoke did not publish a passing validation: {validation}")
            run_logged(f"{label}_nine_scenario_matrix",args+["--resume"],attempts=2)
            summary=read_json(DOUT/"closed_loop"/label/"summary.json")
            if summary.get("status")!="complete" or summary.get("scenario_count")!=9:
                raise RuntimeError(f"{label} did not finish all nine scenarios: {summary}")
            outcomes.append({"candidate":label,"status":"complete","smoke":validation,"summary":summary})
        except BaseException as exc:
            outcomes.append({"candidate":label,"status":"failed_resumable","error":repr(exc),
                "resume_command":" ".join(args+["--resume"])})
            atomic_json(DOUT/"candidate_outcomes.json",{"selection":selection,"outcomes":outcomes,"updated_unix":time.time()})
            atomic_json(STATUS,{"status":"failed_resumable","stage":f"{label}_execution","error":repr(exc),
                "selection":selection,"outcomes":outcomes,"updated_unix":time.time(),"log_path":str(LOG),
                "resume_command":f"python {HERE}"})
            log(f"{label} failed; preserving prior successful candidates and resumable status: {exc!r}")
            return 1
        atomic_json(DOUT/"candidate_outcomes.json",{"selection":selection,"outcomes":outcomes,"updated_unix":time.time()})
    atomic_json(STATUS,{"status":"complete","stage":"candidate_matrices_complete","selection":selection,
        "outcomes":outcomes,"updated_unix":time.time(),"log_path":str(LOG)})
    atomic_json(DOUT/"RUN_STATUS.json",{"status":"complete","stage":"D_candidates_complete",
        "selection":"candidate_selection.json","outcomes":"candidate_outcomes.json","updated_unix":time.time()})
    log("Evidence-gated candidate smoke tests and selected nine-scenario matrices complete.")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        atomic_json(STATUS,{"status":"failed_resumable","stage":"candidate_continuation",
            "error":repr(exc),"worker_pid":os.getpid(),"updated_unix":time.time(),
            "resume_command":f"python {HERE}","log_path":str(LOG)})
        log(f"FAILED RESUMABLY: {exc!r}")
        raise
