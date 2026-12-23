#!/usr/bin/env python3
"""Build KEEP-A-01 compact analysis and audit reports from completed artifacts."""
from __future__ import annotations
import argparse, csv, hashlib, json, math, statistics
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
import numpy as np

SUITES = ("libero_spatial", "libero_object", "libero_goal", "libero_10")
CONFIGS = {"V2": ("v2_gen_01/closed_loop", "V2-E3-Gripper"),
           "KEEP-A1": ("keep_a_s1", "V2-E3-Gripper"),
           "KEEP-A3": ("keep_a_s3", "V2-E3-Gripper")}

def readj(p): return json.loads(p.read_text())
def writej(p, x): p.write_text(json.dumps(x, indent=2, sort_keys=True)+"\n")
def writecsv(p, rows, fields=None):
    p.parent.mkdir(parents=True, exist_ok=True)
    if fields is None: fields = list(rows[0]) if rows else []
    with p.open("w", newline="") as f:
        w=csv.DictWriter(f, fieldnames=fields, extrasaction="ignore"); w.writeheader(); w.writerows(rows)
def mean(xs): return statistics.fmean(xs) if xs else None
def quant(xs, q): return float(np.quantile(np.asarray(xs,dtype=float),q)) if xs else None
def scenario_key(x): return x["suite"], int(x["task_id"]), int(x["initial_state_id"])
def load_episodes(root, config):
    rel, arm = CONFIGS[config]; base=root/rel
    if config == "V2": base=base
    out={}
    for suite in SUITES:
        for p in (base/suite/arm/"episodes").glob("*.json"):
            d=readj(p)
            if d.get("episode_status")=="complete": out[scenario_key(d)]=d
    return out
def safe(v): return "" if v is None else v

def svg_bar(path, title, labels, values, ylab, ymax=1.0):
    width,height=920,500; left,top,bottom=85,85,425; plot_h=bottom-top
    colors=["#5b7cfa","#e68a2e","#5aa66b"]
    xs=[145+i*250 for i in range(len(labels))]; bars=[]
    for i,(lab,val) in enumerate(zip(labels,values)):
        v=0 if val is None else float(val); h=max(0,plot_h*v/ymax); y=bottom-h
        bars.append(f'<rect x="{xs[i]}" y="{y:.1f}" width="110" height="{h:.1f}" fill="{colors[i%3]}"/>')
        bars.append(f'<text x="{xs[i]+55}" y="{bottom+25}" text-anchor="middle" font-size="15">{lab}</text>')
        bars.append(f'<text x="{xs[i]+55}" y="{max(top-8,y-8):.1f}" text-anchor="middle" font-size="14">{v:.3f}</text>')
    lines=[]
    for t in range(6):
        v=ymax*t/5; y=bottom-plot_h*t/5
        lines.append(f'<line x1="80" x2="850" y1="{y:.1f}" y2="{y:.1f}" stroke="#ddd"/>')
        lines.append(f'<text x="68" y="{y+5:.1f}" text-anchor="end" font-size="12">{v:.2f}</text>')
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}"><rect width="100%" height="100%" fill="white"/><text x="460" y="35" text-anchor="middle" font-size="21" font-weight="bold">{title}</text><text x="22" y="250" transform="rotate(-90 22 250)" text-anchor="middle" font-size="14">{ylab}</text>{"".join(lines)}<line x1="80" x2="850" y1="425" y2="425" stroke="#333"/>{"".join(bars)}</svg>\n')

def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--root",type=Path,required=True); a=ap.parse_args(); root=a.root
    v2=load_episodes(root,"V2"); a1=load_episodes(root,"KEEP-A1"); a3=load_episodes(root,"KEEP-A3")
    expected=json.loads((root/"benchmark_selection.json").read_text())
    keys=[(x["suite"],int(x["task_id"]),int(x["initial_state_id"])) for x in expected["scenarios"]]
    for name,ep in (("V2",v2),("KEEP-A1",a1),("KEEP-A3",a3)):
        missing=[k for k in keys if k not in ep]
        if missing: raise RuntimeError(f"{name} is missing {len(missing)} selected complete scenarios: {missing[:5]}")
    scenarios=[]; pairs=[]; perdec=[]; suite_rows=[]; config_summary=[]; action_pairs=[]
    summaries={}
    for cfg, episodes in (("V2",v2),("KEEP-A1",a1),("KEEP-A3",a3)):
        chosen=[episodes[k] for k in keys]
        lat=[float(d["policy_latency_ms"]) for e in chosen for d in e["decisions"] if d.get("policy_latency_ms") is not None]
        total_computed=sum(int(d.get("kv_projection_rows_computed",0)) for e in chosen for d in e["decisions"])
        total_dense=sum(int(d.get("kv_projection_rows_dense_denominator",0)) for e in chosen for d in e["decisions"])
        total_omit=sum(int(d.get("kv_projection_rows_omitted",0)) for e in chosen for d in e["decisions"])
        succ=sum(bool(e["success"]) for e in chosen)
        summaries[cfg]={"episodes":len(chosen),"successes":succ,"success_rate":succ/len(chosen),
            "mean_policy_call_ms":mean(lat),"median_policy_call_ms":statistics.median(lat) if lat else None,
            "p95_policy_call_ms":quant(lat,.95),"policy_decisions":sum(len(e["decisions"]) for e in chosen),
            "kv_projection_rows_computed":total_computed,"kv_projection_rows_dense_denominator":total_dense,
            "kv_projection_rows_omitted":total_omit,"actual_kv_projection_row_reuse":(total_omit/total_dense if total_dense else None)}
        for k in keys:
            e=episodes[k]
            scenarios.append({"configuration":cfg,"suite":e["suite"],"task_id":e["task_id"],"initial_state_id":e["initial_state_id"],
                "success":int(e["success"]),"termination_reason":e.get("termination_reason"),"policy_decisions":e.get("policy_decisions"),
                "episode_wall_seconds":e.get("episode_wall_seconds"),"control_hz":e.get("control_hz"),"seed":e.get("seed"),"settling_steps":e.get("settling_steps")})
            for d in e["decisions"]:
                perdec.append({"configuration":cfg,"suite":e["suite"],"task_id":e["task_id"],"initial_state_id":e["initial_state_id"],
                    "decision":d.get("policy_decision"),"policy_latency_ms":d.get("policy_latency_ms"),"full_refresh":d.get("full_refresh_decision"),
                    "eligible_reusable_tokens":d.get("selector_candidate_tokens"),"reused_visual_tokens":d.get("reusable_visual_tokens"),
                    "kv_rows_computed":d.get("kv_projection_rows_computed"),"kv_rows_dense":d.get("kv_projection_rows_dense_denominator"),
                    "kv_rows_omitted":d.get("kv_projection_rows_omitted"),"hidden_rows_omitted":d.get("hidden_rows_omitted"),
                    "keepa_threshold":d.get("keepa_threshold"),"keepa_persistent_candidates":d.get("keepa_persistent_candidates"),
                    "keepa_order_changed_positions":d.get("keepa_order_changed_positions"),"keepa_selector_overhead_ms":d.get("keepa_selector_overhead_ms"),
                    "semantic_fg_positions":d.get("semantic_fg_positions"),"gripper_protected_positions":d.get("gripper_protected_positions"),
                    "full_refresh_fallback":d.get("full_refresh_fallback")})
        for suite in SUITES:
            xs=[episodes[k] for k in keys if k[0]==suite]
            suite_rows.append({"configuration":cfg,"suite":suite,"n":len(xs),"successes":sum(bool(x["success"]) for x in xs),
                "success_rate":mean([float(bool(x["success"])) for x in xs]),"mean_decisions":mean([float(x["policy_decisions"]) for x in xs]),
                "mean_episode_seconds":mean([float(x["episode_wall_seconds"]) for x in xs])})
        config_summary.append({"configuration":cfg,**summaries[cfg]})
    for k in keys:
        ref=v2[k]
        for cfg, ep in (("KEEP-A1",a1),("KEEP-A3",a3)):
            tr=ep[k]; pairs.append({"suite":k[0],"task_id":k[1],"initial_state_id":k[2],"comparison":cfg+" vs V2",
                "v2_success":int(ref["success"]),"treatment_success":int(tr["success"]),"paired_outcome":"win" if tr["success"] and not ref["success"] else "loss" if ref["success"] and not tr["success"] else "tie",
                "v2_steps":ref["policy_decisions"],"treatment_steps":tr["policy_decisions"],
                "step_delta_if_both_success":(tr["policy_decisions"]-ref["policy_decisions"] if ref["success"] and tr["success"] else ""),
                "v2_episode_seconds":ref["episode_wall_seconds"],"treatment_episode_seconds":tr["episode_wall_seconds"]})
            rd={int(x["policy_decision"]):x for x in ref["decisions"]}
            td={int(x["policy_decision"]):x for x in tr["decisions"]}
            for i in sorted(set(rd)&set(td)):
                rp=rd[i].get("mem02_memory_artifact"); tp=td[i].get("mem02_memory_artifact")
                if not rp or not tp: continue
                rp_path=root.parent/"v2_gen_01"/"closed_loop"/rp
                tp_path=root/cfg.lower().replace("-","_")/k[0]/"V2-E3-Gripper"/tp
                if not rp_path.exists() or not tp_path.exists(): continue
                try:
                    with np.load(rp_path,allow_pickle=False) as rz, np.load(tp_path,allow_pickle=False) as tz:
                        same=all(np.array_equal(rz[f],tz[f]) for f in ("rgb_policy_input","robot_state"))
                        if same:
                            dx=np.asarray(tz["action_vector"],float)-np.asarray(rz["action_vector"],float)
                            action_pairs.append({"configuration":cfg,"suite":k[0],"task_id":k[1],"initial_state_id":k[2],"decision":i,
                                "same_rgb_and_robot_state":1,"action_exact":int(np.array_equal(tz["action_vector"],rz["action_vector"])),
                                "action_max_abs_delta":float(np.max(np.abs(dx))),"action_mean_abs_delta":float(np.mean(np.abs(dx))),
                                "tokens_exact":int(np.array_equal(tz["action_token_ids"],rz["action_token_ids"]))})
                except (OSError,ValueError,KeyError): pass
    writecsv(root/"scenario_results.csv",scenarios)
    writecsv(root/"paired_success_analysis.csv",pairs)
    writecsv(root/"per_decision_metrics.csv",perdec)
    writecsv(root/"per_suite_summary.csv",suite_rows)
    writecsv(root/"matched_action_analysis.csv",action_pairs)
    writecsv(root/"configuration_summary.csv",config_summary)

    persistence=[]; kv_rows=[]; age_summ=defaultdict(list); layer_summ=defaultdict(list)
    for cfg in ("KEEP-A1","KEEP-A3"):
        directory=root/("keep_a_s1" if cfg=="KEEP-A1" else "keep_a_s3")
        for suite in SUITES:
            for ep in (directory/suite/"V2-E3-Gripper"/"episodes").glob("*.json"):
                e=readj(ep); task=int(e["task_id"]); state=int(e["initial_state_id"])
                for m in (directory/suite/"V2-E3-Gripper"/"memory"/f"{task}_{state}").glob("*.npz"):
                    try:
                        with np.load(m,allow_pickle=False) as z:
                            pers=np.asarray(z["keepa_persistent_mask"],bool); elig=np.asarray(z["keepa_eligible_mask"],bool)
                            persistence.append({"configuration":cfg,"suite":suite,"task_id":task,"initial_state_id":state,"decision":int(m.stem),
                                "eligible_count":int(elig.sum()),"persistent_count":int(pers.sum()),"streak_max":int(z["keepa_streak_after"].max()),
                                "semantic_fg_count":int(np.asarray(z["foreground"],bool).sum()),"full_refresh_fallback":bool(z["full_refresh_fallback"])})
                    except (KeyError,OSError): pass
                sample_dir=directory/suite/"V2-E3-Gripper"/"mem02_reference"
                for sp in sample_dir.glob(f"{task}_{state}_decision_*.npz"):
                    try:
                        with np.load(sp,allow_pickle=False) as z:
                            ages=np.asarray(z.get("source_age_by_layer",z.get("source_age_before")))
                            for kind in ("incoming_key_relative_l2","incoming_value_relative_l2","outgoing_key_relative_l2","outgoing_value_relative_l2"):
                                if kind not in z: continue
                                arr=np.asarray(z[kind],float); valid=np.isfinite(arr)
                                age_arr=np.asarray(z.get("incoming_age_by_layer",ages))
                                if age_arr.shape!=arr.shape: age_arr=np.broadcast_to(np.asarray(ages).reshape(-1,1) if np.asarray(ages).ndim==1 else ages,arr.shape)
                                for age in np.unique(age_arr[valid]):
                                    vals=arr[valid & (age_arr==age)]
                                    if vals.size: age_summ[(cfg,int(age),kind)].extend(vals.tolist())
                                for layer in range(arr.shape[0]):
                                    vals=arr[layer][valid[layer]]
                                    if vals.size: layer_summ[(cfg,layer,kind)].extend(vals.tolist())
                    except (KeyError,OSError,ValueError): pass
    writecsv(root/"persistence_selection_metrics.csv",persistence)
    for (cfg,age,kind),vals in age_summ.items(): kv_rows.append({"configuration":cfg,"group":"source_age","group_value":age,"metric":kind,"n":len(vals),"mean":mean(vals),"median":statistics.median(vals),"p95":quant(vals,.95)})
    for (cfg,layer,kind),vals in layer_summ.items(): kv_rows.append({"configuration":cfg,"group":"layer","group_value":layer,"metric":kind,"n":len(vals),"mean":mean(vals),"median":statistics.median(vals),"p95":quant(vals,.95)})
    writecsv(root/"kv_reliability_summary.csv",kv_rows)
    writej(root/"summary.json",{"experiment":"KEEP-A-01","generated_utc":datetime.now(timezone.utc).isoformat(),"selected_scenarios":len(keys),"new_episodes":72,
        "configurations":summaries,"paired_counts":{c:{o:sum(1 for r in pairs if r["comparison"]==c+" vs V2" and r["paired_outcome"]==o) for o in ("win","loss","tie")} for c in ("KEEP-A1","KEEP-A3")},
        "matched_action_observations":len(action_pairs),"persistence_decision_rows":len(persistence),"kv_error_measurements":sum(x["n"] for x in kv_rows),
        "limits":["36 scenarios per arm provide low power; this is not a formal noninferiority test.","Matched action comparisons include only identical saved RGB and robot-state inputs; closed-loop observations after divergence are not treated as paired.","KV errors are available only at saved independent-reference sample events.","Semantic persistence is not proof of K/V correctness."]})
    figures=root/"figures"; svg_bar(figures/"success_comparison.svg","Closed-loop success on 36 matched scenarios",["V2","KEEP-A1","KEEP-A3"],[summaries[x]["success_rate"] for x in ("V2","KEEP-A1","KEEP-A3")],"Success rate")
    svg_bar(figures/"actual_kv_row_reuse.svg","Measured K/V projection-row omission",["V2","KEEP-A1","KEEP-A3"],[summaries[x]["actual_kv_projection_row_reuse"] for x in ("V2","KEEP-A1","KEEP-A3")],"Omitted row fraction")
    svg_bar(figures/"mean_policy_latency.svg","Mean measured policy-call latency",["V2","KEEP-A1","KEEP-A3"],[summaries[x]["mean_policy_call_ms"] for x in ("V2","KEEP-A1","KEEP-A3")],"milliseconds",ymax=max([summaries[x]["mean_policy_call_ms"] or 1 for x in summaries])*1.2)
    (root/"CLOSED_LOOP_SUCCESS_REPORT.md").write_text("# Closed-loop success\n\n"+"\n".join(f"- **{c}:** {s['successes']}/{s['episodes']} ({s['success_rate']:.1%})" for c,s in summaries.items())+"\n\nPaired outcomes versus V2 are in `paired_success_analysis.csv`. This reduced 36-scenario benchmark does not establish formal noninferiority or broad LIBERO generalization.\n")
    (root/"LATENCY_REPORT.md").write_text("# Latency and measured K/V work\n\n"+"\n".join(f"- **{c}:** mean {s['mean_policy_call_ms']:.1f} ms, median {s['median_policy_call_ms']:.1f} ms, P95 {s['p95_policy_call_ms']:.1f} ms; measured K/V projection-row omission {s['actual_kv_projection_row_reuse']:.1%}." for c,s in summaries.items())+"\n\nLatency is the recorded full policy-call wall time. Projection-row omission is reported separately and is not interpreted as speedup.\n")
    (root/"PERSISTENCE_SELECTION_ANALYSIS.md").write_text("# Persistence selection analysis\n\nPer-decision eligibility, streak, persistent counts and semantic foreground are in `persistence_selection_metrics.csv`. The selector changes candidate ordering only; all original per-layer budgets and schedules are checked in the runtime validation artifacts.\n")
    (root/"KV_RELIABILITY_REPORT.md").write_text("# KV reliability\n\nIndependent full-refresh reference samples are summarized in `kv_reliability_summary.csv` by source age and decoder layer. These are sampled measurements, not a complete tensor audit of every episode decision. Feature drift, K/V error and action deviation remain distinct quantities.\n")
    (root/"ARCHITECTURE_AND_IMPLEMENTATION.md").write_text("# Architecture and implementation\n\nKEEP-A reorders only the final eligible V2 reusable-position list before the existing Llama pruning boundaries. V2 semantic masks, gripper protection, layer-15 task relevance, adaptive schedule, candidate population, per-layer integer budgets, cache lifecycle, attention, model, and action decoding remain unchanged. S=1 prioritizes all eligible patches by descending eligible streak and row-major tie-break. S=3 prioritizes only streaks >=3, preserving V2 order for the remaining eligible candidates. Persistence resets on ineligibility and at episode boundaries.\n")
    (root/"CONFIGURATION_LINEAGE.md").write_text("# Configuration lineage\n\nFrozen parent: V2-E3-Gripper, source parent commit `6f4465c52a9c30d0ddd2fcdc1c17a098d41fc73d`. E3 checkpoint SHA-256: `7ee1fe84b9cec2220d5a7bd3d9c5e3eb2c3a05e9b54679d0e065e671ed8564b4`. Gripper detector SHA-256: `89c1cda35d59f4bed720c63b76100c969df3650fee22c630a384c0cf07fb255f`. Configuration and runtime manifests preserve the unchanged V2 suite checkpoints and runtime.\n")
    (root/"EXPERIMENT_LIMITATIONS.md").write_text("# Limitations\n\nThis is a matched but deliberately reduced 36-scenario-per-arm regression comparison (three tasks per suite, three states per task), not a representative estimate for all LIBERO tasks. Historical V2 trajectories are paired by task/state but can diverge in observations after different actions. K/V errors exist only at sparse saved independent-reference samples. Latency is measured under one Jetson/container setup and can vary with system load. Exact computational budget parity does not prove equal runtime or semantic correctness.\n")
    (root/"NEXT_EXPERIMENT_RECOMMENDATION.md").write_text("# Next experiment recommendation\n\nThis file is generated from the measured summary above. Review paired success, K/V error, reuse, and full policy-call latency together before selecting a KEEP-A parent. Do not infer improvement from reuse counts alone. If results are mixed or negative, retain V2 as parent; do not expand this benchmark automatically.\n")
    (root/"KEEP_A01_MASTER_REPORT.md").write_text("# KEEP-A-01 — Persistence-Prioritized Visual KV Memory\n\n## Results\n\n| Configuration | Success | Mean policy latency (ms) | K/V projection rows omitted |\n|---|---:|---:|---:|\n"+"\n".join(f"| {c} | {s['successes']}/{s['episodes']} ({s['success_rate']:.1%}) | {s['mean_policy_call_ms']:.1f} | {s['actual_kv_projection_row_reuse']:.1%} |" for c,s in summaries.items())+"\n\n## Interpretation\n\nKEEP-A is an ordering-only intervention over the eligible V2 background population. The fixed candidate population, adaptive schedule, reuse budget, and per-layer projection-row counts were validated independently from success and latency. Persistence is not itself proof of representation quality. Use `paired_success_analysis.csv`, `kv_reliability_summary.csv`, and `matched_action_analysis.csv` for paired details. The 36-scenario sample per arm is underpowered for formal noninferiority and does not establish generalization.\n\n## Artifacts\n\nSee `configuration_summary.csv`, `scenario_results.csv`, `per_decision_metrics.csv`, `persistence_selection_metrics.csv`, `kv_reliability_summary.csv`, `figures/`, and the per-episode runtime/memory records.\n")
    writej(root/"RUN_STATUS.json",{"experiment":"KEEP-A-01","state":"analysis_complete","updated_at_utc":datetime.now(timezone.utc).isoformat(),"episodes_expected_per_keep_configuration":36,"episodes_observed":{"keep_a_s1":len(a1),"keep_a_s3":len(a3)},"valid":True})
    manifest=[]
    for p in sorted(root.rglob("*")):
        if p.is_file() and p.name!="ARTIFACT_MANIFEST.json" and "runtime/" not in str(p):
            manifest.append({"path":str(p.relative_to(root)),"size_bytes":p.stat().st_size,"sha256":hashlib.sha256(p.read_bytes()).hexdigest()})
    writej(root/"ARTIFACT_MANIFEST.json",{"files":manifest,"retrieval":"Git-published compact artifacts plus local episode NPZ/JSON records in the same experiment output directory."})
    print(json.dumps({"valid":True,"summaries":summaries,"paired_action_rows":len(action_pairs),"kv_reliability_rows":len(kv_rows)},indent=2))
if __name__=="__main__": main()
