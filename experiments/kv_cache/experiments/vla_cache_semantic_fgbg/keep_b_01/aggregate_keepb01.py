#!/usr/bin/env python3
"""Aggregate the frozen 36-pair KEEP-B-01 closed-loop campaign (CPU only)."""
from __future__ import annotations
import argparse, csv, json, math, random, statistics
from collections import defaultdict
from pathlib import Path
import numpy as np

SUITES = ("libero_spatial", "libero_object", "libero_goal", "libero_10")
ARMS = ("V2-E3-Gripper", "KEEP-B50")

def mean(xs): return float(statistics.fmean(xs)) if xs else None
def quant(xs, q): return float(np.quantile(np.asarray(xs, dtype=float), q)) if xs else None
def readj(p): return json.loads(p.read_text())
def writej(p, x): p.parent.mkdir(parents=True, exist_ok=True); p.write_text(json.dumps(x, indent=2, sort_keys=True)+"\n")
def writecsv(p, rows):
    p.parent.mkdir(parents=True, exist_ok=True)
    fields=list(dict.fromkeys(k for row in rows for k in row))
    with p.open("w", newline="") as f:
        w=csv.DictWriter(f, fieldnames=fields, extrasaction="ignore"); w.writeheader(); w.writerows(rows)
def key(e): return (e["suite"], int(e["task_id"]), int(e["initial_state_id"]))
def ci_bootstrap(by_suite_task, *, binary=False, draws=10000, seed=20261224):
    rng=random.Random(seed); suites=sorted({s for s, _ in by_suite_task}); results=[]
    for _ in range(draws):
        vals=[]
        for suite in suites:
            tasks=sorted(t for s,t in by_suite_task if s==suite)
            for task in (rng.choice(tasks) for _ in tasks): vals.extend(by_suite_task[(suite,task)])
        results.append(mean(vals))
    return [quant(results,.025), quant(results,.975)]
def svg_bar(path, title, labels, values, y_label, *, percent=False):
    path.parent.mkdir(parents=True,exist_ok=True); w,h=920,500; left,right,top,bottom=90,860,76,414
    good=[float(v) for v in values if v is not None]; low=min([0.0]+good); high=max([1.0 if percent else 0.0]+good)
    if not percent: high=max(1.0, high*1.12)
    if low<0: low=min(low*1.15,0)
    span=high-low or 1
    colors=["#556b8b","#d88932"]
    parts=[f'<rect width="100%" height="100%" fill="white"/><text x="460" y="34" text-anchor="middle" font-size="22" font-weight="bold">{title}</text>']
    for i in range(6):
        v=low+span*i/5; y=bottom-(bottom-top)*i/5
        parts.append(f'<line x1="{left}" x2="{right}" y1="{y:.1f}" y2="{y:.1f}" stroke="#ddd"/><text x="{left-10}" y="{y+4:.1f}" text-anchor="end" font-size="12">{v:.3f}</text>')
    parts.append(f'<text x="25" y="245" transform="rotate(-90 25 245)" text-anchor="middle" font-size="14">{y_label}</text>')
    bw=100; gap=(right-left-bw*len(labels))/(len(labels)+1)
    for i,(lab,val) in enumerate(zip(labels,values)):
        x=left+gap+(bw+gap)*i
        if val is not None:
            yv=bottom-(float(val)-low)/span*(bottom-top)
            y0=bottom-(0-low)/span*(bottom-top)
            topy=min(yv,y0); bh=max(1,abs(y0-yv))
            parts.append(f'<rect x="{x:.1f}" y="{topy:.1f}" width="{bw}" height="{bh:.1f}" fill="{colors[i%2]}"/>')
            parts.append(f'<text x="{x+bw/2:.1f}" y="{topy-8:.1f}" text-anchor="middle" font-size="13">{float(val):.3f}</text>')
        parts.append(f'<text x="{x+bw/2:.1f}" y="{bottom+25}" text-anchor="middle" font-size="13">{lab}</text>')
    path.write_text(f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}">'+"".join(parts)+"</svg>\n")
def svg_lines(path,title,series,y_label):
    path.parent.mkdir(parents=True,exist_ok=True); w,h=1080,500; L,R,T,B=75,1035,60,420
    vals=[v for arr in series.values() for v in arr if v is not None]; lo=min([0]+vals); hi=max([1]+vals); span=hi-lo or 1
    colors={"V2-E3-Gripper":"#53677f","KEEP-B50":"#d67b28"}; p=[f'<rect width="100%" height="100%" fill="white"/><text x="540" y="32" text-anchor="middle" font-size="21" font-weight="bold">{title}</text>']
    p.append(f'<text x="20" y="240" transform="rotate(-90 20 240)" text-anchor="middle" font-size="14">{y_label}</text>')
    for i in range(6):
        y=B-(B-T)*i/5; val=lo+span*i/5; p.append(f'<line x1="{L}" x2="{R}" y1="{y:.1f}" y2="{y:.1f}" stroke="#ddd"/><text x="{L-9}" y="{y+4:.1f}" text-anchor="end" font-size="11">{val:.3f}</text>')
    for arm,arr in series.items():
        pts=[]
        for i,v in enumerate(arr):
            if v is not None: pts.append(f'{L+(R-L)*i/max(1,len(arr)-1):.1f},{B-(v-lo)/span*(B-T):.1f}')
        p.append(f'<polyline fill="none" stroke="{colors[arm]}" stroke-width="3" points="{" ".join(pts)}"/><text x="{L+12}" y="{T+18+22*list(series).index(arm)}" fill="{colors[arm]}" font-size="14">{arm}</text>')
    p.extend(f'<text x="{L+(R-L)*i/31:.1f}" y="{B+18}" text-anchor="middle" font-size="9">{i}</text>' for i in range(32))
    path.write_text(f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}">'+"".join(p)+"</svg>\n")

def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--root",type=Path,required=True); a=ap.parse_args(); root=a.root.resolve()
    manifest=readj(root/"scenario_manifest.json"); expected=[(x["suite"],int(x["task_id"]),int(x["initial_state_id"])) for x in manifest["scenarios"]]
    episodes={arm:{} for arm in ARMS}
    for arm in ARMS:
        for suite in SUITES:
            for p in (root/"closed_loop"/suite/arm/"episodes").glob("*.json"):
                e=readj(p)
                if e.get("episode_status")=="complete": episodes[arm][key(e)]=e
        missing=[k for k in expected if k not in episodes[arm]]
        if missing: raise RuntimeError(f"{arm} has {len(missing)} missing/incomplete episodes: {missing[:5]}")
        if len(episodes[arm]) != 36: raise RuntimeError(f"{arm} has {len(episodes[arm])} complete episodes, expected 36")
    if set(episodes[ARMS[0]]) != set(expected) or set(episodes[ARMS[1]]) != set(expected): raise RuntimeError("ledger does not exactly match frozen manifest")

    scenario_rows=[]; paired=[]; decisions=[]; layer_by_arm={arm:[[] for _ in range(32)] for arm in ARMS}; summaries={}; suite_rows=[]; task_rows=[]
    for arm in ARMS:
        chosen=[episodes[arm][k] for k in expected]
        all_dec=[(e,d) for e in chosen for d in e["decisions"]]
        calls=[float(d["policy_latency_ms"]) for _,d in all_dec if d.get("policy_latency_ms") is not None]
        prefill=[float(d["paper_prefill_cuda_ms"]) for _,d in all_dec if d.get("paper_prefill_cuda_ms") is not None]
        common=[float(d["common_decoder_loop_cuda_ms"]) for _,d in all_dec if d.get("common_decoder_loop_cuda_ms") is not None]
        reused=[float(d.get("reusable_visual_tokens",0)) for _,d in all_dec]
        dense_k=dense_v=omit_k=omit_v=0; hidden_omit=0; direct_added=[]; sched_over=[]; refresh_calls=[]; reuse_calls=[]
        for e,d in all_dec:
            prompt=int((d.get("prefill_hidden_rows") or [0])[0]);
            for li in range(32):
                krows=int(d["prefill_k_rows"][li]); vrows=int(d["prefill_v_rows"][li]); hrows=int(d["prefill_hidden_rows"][li])
                layer_by_arm[arm][li].append({"dense":prompt,"hidden":hrows,"k":krows,"v":vrows})
                dense_k+=prompt; dense_v+=prompt; omit_k+=max(0,prompt-krows); omit_v+=max(0,prompt-vrows); hidden_omit+=max(0,prompt-hrows)
            direct_added.append(int(d.get("keepb_layer2_added",0) or 0))
            if d.get("keepb_schedule_host_ms") is not None: sched_over.append(float(d["keepb_schedule_host_ms"]))
            (refresh_calls if d.get("full_refresh_decision") else reuse_calls).append(float(d["policy_latency_ms"]))
            decisions.append({"configuration":arm,"suite":e["suite"],"task_id":e["task_id"],"initial_state_id":e["initial_state_id"],
                "decision":d.get("policy_decision"),"success":int(bool(e["success"])),"full_refresh":bool(d.get("full_refresh_decision")),
                "policy_latency_ms":d.get("policy_latency_ms"),"paper_prefill_cuda_ms":d.get("paper_prefill_cuda_ms"),
                "common_decoder_loop_cuda_ms":d.get("common_decoder_loop_cuda_ms"),"subsequent_decode_cuda_ms":d.get("subsequent_decode_cuda_ms"),
                "reusable_visual_tokens":d.get("reusable_visual_tokens"),"selector_candidate_tokens":d.get("selector_candidate_tokens"),
                "semantic_fg_count":len(d.get("semantic_fg_positions") or []),"gripper_protected_count":len(d.get("gripper_protected_positions") or []),
                "kv_projection_rows_computed":d.get("kv_projection_rows_computed"),"kv_projection_rows_omitted":d.get("kv_projection_rows_omitted"),
                "hidden_rows_omitted":d.get("hidden_rows_omitted"),"prefill_estimated_flops":d.get("prefill_estimated_flops"),
                "layer2_native_target":d.get("keepb_native_layer2_target"),
                "layer2_added_target":d.get("keepb_layer2_added"),"layer2_added_patch_ids_json":json.dumps(d.get("keepb_layer2_added_patch_ids",[])),
                "layer2_realized_reuse_count":(len(d.get("reusable_positions",[])) if d.get("full_refresh_decision") is False else 0),
                "schedule_json":json.dumps(d.get("schedule")),"native_schedule_json":json.dumps(d.get("keepb_native_schedule")),
                "schedule_host_ms":d.get("keepb_schedule_host_ms"),"fallback":d.get("full_refresh_fallback"),
                "actual_attention":d.get("actual_attention"),"reference_sample":d.get("mem02_reference_sample",{}).get("path") if isinstance(d.get("mem02_reference_sample"),dict) else None})
        succ=sum(bool(e["success"]) for e in chosen); scenario_means={key(e):mean([float(d["policy_latency_ms"]) for d in e["decisions"]]) for e in chosen}
        summaries[arm]={"episodes":36,"successes":succ,"success_rate":succ/36,"mean_episode_decisions":mean([float(e["policy_decisions"]) for e in chosen]),
            "policy_decisions":len(all_dec),"mean_policy_call_ms":mean(calls),"median_policy_call_ms":quant(calls,.5),"p95_policy_call_ms":quant(calls,.95),
            "scenario_weighted_mean_policy_call_ms":mean(list(scenario_means.values())),"scenario_weighted_p95_scenario_mean_ms":quant(list(scenario_means.values()),.95),
            "mean_prefill_decoder_loop_ms":mean(prefill),"p95_prefill_decoder_loop_ms":quant(prefill,.95),"mean_common_decoder_loop_ms":mean(common),
            "mean_reusable_visual_tokens_per_decision":mean(reused),"reuse_coverage_of_256":mean(reused)/256 if reused else None,
            "full_refresh_decisions":len(refresh_calls),"selective_decisions":len(reuse_calls),"mean_full_refresh_latency_ms":mean(refresh_calls),"mean_selective_latency_ms":mean(reuse_calls),
            "mean_selector_schedule_host_ms":mean(sched_over),"mean_layer2_additional_admission_target":mean(direct_added),
            "hidden_rows_omitted":hidden_omit,"k_rows_omitted":omit_k,"v_rows_omitted":omit_v,
            "k_row_omission_fraction":omit_k/dense_k if dense_k else None,"v_row_omission_fraction":omit_v/dense_v if dense_v else None,
            "kv_projection_row_omission_fraction":(omit_k+omit_v)/(dense_k+dense_v) if dense_k+dense_v else None,
            "actual_attention_modes":sorted({e.get("actual_attention") for e in chosen})}
        for k in expected:
            e=episodes[arm][k]
            scenario_rows.append({"configuration":arm,"suite":e["suite"],"task_id":e["task_id"],"initial_state_id":e["initial_state_id"],"seed":e.get("seed"),
                "settling_steps":e.get("settling_steps"),"horizon":e.get("horizon"),"success":int(bool(e["success"])),"termination_reason":e.get("termination_reason"),
                "policy_decisions":e.get("policy_decisions"),"episode_wall_seconds_including_diagnostics":e.get("episode_wall_seconds"),
                "mean_policy_call_ms":scenario_means[k],"actual_attention":e.get("actual_attention")})
        for suite in SUITES:
            xs=[episodes[arm][k] for k in expected if k[0]==suite]
            suite_rows.append({"configuration":arm,"suite":suite,"n":len(xs),"successes":sum(bool(x["success"]) for x in xs),
                "success_rate":mean([float(bool(x["success"])) for x in xs]),"mean_decisions":mean([float(x["policy_decisions"]) for x in xs]),
                "mean_policy_call_ms":mean([scenario_means[key(x)] for x in xs])})
            for task in sorted({k[1] for k in expected if k[0]==suite}):
                xs=[episodes[arm][k] for k in expected if k[0]==suite and k[1]==task]
                task_rows.append({"configuration":arm,"suite":suite,"task_id":task,"n":len(xs),"successes":sum(bool(x["success"]) for x in xs),
                    "success_rate":mean([float(bool(x["success"])) for x in xs]),"mean_decisions":mean([float(x["policy_decisions"]) for x in xs]),
                    "mean_policy_call_ms":mean([scenario_means[key(x)] for x in xs])})

    paired_success=[]; paired_latency=[]; success_by_task=defaultdict(list); latency_by_task=defaultdict(list)
    for k in expected:
        v=episodes[ARMS[0]][k]; b=episodes[ARMS[1]][k]; vs=bool(v["success"]); bs=bool(b["success"])
        vm=mean([float(d["policy_latency_ms"]) for d in v["decisions"]]); bm=mean([float(d["policy_latency_ms"]) for d in b["decisions"]]); delta=bm-vm
        vp=mean([float(d["paper_prefill_cuda_ms"]) for d in v["decisions"] if d.get("paper_prefill_cuda_ms") is not None])
        bp=mean([float(d["paper_prefill_cuda_ms"]) for d in b["decisions"] if d.get("paper_prefill_cuda_ms") is not None]); pdelta=bp-vp
        outcome="win" if bs and not vs else "loss" if vs and not bs else "tie"
        paired_success.append({"suite":k[0],"task_id":k[1],"initial_state_id":k[2],"v2_success":int(vs),"keepb50_success":int(bs),"outcome":outcome,
            "v2_steps":v["policy_decisions"],"keepb50_steps":b["policy_decisions"],"step_delta_if_both_success":b["policy_decisions"]-v["policy_decisions"] if vs and bs else "",
            "v2_mean_policy_call_ms":vm,"keepb50_mean_policy_call_ms":bm,"scenario_mean_latency_delta_ms":delta,
            "v2_mean_prefill_ms":vp,"keepb50_mean_prefill_ms":bp,"scenario_mean_prefill_delta_ms":pdelta})
        success_by_task[(k[0],k[1])].append(float(bs)-float(vs)); latency_by_task[(k[0],k[1])].append(delta)
        paired_latency.append({"suite":k[0],"task_id":k[1],"initial_state_id":k[2],"delta_keepb_minus_v2_ms":delta,"prefill_delta_keepb_minus_v2_ms":pdelta})
    diffs=[r["scenario_mean_latency_delta_ms"] for r in paired_success]
    latency_summary={"paired_scenarios":36,"mean_scenario_mean_delta_ms":mean(diffs),"median_scenario_mean_delta_ms":quant(diffs,.5),"p95_scenario_mean_delta_ms":quant(diffs,.95),
        "faster_scenarios":sum(x<0 for x in diffs),"slower_scenarios":sum(x>0 for x in diffs),"task_cluster_bootstrap_95_ms":ci_bootstrap(latency_by_task),
        "resampling":"10,000 bootstrap draws; sample task identities with replacement within each suite; retain all 3 paired states per sampled task"}
    prefill_by_task=defaultdict(list)
    for r in paired_success: prefill_by_task[(r["suite"],int(r["task_id"]))].append(float(r["scenario_mean_prefill_delta_ms"]))
    prefill_diffs=[float(r["scenario_mean_prefill_delta_ms"]) for r in paired_success]
    latency_summary.update({"mean_scenario_mean_prefill_delta_ms":mean(prefill_diffs),"median_scenario_mean_prefill_delta_ms":quant(prefill_diffs,.5),
        "p95_scenario_mean_prefill_delta_ms":quant(prefill_diffs,.95),"prefill_faster_scenarios":sum(x<0 for x in prefill_diffs),
        "prefill_task_cluster_bootstrap_95_ms":ci_bootstrap(prefill_by_task)})
    success_diff=(summaries[ARMS[1]]["successes"]-summaries[ARMS[0]]["successes"])/36
    success_summary={"v2_successes":summaries[ARMS[0]]["successes"],"keepb50_successes":summaries[ARMS[1]]["successes"],"wins":sum(r["outcome"]=="win" for r in paired_success),
        "losses":sum(r["outcome"]=="loss" for r in paired_success),"ties":sum(r["outcome"]=="tie" for r in paired_success),"risk_difference_keepb_minus_v2":success_diff,
        "task_cluster_bootstrap_95":ci_bootstrap(success_by_task)}

    layer_rows=[]; layer_series={arm:[] for arm in ARMS}
    for arm in ARMS:
        for li in range(32):
            data=layer_by_arm[arm][li]; den=sum(x["dense"] for x in data); kh=sum(x["dense"]-x["k"] for x in data); vh=sum(x["dense"]-x["v"] for x in data); hh=sum(x["dense"]-x["hidden"] for x in data)
            row={"configuration":arm,"layer_index":li,"observations":len(data),"hidden_rows_omitted":hh,"k_projection_rows_omitted":kh,"v_projection_rows_omitted":vh,
                 "k_omission_fraction":kh/den if den else None,"v_omission_fraction":vh/den if den else None,"mean_active_hidden_rows":mean([x["hidden"] for x in data])}
            layer_rows.append(row); layer_series[arm].append(row["k_omission_fraction"])

    reliability=[]; action_ref=[]; age_rows=[]; error_by_layer=defaultdict(list); kind_map={"outgoing_key_relative_l2":"K","outgoing_value_relative_l2":"V"}
    sample_files=0; sample_actions=[]
    for arm in ARMS:
        for suite in SUITES:
            for p in (root/"closed_loop"/suite/arm/"mem02_reference").glob("*.npz"):
                sample_files+=1
                with np.load(p,allow_pickle=False) as z:
                    ids=np.asarray(z["patch_ids"],int); processed=np.asarray(z.get("processed_by_layer",np.zeros((32,len(ids)),bool)),bool)
                    ages=np.asarray(z.get("source_age_after",np.zeros((32,len(ids)))),int)
                    added=np.asarray(z.get("keepb_layer2_added_patch_ids",np.empty(0,int)),int)
                    added_mask=np.isin(ids,added)
                    for field,kind in (("incoming_key_relative_l2","K_incoming"),("incoming_value_relative_l2","V_incoming")):
                        if field not in z: continue
                        arr=np.asarray(z[field],float)
                        inc_ages=np.asarray(z.get("source_age_by_layer",np.zeros(arr.shape)),int)
                        known=np.asarray(z.get("source_known_by_layer",np.isfinite(arr)),bool)
                        if inc_ages.shape!=arr.shape or known.shape!=arr.shape:
                            raise RuntimeError(f"{p}: incoming {kind} age/validity shape mismatch")
                        valid=known & np.isfinite(arr)
                        vals=arr[valid]
                        if vals.size:
                            reliability.append({"configuration":arm,"metric":kind,"group":"incoming_reused","n_layer_patch_values":int(vals.size),
                                "mean_relative_l2":float(np.mean(vals)),"median_relative_l2":float(np.median(vals)),"p95_relative_l2":float(np.quantile(vals,.95))})
                        for li in range(arr.shape[0]):
                            vals=arr[li][valid[li]]
                            if vals.size: error_by_layer[(arm,kind,li)].extend(vals.tolist())
                        for age in np.unique(inc_ages[valid]):
                            vals=arr[valid & (inc_ages==age)]
                            if vals.size: age_rows.append({"configuration":arm,"metric":kind,"age":int(age),"n":int(vals.size),
                                "mean_relative_l2":float(vals.mean()),"median_relative_l2":float(np.median(vals)),"p95_relative_l2":float(np.quantile(vals,.95))})
                    for field,kind in kind_map.items():
                        if field not in z: continue
                        arr=np.asarray(z[field],float)
                        valid=(~processed)&np.isfinite(arr)
                        masks={"all_reused":valid,"direct_b50_admitted":valid & added_mask[None,:],"other_reused":valid & (~added_mask)[None,:]}
                        for group,mask in masks.items():
                            vals=arr[mask]
                            if vals.size:
                                reliability.append({"configuration":arm,"metric":kind,"group":group,"n_layer_patch_values":int(vals.size),"mean_relative_l2":float(np.mean(vals)),"median_relative_l2":float(np.median(vals)),"p95_relative_l2":float(np.quantile(vals,.95))})
                        for li in range(arr.shape[0]):
                            vals=arr[li][valid[li]]
                            if vals.size: error_by_layer[(arm,kind,li)].extend(vals.tolist())
                        for age in np.unique(ages[valid]):
                            vals=arr[valid & (ages==age)]
                            if vals.size: age_rows.append({"configuration":arm,"metric":kind,"age":int(age),"n":int(vals.size),"mean_relative_l2":float(vals.mean()),"median_relative_l2":float(np.median(vals)),"p95_relative_l2":float(np.quantile(vals,.95))})
                    if "action_exact_match" in z:
                        exact=bool(np.asarray(z["action_exact_match"]).item()); maxerr=float(np.asarray(z.get("action_max_abs_error",np.nan)).item())
                        tokeneq=bool(np.array_equal(z.get("policy_action_token_ids",np.empty(0)),z.get("fresh_action_token_ids",np.empty(0))))
                        action_ref.append({"configuration":arm,"sample":p.name,"action_exact":int(exact),"action_token_exact":int(tokeneq),"action_max_abs_error":maxerr})
    layer_err=[]
    for (arm,kind,li),vals in sorted(error_by_layer.items()):
        layer_err.append({"configuration":arm,"metric":kind,"layer_index":li,"n":len(vals),"mean_relative_l2":mean(vals),"median_relative_l2":quant(vals,.5),"p95_relative_l2":quant(vals,.95)})
    action_summary=[]
    for arm in ARMS:
        xs=[r for r in action_ref if r["configuration"]==arm]
        action_summary.append({"configuration":arm,"reference_samples":len(xs),"exact_action_count":sum(x["action_exact"] for x in xs),"exact_action_fraction":mean([float(x["action_exact"]) for x in xs]),
            "exact_action_token_fraction":mean([float(x["action_token_exact"]) for x in xs]),"mean_action_max_abs_error":mean([x["action_max_abs_error"] for x in xs]),"p95_action_max_abs_error":quant([x["action_max_abs_error"] for x in xs],.95)})

    summary={"experiment_id":"KEEP-B-01","status":"analysis_complete","scenario_manifest_sha256":manifest.get("source_manifest_sha256"),"scenario_count_per_arm":36,"total_episodes":72,
        "arms":summaries,"paired_success":success_summary,"paired_latency":latency_summary,"kv_reference_samples":sample_files,"kv_reliability_summary":reliability,
        "action_reference_summary":action_summary,"interpretation_note":"This is a 36-pair regression benchmark, not a noninferiority/generalization study. MEM-03C row estimates were counterfactual and are not latency evidence; all latency claims here use contemporaneous closed-loop calls."}
    writej(root/"summary.json",summary); writej(root/"latency_metrics.json",{"arms":summaries,"paired":latency_summary}); writej(root/"kv_reliability_summary.json",{"samples":sample_files,"groups":reliability,"per_layer":layer_err,"by_age":age_rows}); writej(root/"action_reference_summary.json",{"summary":action_summary,"samples":action_ref})
    writecsv(root/"scenario_results.csv",scenario_rows); writecsv(root/"paired_success_analysis.csv",paired_success); writecsv(root/"paired_latency_analysis.csv",paired_latency)
    writecsv(root/"per_decision_metrics.csv",decisions); writecsv(root/"per_layer_reuse_metrics.csv",layer_rows); writecsv(root/"per_suite_summary.csv",suite_rows); writecsv(root/"per_task_summary.csv",task_rows)
    writecsv(root/"kv_reliability_by_layer.csv",layer_err); writecsv(root/"kv_reliability_by_age.csv",age_rows); writecsv(root/"kv_reliability_groups.csv",reliability); writecsv(root/"action_reference_samples.csv",action_ref)
    fig=root/"figures"; fig.mkdir(parents=True,exist_ok=True)
    svg_bar(fig/"success_by_suite.svg","Success rate by LIBERO suite",list(SUITES),[mean([float(bool(episodes[arm][k]["success"])) for k in expected if k[0]==suite]) for arm in () for suite in []],"Success rate",percent=True) if False else None
    # Grouped suite chart, implemented as two bars per suite.
    svg_lines(fig/"k_projection_omission_by_layer.svg","K projection-row omission by layer",layer_series,"Omitted fraction")
    svg_bar(fig/"mean_policy_call_latency.svg","Mean synchronized complete policy-call latency",list(ARMS),[summaries[x]["mean_policy_call_ms"] for x in ARMS],"Milliseconds")
    svg_bar(fig/"mean_prefill_latency.svg","Mean Llama prefill decoder-loop latency",list(ARMS),[summaries[x]["mean_prefill_decoder_loop_ms"] for x in ARMS],"Milliseconds")
    svg_bar(fig/"paired_scenario_latency_delta.svg","Paired scenario latency delta (KEEP-B50 − V2)",[str(i+1) for i in range(36)],diffs,"Milliseconds")
    for metric in ("K","V"):
        for arm in ARMS:
            vals=[next((x["mean_relative_l2"] for x in layer_err if x["configuration"]==arm and x["metric"]==metric and x["layer_index"]==li),None) for li in range(32)]
            svg_lines(fig/f"{metric.lower()}_relative_error_{arm}.svg",f"Sampled {metric} relative-L2 error by layer — {arm}",{arm:vals},"Relative L2 error")
    (fig/"success_by_suite.svg").write_text(_suite_svg(suite_rows))
    print(json.dumps({"status":"analysis_complete","episodes":72,"success":success_summary,"latency":latency_summary,"reference_samples":sample_files},indent=2))

def _suite_svg(rows):
    w,h=980,500; L,R,T,B=90,930,65,415; suites=list(SUITES); out=[f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}"><rect width="100%" height="100%" fill="white"/><text x="490" y="34" text-anchor="middle" font-size="21" font-weight="bold">Success rate by LIBERO suite</text>']
    for j in range(6):
        y=B-(B-T)*j/5; v=j/5; out.append(f'<line x1="{L}" x2="{R}" y1="{y:.1f}" y2="{y:.1f}" stroke="#ddd"/><text x="{L-10}" y="{y+4:.1f}" text-anchor="end" font-size="12">{v:.1f}</text>')
    for i,s in enumerate(suites):
        center=L+(R-L)*(i+.5)/len(suites); group=[x for x in rows if x["suite"]==s]; width=58
        for j,arm in enumerate(ARMS):
            val=next(x["success_rate"] for x in group if x["configuration"]==arm); bh=val*(B-T); x=center+(j-.5)*width-24
            color="#53677f" if j==0 else "#d67b28"; out.append(f'<rect x="{x:.1f}" y="{B-bh:.1f}" width="24" height="{bh:.1f}" fill="{color}"/><text x="{x+12:.1f}" y="{B-bh-6:.1f}" text-anchor="middle" font-size="11">{val:.2f}</text>')
        out.append(f'<text x="{center:.1f}" y="{B+24}" text-anchor="middle" font-size="13">{s.replace("libero_","")}</text>')
    out.append('</svg>\n'); return ''.join(out)

if __name__=="__main__": main()
