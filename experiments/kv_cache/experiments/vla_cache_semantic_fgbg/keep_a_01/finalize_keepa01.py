#!/usr/bin/env python3
"""Build KEEP-A-01 compact analysis and audit reports from completed artifacts."""
from __future__ import annotations
import argparse, csv, hashlib, json, math, statistics, subprocess, random, sys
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
def quant(xs, q): return float(np.quantile(np.asarray(xs,dtype=float),q)) if len(xs)>0 else None
def wilson(successes,n,z=1.96):
    if not n:return [None,None]
    p=successes/n; den=1+z*z/n; center=(p+z*z/(2*n))/den; half=z*math.sqrt((p*(1-p)+z*z/(4*n))/n)/den
    return [max(0,center-half),min(1,center+half)]
def scenario_key(x): return x["suite"], int(x["task_id"]), int(x["initial_state_id"])
def add_kv_sample(cfg, z, age_summ, layer_summ):
    for kind in ("incoming_key_relative_l2","incoming_value_relative_l2","outgoing_key_relative_l2","outgoing_value_relative_l2"):
        if kind not in z: continue
        arr=np.asarray(z[kind],float); valid=np.isfinite(arr)
        if kind.startswith("incoming_"):
            ages=np.asarray(z["incoming_age_by_layer"])
            known=np.asarray(z["incoming_source_known_by_layer"],bool)
            valid &= known
        else:
            ages=np.asarray(z["source_age_after"])
            processed=np.asarray(z["processed_by_layer"],bool)
            valid &= ~processed  # only rows that actually retained/reused cached K/V
        if ages.shape!=arr.shape: raise ValueError(f"age/error shape mismatch for {kind}: {ages.shape} vs {arr.shape}")
        for age in np.unique(ages[valid]):
            vals=arr[valid & (ages==age)]
            if vals.size: age_summ[(cfg,int(age),kind)].extend(vals.tolist())
        for layer in range(arr.shape[0]):
            vals=arr[layer][valid[layer]]
            if vals.size: layer_summ[(cfg,layer,kind)].extend(vals.tolist())
def load_episodes(root, config):
    rel, arm = CONFIGS[config]; base=root/rel
    if config == "V2": base=root.parent/rel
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

def layer_svg(values):
    width,height=1080,480; left,right,top,bottom=80,1040,70,400; colors={"V2":"#444444","KEEP-A1":"#466be8","KEEP-A3":"#d98227"}
    parts=[]
    for t in range(6):
        y=bottom-(bottom-top)*t/5; parts.append(f'<line x1="{left}" x2="{right}" y1="{y:.1f}" y2="{y:.1f}" stroke="#ddd"/><text x="{left-10}" y="{y+4:.1f}" text-anchor="end" font-size="12">{t/5:.1f}</text>')
    for cfg,series in values.items():
        pts=[]
        for i,v in enumerate(series):
            if v is not None: pts.append(f"{left+(right-left)*i/31:.1f},{bottom-(bottom-top)*max(0,min(1,v)):.1f}")
        if pts: parts.append(f'<polyline fill="none" stroke="{colors[cfg]}" stroke-width="3" points="{" ".join(pts)}"/><text x="{left+20}" y="{top+20+list(values).index(cfg)*20}" fill="{colors[cfg]}" font-size="14">{cfg}</text>')
    parts.extend(f'<text x="{left+(right-left)*i/31:.1f}" y="{bottom+22}" text-anchor="middle" font-size="10">{i}</text>' for i in range(32))
    return f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}"><rect width="100%" height="100%" fill="white"/><text x="540" y="30" text-anchor="middle" font-size="20" font-weight="bold">Measured K/V row omission by decoder layer</text><text x="22" y="235" transform="rotate(-90 22 235)" text-anchor="middle" font-size="14">Omitted fraction vs full prompt rows</text>{"".join(parts)}</svg>\n'

def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--root",type=Path,required=True); a=ap.parse_args(); root=a.root.resolve()
    v2=load_episodes(root,"V2"); a1=load_episodes(root,"KEEP-A1"); a3=load_episodes(root,"KEEP-A3")
    expected=json.loads((root/"benchmark_selection.json").read_text())
    keys=[(x["suite"],int(x["task_id"]),int(x["initial_state_id"])) for x in expected["scenarios"]]
    for name,ep in (("V2",v2),("KEEP-A1",a1),("KEEP-A3",a3)):
        missing=[k for k in keys if k not in ep]
        if missing: raise RuntimeError(f"{name} is missing {len(missing)} selected complete scenarios: {missing[:5]}")
    if len(a1)!=36 or len(a3)!=36 or set(a1)!=set(keys) or set(a3)!=set(keys):
        raise RuntimeError("KEEP-A rollout ledger is not exactly the frozen 36-scenario manifest")
    scenarios=[]; pairs=[]; perdec=[]; layer_rows=[]; suite_rows=[]; config_summary=[]; action_pairs=[]
    summaries={}
    for cfg, episodes in (("V2",v2),("KEEP-A1",a1),("KEEP-A3",a3)):
        chosen=[episodes[k] for k in keys]
        lat=[float(d["policy_latency_ms"]) for e in chosen for d in e["decisions"] if d.get("policy_latency_ms") is not None]
        total_computed=sum(int(d.get("kv_projection_rows_computed",0)) for e in chosen for d in e["decisions"])
        total_dense=sum(int(d.get("kv_projection_rows_dense_denominator",0)) for e in chosen for d in e["decisions"])
        total_omit=sum(int(d.get("kv_projection_rows_omitted",0)) for e in chosen for d in e["decisions"])
        succ=sum(bool(e["success"]) for e in chosen)
        decs=[d for e in chosen for d in e["decisions"]]
        scenario_latency=[mean([float(d["policy_latency_ms"]) for d in e["decisions"] if d.get("policy_latency_ms") is not None]) for e in chosen]
        summaries[cfg]={"episodes":len(chosen),"successes":succ,"success_rate":succ/len(chosen),
            "success_wilson_95":wilson(succ,len(chosen)),
            "mean_policy_call_ms":mean(lat),"median_policy_call_ms":statistics.median(lat) if lat else None,
            "p95_policy_call_ms":quant(lat,.95),"policy_decisions":sum(len(e["decisions"]) for e in chosen),
            "scenario_weighted_mean_policy_call_ms":mean(scenario_latency),"scenario_weighted_latency_p95_ms":quant(scenario_latency,.95),
            "mean_reusable_visual_tokens":mean([float(d.get("reusable_visual_tokens",0) or 0) for d in decs]),
            "mean_semantic_fg_tokens":mean([float(len(d.get("semantic_fg_positions",[]) or [])) for d in decs]),
            "full_refresh_decisions":sum(bool(d.get("full_refresh_decision")) for d in decs),
            "full_refresh_fraction":mean([float(bool(d.get("full_refresh_decision"))) for d in decs]),
            "mean_selector_overhead_ms":mean([float(d.get("keepa_selector_overhead_ms",0) or 0) for d in decs if d.get("keepa_selector_overhead_ms") is not None]),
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
                layer_k=d.get("prefill_k_rows") or []
                layer_v=d.get("prefill_v_rows") or []
                layer_hidden=d.get("prefill_hidden_rows") or []
                prompt_rows=int(layer_hidden[0]) if layer_hidden else 0
                for li,(k_computed,v_computed) in enumerate(zip(layer_k,layer_v)):
                    hidden=int(layer_hidden[li]) if isinstance(layer_hidden,list) and li<len(layer_hidden) else None
                    computed=int(k_computed)+int(v_computed); dense_denom=2*prompt_rows
                    layer_rows.append({"configuration":cfg,"suite":e["suite"],"task_id":e["task_id"],"initial_state_id":e["initial_state_id"],
                        "decision":d.get("policy_decision"),"layer_index":li,"kv_projection_rows_computed":int(computed),
                        "kv_projection_rows_dense_denominator":dense_denom,"kv_projection_rows_omitted":max(0,dense_denom-int(computed)),
                        "hidden_rows_computed":hidden,"reuse_fraction":(1-float(computed)/dense_denom if dense_denom else None),
                        "full_refresh":d.get("full_refresh_decision")})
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
                "v2_episode_seconds":ref["episode_wall_seconds"],"treatment_episode_seconds":tr["episode_wall_seconds"],
                "v2_mean_policy_call_ms":mean([float(d["policy_latency_ms"]) for d in ref["decisions"] if d.get("policy_latency_ms") is not None]),
                "treatment_mean_policy_call_ms":mean([float(d["policy_latency_ms"]) for d in tr["decisions"] if d.get("policy_latency_ms") is not None]),
                "paired_mean_policy_call_delta_ms":(mean([float(d["policy_latency_ms"]) for d in tr["decisions"] if d.get("policy_latency_ms") is not None])-
                    mean([float(d["policy_latency_ms"]) for d in ref["decisions"] if d.get("policy_latency_ms") is not None]))})
            rd={int(x["policy_decision"]):x for x in ref["decisions"]}
            td={int(x["policy_decision"]):x for x in tr["decisions"]}
            for i in sorted(set(rd)&set(td)):
                rp=rd[i].get("mem02_memory_artifact"); tp=td[i].get("mem02_memory_artifact")
                if not rp or not tp: continue
                rp_path=root.parent/"v2_gen_01"/"closed_loop"/rp
                treatment_dir = "keep_a_s1" if cfg == "KEEP-A1" else "keep_a_s3"
                tp_path=root/treatment_dir/tp
                if not rp_path.exists() or not tp_path.exists(): continue
                try:
                    with np.load(rp_path,allow_pickle=False) as rz, np.load(tp_path,allow_pickle=False) as tz:
                        same=all(np.array_equal(rz[f],tz[f]) for f in ("rgb_policy_input","robot_state"))
                        if same:
                            v2_ids=np.asarray(rz["action_token_ids"],dtype=np.int64)
                            keep_ids=np.asarray(tz["action_token_ids"],dtype=np.int64)
                            token_delta=keep_ids-v2_ids
                            row={"configuration":cfg,"suite":k[0],"task_id":k[1],"initial_state_id":k[2],"decision":i,
                                "same_rgb_and_robot_state":1,"action_exact":int(np.array_equal(keep_ids,v2_ids)),
                                "tokens_exact":int(np.array_equal(keep_ids,v2_ids)),
                                "action_token_id_delta_by_dimension_json":json.dumps(token_delta.reshape(-1).tolist()),
                                "action_token_id_max_abs_delta":int(np.max(np.abs(token_delta))),
                                "action_token_id_mean_abs_delta":float(np.mean(np.abs(token_delta))),
                                "continuous_action_delta_available":False,
                                "continuous_action_note":"historical V2 memory artifact stores action token IDs but no continuous action vector"}
                            if "action_vector" in rz and "action_vector" in tz:
                                dx=np.asarray(tz["action_vector"],float)-np.asarray(rz["action_vector"],float)
                                row.update({"continuous_action_delta_available":True,"action_max_abs_delta":float(np.max(np.abs(dx))),
                                    "action_mean_abs_delta":float(np.mean(np.abs(dx))),"action_delta_by_dimension_json":json.dumps(dx.reshape(-1).tolist())})
                            action_pairs.append(row)
                except (OSError,ValueError,KeyError): pass
    paired_uncertainty={}
    # Stratified bootstrap over task identities (three tasks per suite), keeping
    # all three state outcomes from a sampled task together.
    rng=random.Random(20261223)
    for cfg, episodes in (("KEEP-A1",a1),("KEEP-A3",a3)):
        diffs={(k[0],k[1]):[] for k in keys}
        for k in keys: diffs[(k[0],k[1])].append(float(bool(episodes[k]["success"]))-float(bool(v2[k]["success"])))
        samples=[]
        for _ in range(10000):
            chosen_task_diffs=[]
            for suite in SUITES:
                task_ids=sorted({k[1] for k in keys if k[0]==suite})
                sampled=[rng.choice(task_ids) for _ in task_ids]
                chosen_task_diffs.extend(v for task in sampled for v in diffs[(suite,task)])
            samples.append(mean(chosen_task_diffs))
        point=mean([v for vals in diffs.values() for v in vals])
        paired_uncertainty[cfg]={"risk_difference_vs_v2":point,"stratified_task_cluster_bootstrap_95":[quant(samples,.025),quant(samples,.975)],
            "resampling":"10,000 bootstrap draws; resample 3 task identities with replacement within each suite; retain all 3 states per task"}
    latency_paired=[]
    for cfg in ("KEEP-A1","KEEP-A3"):
        rows=[x for x in pairs if x["comparison"]==cfg+" vs V2"]
        deltas=[float(x["paired_mean_policy_call_delta_ms"]) for x in rows]
        by_task=defaultdict(list)
        for x in rows: by_task[(x["suite"],int(x["task_id"]))].append(float(x["paired_mean_policy_call_delta_ms"]))
        boot=[]
        for _ in range(10000):
            draw=[]
            for suite in SUITES:
                tasks=sorted(t for s,t in by_task if s==suite)
                draw.extend(v for task in (rng.choice(tasks) for _ in tasks) for v in by_task[(suite,task)])
            boot.append(mean(draw))
        latency_paired.append({"configuration":cfg,"matched_scenarios":len(deltas),"mean_scenario_latency_delta_ms":mean(deltas),
            "median_scenario_latency_delta_ms":statistics.median(deltas) if deltas else None,"p95_scenario_latency_delta_ms":quant(deltas,.95),
            "faster_scenarios":sum(x<0 for x in deltas),"slower_scenarios":sum(x>0 for x in deltas),
            "task_cluster_bootstrap_95_ms":[quant(boot,.025),quant(boot,.975)],
            "resampling":"10,000 bootstrap draws; resample task identities with replacement within each suite"})
    writecsv(root/"paired_latency_analysis.csv",latency_paired)
    writecsv(root/"scenario_results.csv",scenarios)
    writecsv(root/"paired_success_analysis.csv",pairs)
    writecsv(root/"per_decision_metrics.csv",perdec)
    writecsv(root/"per_layer_reuse_metrics.csv",layer_rows)
    writecsv(root/"per_suite_summary.csv",suite_rows)
    task_rows=[]
    for cfg,episodes in (("V2",v2),("KEEP-A1",a1),("KEEP-A3",a3)):
        for suite in SUITES:
            for task in sorted({k[1] for k in keys if k[0]==suite}):
                xs=[episodes[k] for k in keys if k[0]==suite and k[1]==task]
                task_rows.append({"configuration":cfg,"suite":suite,"task_id":task,"n":len(xs),
                    "successes":sum(bool(x["success"]) for x in xs),"success_rate":mean([float(bool(x["success"])) for x in xs]),
                    "mean_decisions":mean([float(x["policy_decisions"]) for x in xs]),"mean_episode_seconds":mean([float(x["episode_wall_seconds"]) for x in xs])})
    writecsv(root/"per_task_summary.csv",task_rows)
    writecsv(root/"matched_action_analysis.csv",action_pairs)
    action_summary=[]
    for cfg in ("KEEP-A1","KEEP-A3"):
        xs=[x for x in action_pairs if x["configuration"]==cfg]
        action_summary.append({"configuration":cfg,"identical_input_observations":len(xs),"exact_action_count":sum(x["action_exact"] for x in xs),
            "exact_action_fraction":mean([x["action_exact"] for x in xs]),"token_exact_fraction":mean([x["tokens_exact"] for x in xs]),
            "mean_action_token_id_max_abs_delta":mean([x["action_token_id_max_abs_delta"] for x in xs]),
            "mean_action_token_id_mean_abs_delta":mean([x["action_token_id_mean_abs_delta"] for x in xs]),
            "continuous_action_delta_rows":sum(bool(x.get("continuous_action_delta_available")) for x in xs),
            "mean_action_max_abs_delta":mean([x["action_max_abs_delta"] for x in xs if x.get("action_max_abs_delta") is not None]),
            "p95_action_max_abs_delta":quant([x["action_max_abs_delta"] for x in xs if x.get("action_max_abs_delta") is not None],.95)})
    writecsv(root/"action_deviation_summary.csv",action_summary)
    writecsv(root/"configuration_summary.csv",config_summary)

    persistence=[]; kv_rows=[]; persistence_error_rows=[]; action_kv_rows=[]; persistence_sample_errors=[]; age_summ=defaultdict(list); layer_summ=defaultdict(list)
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
                            add_kv_sample(cfg,z,age_summ,layer_summ)
                            decision=int(sp.stem.split("decision_")[-1])
                            decision_path=directory/suite/"V2-E3-Gripper"/"memory"/f"{task}_{state}"/f"{decision:04d}.npz"
                            if not decision_path.exists():
                                raise FileNotFoundError(f"missing selector snapshot for sampled reference {decision_path}")
                            with np.load(decision_path,allow_pickle=False) as mz:
                                eligible=np.asarray(mz["keepa_eligible_mask"],bool)
                                streak=np.asarray(mz["keepa_streak_after"],int)
                            threshold=1 if cfg=="KEEP-A1" else 3
                            groups={"persistent_priority":eligible & (streak>=threshold),
                                    "eligible_fallback":eligible & (streak<threshold),
                                    "not_v2_eligible":~eligible}
                            for typ in ("incoming_key_relative_l2","incoming_value_relative_l2","outgoing_key_relative_l2","outgoing_value_relative_l2"):
                                if typ not in z: continue
                                val=np.asarray(z[typ],float)
                                row_valid=np.asarray(z["incoming_source_known_by_layer"],bool) if typ.startswith("incoming_") else (~np.asarray(z["processed_by_layer"],bool))
                                for group,mask in groups.items():
                                    combined=row_valid & mask[None,:]
                                    selected=val[combined & np.isfinite(val)]
                                    if selected.size:
                                        persistence_error_rows.append({"configuration":cfg,"suite":suite,"task_id":task,"initial_state_id":state,
                                            "decision":decision,"persistence_group":group,"metric":typ,
                                            "n":int(selected.size),"mean":mean(selected.tolist()),"median":float(np.median(selected)),"p95":quant(selected,.95)})
                            out_valid=~np.asarray(z["processed_by_layer"],bool)
                            out_k=np.asarray(z["outgoing_key_relative_l2"],float)
                            out_v=np.asarray(z["outgoing_value_relative_l2"],float)
                            def safe_mean(arr,valid):
                                vals=arr[valid & np.isfinite(arr)]
                                return float(np.mean(vals)) if vals.size else None
                            action_kv_rows.append({"configuration":cfg,"suite":suite,"task_id":task,"initial_state_id":state,
                                "decision":decision,"action_max_abs_error_vs_fresh":float(z["action_max_abs_error"]),
                                "action_exact_match_vs_fresh":bool(z["action_exact_match"]),
                                "mean_reused_outgoing_key_relative_l2":safe_mean(out_k,out_valid),
                                "mean_reused_outgoing_value_relative_l2":safe_mean(out_v,out_valid),
                                "reused_token_layer_rows":int(out_valid.sum())})
                    except (KeyError,OSError,ValueError) as exc:
                        persistence_sample_errors.append({"configuration":cfg,"suite":suite,"task_id":task,"initial_state_id":state,
                            "sample_file":sp.name,"error_type":type(exc).__name__,"error":str(exc)})
    # Historical V2 samples are the control for sampled K/V reliability, using
    # only the same 36 task/state identities.
    v2dir=root.parent/"v2_gen_01"/"closed_loop"
    for key in keys:
        suite,task,state=key; sample_dir=v2dir/suite/"V2-E3-Gripper"/"mem02_reference"
        for sp in sample_dir.glob(f"{task}_{state}_decision_*.npz"):
            try:
                with np.load(sp,allow_pickle=False) as z:
                    add_kv_sample("V2",z,age_summ,layer_summ)
            except (KeyError,OSError,ValueError): pass
    writecsv(root/"persistence_selection_metrics.csv",persistence)
    writecsv(root/"kv_error_by_persistence.csv",persistence_error_rows)
    writecsv(root/"action_kv_association.csv",action_kv_rows)
    writecsv(root/"persistence_sample_errors.csv",persistence_sample_errors)
    first_divergence=[]
    scenario_groups=defaultdict(list)
    for x in action_pairs: scenario_groups[(x["configuration"],x["suite"],x["task_id"],x["initial_state_id"])].append(x)
    for (cfg,suite,task,state),xs in scenario_groups.items():
        mismatches=sorted((x for x in xs if not x["action_exact"]),key=lambda x:int(x["decision"]))
        first_divergence.append({"configuration":cfg,"suite":suite,"task_id":task,"initial_state_id":state,
            "first_matched_input_action_token_divergence_decision":mismatches[0]["decision"] if mismatches else "",
            "matched_identical_input_count":len(xs),"matched_input_action_mismatch_count":len(mismatches),
            "interpretation":"earliest token disagreement among saved decisions whose RGB and robot state match exactly; not a claim about later unmatched trajectory divergence"})
    writecsv(root/"first_matched_action_divergence.csv",first_divergence)
    association_summary=[]
    for cfg in ("KEEP-A1","KEEP-A3"):
        rows=[x for x in action_kv_rows if x["configuration"]==cfg]
        for metric in ("mean_reused_outgoing_key_relative_l2","mean_reused_outgoing_value_relative_l2"):
            pairs0=[(float(x[metric]),float(x["action_max_abs_error_vs_fresh"])) for x in rows if x.get(metric) is not None and math.isfinite(float(x[metric])) and math.isfinite(float(x["action_max_abs_error_vs_fresh"]))]
            rho=None
            if len(pairs0)>=3:
                aa=np.asarray([v[0] for v in pairs0]); bb=np.asarray([v[1] for v in pairs0])
                if np.std(aa)>0 and np.std(bb)>0: rho=float(np.corrcoef(aa,bb)[0,1])
            association_summary.append({"configuration":cfg,"kv_metric":metric,"paired_reference_samples":len(pairs0),
                "pearson_r_with_action_max_abs_error_vs_fresh":rho,
                "interpretation":"descriptive association across sparse independent-reference samples; not causal"})
    writecsv(root/"action_kv_association_summary.csv",association_summary)
    for (cfg,age,kind),vals in age_summ.items(): kv_rows.append({"configuration":cfg,"group":"source_age","group_value":age,"metric":kind,"n":len(vals),"mean":mean(vals),"median":statistics.median(vals),"p95":quant(vals,.95)})
    for (cfg,layer,kind),vals in layer_summ.items(): kv_rows.append({"configuration":cfg,"group":"layer","group_value":layer,"metric":kind,"n":len(vals),"mean":mean(vals),"median":statistics.median(vals),"p95":quant(vals,.95)})
    writecsv(root/"kv_reliability_summary.csv",kv_rows)
    writej(root/"latency_summary.json",{"primary_measure":"full policy-call wall time recorded per decision; episode wall time reported separately",
        "overall_by_configuration":{cfg:{k:summaries[cfg][k] for k in ("mean_policy_call_ms","median_policy_call_ms","p95_policy_call_ms","scenario_weighted_mean_policy_call_ms","scenario_weighted_latency_p95_ms","policy_decisions")} for cfg in summaries},
        "paired_scenario_summary":latency_paired,"per_suite":suite_rows,
        "selector_overhead_ms_mean_by_configuration":{cfg:mean([float(r["keepa_selector_overhead_ms"]) for r in perdec if r["configuration"]==cfg and r["keepa_selector_overhead_ms"] is not None]) for cfg in ("KEEP-A1","KEEP-A3")}})
    writej(root/"summary.json",{"experiment":"KEEP-A-01","generated_utc":datetime.now(timezone.utc).isoformat(),"selected_scenarios":len(keys),"new_episodes":72,
        "configurations":summaries,"paired_counts":{c:{o:sum(1 for r in pairs if r["comparison"]==c+" vs V2" and r["paired_outcome"]==o) for o in ("win","loss","tie")} for c in ("KEEP-A1","KEEP-A3")},
        "paired_uncertainty":paired_uncertainty,
        "matched_action_observations":len(action_pairs),"persistence_decision_rows":len(persistence),
        "kv_error_values_by_source_age_and_metric":sum(len(v) for v in age_summ.values()),
        "limits":["36 scenarios per arm provide low power; this is not a formal noninferiority test.","Matched action comparisons include only identical saved RGB and robot-state inputs; closed-loop observations after divergence are not treated as paired.","KV errors are available only at saved independent-reference sample events.","Semantic persistence is not proof of K/V correctness."]})
    # Validate every saved decision artifact against the V2 candidate population
    # and exact pinned boundary-prefix arithmetic before calling analysis complete.
    # The supervisor may invoke this file by absolute path from a different
    # working directory. Make package resolution independent of that cwd.
    repository_root=Path(__file__).resolve().parents[5]
    if str(repository_root) not in sys.path:
        sys.path.insert(0,str(repository_root))
    from experiments.kv_cache.experiments.vla_cache_semantic_fgbg.keep_a_01.persistence_selector import boundary_prefixes
    validation_rows=[]; runtime_manifests={}
    for cfg,episodes in (("KEEP-A1",a1),("KEEP-A3",a3)):
        droot=root/("keep_a_s1" if cfg=="KEEP-A1" else "keep_a_s3")
        for suite in SUITES:
            runtime=droot/suite/"V2-E3-Gripper"/"RUNTIME_MANIFEST.json"
            if runtime.exists(): runtime_manifests[f"{cfg}/{suite}"]=readj(runtime)
        for key in keys:
            e=episodes[key]; task,state=int(e["task_id"]),int(e["initial_state_id"])
            mdir=droot/e["suite"]/"V2-E3-Gripper"/"memory"/f"{task}_{state}"
            for decision in e["decisions"]:
                mp=mdir/f"{int(decision['policy_decision']):04d}.npz"
                if not mp.exists(): raise RuntimeError(f"missing persistent decision artifact {mp}")
                with np.load(mp,allow_pickle=False) as z:
                    v2pos=np.asarray(z["keepa_v2_reusable_positions"],dtype=np.int64)
                    ordered=np.asarray(z["keepa_ordered_positions"],dtype=np.int64)
                    runtimepos=np.asarray(z["runtime_reusable_positions"],dtype=np.int64)
                    if set(v2pos.tolist())!=set(ordered.tolist()) or set(ordered.tolist())!=set(runtimepos.tolist()):
                        raise RuntimeError(f"candidate population changed at {cfg} {key} step {decision['policy_decision']}")
                    schedule=np.asarray(z["runtime_layer_schedule"],dtype=np.float32)
                    prefixes=json.loads(str(z["keepa_boundary_prefixes_json"][0]))
                    calculated=boundary_prefixes(ordered,schedule) if ordered.size else {}
                    if prefixes!=calculated: raise RuntimeError(f"pruning boundary mismatch at {cfg} {key} step {decision['policy_decision']}")
                    processed=np.asarray(z["processed_by_layer"],dtype=bool)
                    if processed.shape!=(32,256): raise RuntimeError(f"processed patch shape mismatch at {cfg} {key} step {decision['policy_decision']}")
                    expected_processed=np.ones((32,256),dtype=bool)
                    selected_count=0
                    for layer in range(32):
                        if str(layer) in calculated:
                            selected_count=max(selected_count,len(calculated[str(layer)]))
                        if selected_count:
                            patch_ids=np.asarray(ordered[:selected_count],dtype=np.int64)-1
                            if np.any((patch_ids<0)|(patch_ids>=256)):
                                raise RuntimeError(f"absolute visual position outside patch grid at {cfg} {key} step {decision['policy_decision']}")
                            expected_processed[layer,patch_ids]=False
                    if not np.array_equal(processed,expected_processed):
                        mismatch=int(np.count_nonzero(processed!=expected_processed))
                        raise RuntimeError(f"observed K/V processed mask differs from exact boundary prefix at {cfg} {key} step {decision['policy_decision']}: {mismatch} cells")
                    validation_rows.append({"configuration":cfg,"suite":e["suite"],"task_id":task,"initial_state_id":state,
                        "decision":int(decision["policy_decision"]),"candidate_population_exact":True,"runtime_positions_exact":True,
                        "boundary_prefix_arithmetic_exact":True,"processed_geometry_32x256":True,"observed_processed_mask_exact":True,
                        "boundary_selected_counts_json":json.dumps({k:len(v) for k,v in prefixes.items()},sort_keys=True)})
    writecsv(root/"validation_decision_ledger.csv",validation_rows)
    val={"valid":True,"expected_scenarios_per_configuration":36,"observed_scenarios":{"KEEP-A1":len(a1),"KEEP-A3":len(a3)},
        "matched_scenarios_each":36,"per_decision_invariants_checked":len(validation_rows),
        "invariants":["same eligible candidate population","runtime ordered list is a permutation of inherited V2 candidates","exact boundary-prefix integer arithmetic","32x256 processed-patch tensor geometry","observed per-layer processed mask exactly equals the expected cumulative selected prefixes"],
        "coverage_by_suite":{s:{c:sum(1 for r in validation_rows if r["configuration"]==c and r["suite"]==s) for c in ("KEEP-A1","KEEP-A3")} for s in SUITES}}
    writej(root/"ANALYSIS_VALIDATION.json",val)
    implementation_commit=subprocess.check_output(["git","-C",str(Path(__file__).resolve().parents[5]),"rev-parse","HEAD"],text=True).strip()
    experiment_manifest={"experiment":"KEEP-A-01","parent_v2_commit":"6f4465c52a9c30d0ddd2fcdc1c17a098d41fc73d",
        "implementation_commit_before_final_report":implementation_commit,"branch":"thesis/trackb-keep-a-01",
        "configuration_path":"configuration.json","selection_path":"benchmark_selection.json","runtime_manifests":runtime_manifests,
        "scenario_counts":{"historical_v2":len(v2),"keep_a_s1":len(a1),"keep_a_s3":len(a3)},"seed":7,"settling_steps":10,
        "frozen_weights":{"e3_sha256":"7ee1fe84b9cec2220d5a7bd3d9c5e3eb2c3a05e9b54679d0e065e671ed8564b4","gripper_sha256":"89c1cda35d59f4bed720c63b76100c969df3650fee22c630a384c0cf07fb255f"}}
    writej(root/"EXPERIMENT_MANIFEST.json",experiment_manifest)
    runt={"runtime_by_configuration_suite":{k:{key:v.get(key) for key in ("torch","transformers","cuda","gpu","attention_backend","selector_strategy","source_files","container_image","container_id") if key in v} for k,v in runtime_manifests.items()}}
    writej(root/"RUNTIME_MANIFEST.json",runt)
    figures=root/"figures"; svg_bar(figures/"success_comparison.svg","Closed-loop success on 36 matched scenarios",["V2","KEEP-A1","KEEP-A3"],[summaries[x]["success_rate"] for x in ("V2","KEEP-A1","KEEP-A3")],"Success rate")
    svg_bar(figures/"actual_kv_row_reuse.svg","Measured K/V projection-row omission",["V2","KEEP-A1","KEEP-A3"],[summaries[x]["actual_kv_projection_row_reuse"] for x in ("V2","KEEP-A1","KEEP-A3")],"Omitted row fraction")
    svg_bar(figures/"mean_policy_latency.svg","Mean measured policy-call latency",["V2","KEEP-A1","KEEP-A3"],[summaries[x]["mean_policy_call_ms"] for x in ("V2","KEEP-A1","KEEP-A3")],"milliseconds",ymax=max([summaries[x]["mean_policy_call_ms"] or 1 for x in summaries])*1.2)
    bylayer=defaultdict(list)
    for row in layer_rows:
        if row["configuration"] in ("V2","KEEP-A1","KEEP-A3") and row["reuse_fraction"] is not None:
            bylayer[(row["configuration"],row["layer_index"])].append(row["reuse_fraction"])
    layer_means={cfg:[mean(bylayer[(cfg,i)]) for i in range(32)] for cfg in ("V2","KEEP-A1","KEEP-A3")}
    (root/"figures"/"per_layer_reuse.svg").write_text(layer_svg(layer_means))
    (root/"CLOSED_LOOP_SUCCESS_REPORT.md").write_text("# Closed-loop success\n\n"+"\n".join(f"- **{c}:** {s['successes']}/{s['episodes']} ({s['success_rate']:.1%}), Wilson 95% interval [{s['success_wilson_95'][0]:.1%}, {s['success_wilson_95'][1]:.1%}]" for c,s in summaries.items())+"\n\nPaired outcomes and task-cluster bootstrap intervals versus V2 are in `paired_success_analysis.csv` and `summary.json`. This reduced 36-scenario benchmark does not establish formal noninferiority or broad LIBERO generalization.\n")
    (root/"LATENCY_REPORT.md").write_text("# Latency and measured K/V work\n\n"+"\n".join(f"- **{c}:** decision-weighted mean {s['mean_policy_call_ms']:.1f} ms, median {s['median_policy_call_ms']:.1f} ms, P95 {s['p95_policy_call_ms']:.1f} ms; scenario-weighted mean {s['scenario_weighted_mean_policy_call_ms']:.1f} ms; measured K/V projection-row omission {s['actual_kv_projection_row_reuse']:.1%}." for c,s in summaries.items())+"\n\nMatched scenario-weighted latency deltas versus V2 are in `paired_latency_analysis.csv`. Latency is the recorded full policy-call wall time. Projection-row omission is reported separately and is not interpreted as speedup.\n")
    (root/"PERSISTENCE_SELECTION_ANALYSIS.md").write_text("# Persistence selection analysis\n\nPer-decision eligibility, streak, persistent counts and semantic foreground are in `persistence_selection_metrics.csv`. The selector changes candidate ordering only; all original per-layer budgets and schedules are checked in the runtime validation artifacts.\n")
    (root/"KV_RELIABILITY_REPORT.md").write_text("# KV reliability\n\nIndependent full-refresh reference samples are summarized in `kv_reliability_summary.csv` by source age and decoder layer. These are sampled measurements, not a complete tensor audit of every episode decision. Feature drift, K/V error and action deviation remain distinct quantities.\n")
    (root/"ARCHITECTURE_AND_IMPLEMENTATION.md").write_text("# Architecture and implementation\n\nKEEP-A reorders only the final eligible V2 reusable-position list before the existing Llama pruning boundaries. V2 semantic masks, gripper protection, layer-15 task relevance, adaptive schedule, candidate population, per-layer integer budgets, cache lifecycle, attention, model, and action decoding remain unchanged. S=1 prioritizes all eligible patches by descending eligible streak and row-major tie-break. S=3 prioritizes only streaks >=3, preserving V2 order for the remaining eligible candidates. Persistence resets on ineligibility and at episode boundaries.\n")
    (root/"CONFIGURATION_LINEAGE.md").write_text("# Configuration lineage\n\nFrozen parent: V2-E3-Gripper, source parent commit `6f4465c52a9c30d0ddd2fcdc1c17a098d41fc73d`. E3 checkpoint SHA-256: `7ee1fe84b9cec2220d5a7bd3d9c5e3eb2c3a05e9b54679d0e065e671ed8564b4`. Gripper detector SHA-256: `89c1cda35d59f4bed720c63b76100c969df3650fee22c630a384c0cf07fb255f`. Configuration and runtime manifests preserve the unchanged V2 suite checkpoints and runtime.\n")
    (root/"EXPERIMENT_LIMITATIONS.md").write_text("# Limitations\n\nThis is a matched but deliberately reduced 36-scenario-per-arm regression comparison (three tasks per suite, three states per task), not a representative estimate for all LIBERO tasks. Historical V2 trajectories are paired by task/state but can diverge in observations after different actions. K/V errors exist only at sparse saved independent-reference samples. Latency is measured under one Jetson/container setup and can vary with system load. Exact computational budget parity does not prove equal runtime or semantic correctness.\n")
    (root/"NEXT_EXPERIMENT_RECOMMENDATION.md").write_text("# Next experiment recommendation\n\nThis file is generated from the measured summary above. Review paired success, K/V error, reuse, and full policy-call latency together before selecting a KEEP-A parent. Do not infer improvement from reuse counts alone. If results are mixed or negative, retain V2 as parent; do not expand this benchmark automatically.\n")
    paired_text="; ".join(f"{c}: {v['risk_difference_vs_v2']:+.1%} success risk difference (task-cluster bootstrap 95% [{v['stratified_task_cluster_bootstrap_95'][0]:+.1%}, {v['stratified_task_cluster_bootstrap_95'][1]:+.1%}])" for c,v in paired_uncertainty.items())
    layers_valid=all(x["boundary_prefix_arithmetic_exact"] and x["runtime_positions_exact"] and
                     x["observed_processed_mask_exact"] for x in validation_rows)
    kv_means={}
    for cfg in ("V2","KEEP-A1","KEEP-A3"):
        for kind in ("incoming_key_relative_l2","incoming_value_relative_l2","outgoing_key_relative_l2","outgoing_value_relative_l2"):
            vals=age_summ.get((cfg,0,kind),[])
            if not vals: vals=[v for (c,age,kd),vs in age_summ.items() if c==cfg and kd==kind for v in vs]
            kv_means[f"{cfg}/{kind}"]=mean(vals)
    (root/"KEEP_A01_MASTER_REPORT.md").write_text("# KEEP-A-01 — Persistence-Prioritized Visual KV Memory\n\n## Scope and implementation\n\nV2-E3-Gripper is the frozen control. KEEP-A1 (S=1) and KEEP-A3 (S=3) only reorder eligible background KV-reuse candidates. E3 scores, gripper protection, layer-15 task relevance, candidate population, adaptive schedule, integer budget, cache lifecycle, model and action decoding remain inherited. Selection is persistent streak descending, row-major for ties; nonqualified candidates retain the V2 order.\n\nThe benchmark uses 12 deterministically selected tasks (three per suite) and three states each. V2 is historical; only 72 KEEP-A episodes were newly run.\n\n## Results\n\n| Configuration | Success | Mean reusable visual tokens/decision | K/V row omission | Mean policy latency (ms) |\n|---|---:|---:|---:|---:|\n"+"\n".join(f"| {c} | {s['successes']}/{s['episodes']} ({s['success_rate']:.1%}) | {s['mean_reusable_visual_tokens']:.1f} | {s['actual_kv_projection_row_reuse']:.1%} | {s['mean_policy_call_ms']:.1f} |" for c,s in summaries.items())+"\n\nPaired success differences: "+paired_text+". These intervals resample tasks within suite and retain all three states per task; they are descriptive, not formal noninferiority claims.\n\n## Hypothesis assessment\n\n- **H1, persistence improves K/V reliability:** compare sparse independent-reference relative K/V errors in `kv_reliability_summary.csv` and `kv_error_by_persistence.csv`. Means (source-age pooled only where age cells exist): `"+json.dumps(kv_means,sort_keys=True)+"`. This evidence is limited to sampled reference events and does not prove persistence is a reliable proxy for every token.\n- **H2, computational parity:** "+("supported at the validated boundary arithmetic and per-decision mask geometry level" if layers_valid else "not supported; see validation failures")+". Per-layer rows and candidate populations remain separately recorded.\n- **H3, S=3 conservatism:** evaluate age-stratified errors and reuse counts; any reduction in K/V error must be weighed against candidate/reuse coverage.\n- **H4, success preservation:** "+"; ".join(f"{c} paired risk difference {v['risk_difference_vs_v2']:+.1%}" for c,v in paired_uncertainty.items())+". The −5 pp reference margin is descriptive only.\n- **H5, practical efficiency:** measured full policy-call latency is reported separately from row omission. No latency improvement is claimed from projection counts alone.\n\n## Limits\n\nOnly 36 scenario identities per arm were evaluated. Tasks are clustered (three per suite); historical trajectories are not identical after action divergence. K/V error and action comparison are available only where an independent reference sample exists; action rows are matched only for identical saved RGB and robot-state inputs. This is a regression benchmark, not broad LIBERO generalization.\n\n## Detailed artifacts\n\nSee `CLOSED_LOOP_SUCCESS_REPORT.md`, `PERSISTENCE_SELECTION_ANALYSIS.md`, `KV_RELIABILITY_REPORT.md`, `LATENCY_REPORT.md`, `per_suite_summary.csv`, `per_task_summary.csv`, `paired_success_analysis.csv`, `per_layer_reuse_metrics.csv`, `kv_error_by_persistence.csv`, `action_deviation_summary.csv`, `matched_action_analysis.csv`, `validation_decision_ledger.csv`, and `figures/`. Raw per-step arrays remain local and are indexed by checksums in `ARTIFACT_MANIFEST.json`.\n")
    writej(root/"RUN_STATUS.json",{"experiment":"KEEP-A-01","state":"analysis_complete","updated_at_utc":datetime.now(timezone.utc).isoformat(),"episodes_expected_per_keep_configuration":36,"episodes_observed":{"keep_a_s1":len(a1),"keep_a_s3":len(a3)},"valid":True})
    manifest=[]
    for p in sorted(root.rglob("*")):
        if p.is_file() and p.name!="ARTIFACT_MANIFEST.json" and "runtime/" not in str(p):
            manifest.append({"path":str(p.relative_to(root)),"size_bytes":p.stat().st_size,"sha256":hashlib.sha256(p.read_bytes()).hexdigest()})
    writej(root/"ARTIFACT_MANIFEST.json",{"files":manifest,"retrieval":"Git-published compact artifacts plus local episode NPZ/JSON records in the same experiment output directory."})
    # Publish only compact source/reports/configuration/figures. Raw per-step
    # NPZ and episode JSON remain local; their locations and hashes are indexed.
    gitroot=Path(__file__).resolve().parents[5]
    source_rel="experiments/kv_cache/experiments/vla_cache_semantic_fgbg/keep_a_01"
    for sp in sorted((gitroot/source_rel).glob("*.py")):
        subprocess.run(["git","-C",str(gitroot),"add","-f",str(sp.relative_to(gitroot))],check=True)
    publish_files=[p for p in root.iterdir() if p.is_file() and p.suffix.lower() in (".md",".json",".csv")]
    for p in publish_files: subprocess.run(["git","-C",str(gitroot),"add","-f",str(p.relative_to(gitroot))],check=True)
    if (root/"figures").exists(): subprocess.run(["git","-C",str(gitroot),"add","-f",str((root/"figures").relative_to(gitroot))],check=True)
    diff=subprocess.run(["git","-C",str(gitroot),"diff","--cached","--quiet"],check=False)
    if diff.returncode==1:
        subprocess.run(["git","-C",str(gitroot),"commit","-m","Publish completed KEEP-A-01 results"],check=True)
    elif diff.returncode!=0: raise RuntimeError("git diff --cached failed before publication")
    subprocess.run(["git","-C",str(gitroot),"push","origin","HEAD:refs/heads/thesis/trackb-keep-a-01"],check=True)
    remote=subprocess.check_output(["git","-C",str(gitroot),"ls-remote","--heads","origin","thesis/trackb-keep-a-01"],text=True).strip()
    local=subprocess.check_output(["git","-C",str(gitroot),"rev-parse","HEAD"],text=True).strip()
    if not remote or remote.split()[0]!=local: raise RuntimeError("remote GitHub branch does not match local result commit")
    writej(root/"PUBLICATION_VERIFICATION.json",{"verified":True,"branch":"thesis/trackb-keep-a-01","commit":local,"remote_ref":remote.split()[1],
        "report_url":f"https://github.com/dybenko1/TrackingKVinOpenVLA/blob/{local}/{str((root/'KEEP_A01_MASTER_REPORT.md').relative_to(gitroot))}",
        "note":"Verification generated after commit; the commit SHA is the authoritative remote value."})
    print(json.dumps({"valid":True,"summaries":summaries,"paired_action_rows":len(action_pairs),"kv_reliability_rows":len(kv_rows)},indent=2))
if __name__=="__main__": main()
