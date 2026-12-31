#!/usr/bin/env python3
"""Validate and summarize V2-WITH-TEXT-01 episode and diagnostic artifacts."""
from __future__ import annotations
import csv, hashlib, json, math, random, os
from collections import defaultdict
from pathlib import Path
import numpy as np

ARMS=["V2-Control","V2-with-text-L5","V2-with-text-L10","V2-with-text-L20"]
SUITES=["libero_spatial","libero_object","libero_goal","libero_10"]
OUT=Path(os.environ.get("V2_TEXT_OUTPUT_ROOT",str(Path(__file__).resolve().parents[5]/"experiments/kv_cache/outputs/trackb_vla_cache_semantic_fgbg_v2_gripper/v2_with_text_01")))
RUNS=OUT/"closed_loop"

def atomic_json(path,obj):
    path.parent.mkdir(parents=True,exist_ok=True); tmp=path.with_suffix(path.suffix+".tmp")
    with tmp.open("w") as f: json.dump(obj,f,indent=2,sort_keys=True); f.write("\n")
    tmp.replace(path)
def write_csv(path,rows,fields=None):
    path.parent.mkdir(parents=True,exist_ok=True)
    fields=fields or (list(rows[0]) if rows else [])
    with path.open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=fields,extrasaction="ignore"); w.writeheader(); w.writerows(rows)
def pct(a,b): return 100.0*a/b if b else 0.0
def mean(xs): return float(np.mean(xs)) if xs else None
def quant(xs,q): return float(np.quantile(xs,q)) if xs else None
def episode_files(): return sorted(RUNS.glob("*/V2-*/episodes/*.json"))
def bootstrap_task_ci(rows,field_a,field_b=None,seed=731,draws=5000):
    # Resample task clusters within suite, retaining each task's matched initial states.
    cl=defaultdict(list)
    for r in rows: cl[(r["suite"],r["task_id"])].append(r)
    by_suite=defaultdict(list)
    for (suite,_),v in cl.items(): by_suite[suite].append(v)
    if not by_suite: return [None,None]
    rng=random.Random(seed); samples=[]
    for _ in range(draws):
        diffs=[]
        for suite,groups in by_suite.items():
            picks=[groups[rng.randrange(len(groups))] for __ in groups]
            for group in picks:
                for r in group:
                    a=r[field_a]; b=0 if field_b is None else r[field_b]
                    diffs.append(float(a)-float(b))
        samples.append(float(np.mean(diffs)) if diffs else 0.0)
    return [float(np.quantile(samples,.025)),float(np.quantile(samples,.975))]

def main():
    episodes=[]; decision_rows=[]
    for f in episode_files():
        d=json.loads(f.read_text())
        if d.get("episode_status")!="complete": continue
        arm=d.get("arm"); suite=d.get("suite")
        if arm not in ARMS or suite not in SUITES: continue
        decisions=d.get("decisions",[])
        if not decisions: raise SystemExit(f"No policy decisions in {f}")
        lats=[float(x["policy_latency_ms"]) for x in decisions if x.get("policy_latency_ms") is not None]
        paper=[float(x["paper_prefill_cuda_ms"]) for x in decisions if x.get("paper_prefill_cuda_ms") is not None]
        decode=[float(x["subsequent_decode_cuda_ms"]) for x in decisions if x.get("subsequent_decode_cuda_ms") is not None]
        text_k=text_v=visual_omitted=total_omitted=visual_denom=text_denom=0
        layer_reuse=defaultdict(lambda:[0,0,0])
        diagnostic=[]
        refresh=sum(bool(x.get("text_kv",{}).get("effective_refresh")) for x in decisions if x.get("text_kv"))
        for dec in decisions:
            kv=dec.get("text_kv") or {}
            if kv:
                for layer,rec in kv.get("layers",{}).items():
                    text_k+=int(rec.get("k_rows_skipped",0)); text_v+=int(rec.get("v_rows_skipped",0))
                    z=layer_reuse[int(layer)]; z[0]+=1; z[1]+=int(rec.get("k_rows_skipped",0)+rec.get("v_rows_skipped",0)); z[2]+=2*int(rec.get("text_rows",0))
            text_skip_k=sum(int(v.get("k_rows_skipped",0)) for v in kv.get("layers",{}).values())
            text_skip_v=sum(int(v.get("v_rows_skipped",0)) for v in kv.get("layers",{}).values())
            wrapper_ms=sum(float(v.get("host_projection_wrapper_elapsed_ms",0)) for v in kv.get("layers",{}).values())
            total_omitted+=int(dec.get("kv_projection_rows_omitted",0) or 0)
            visual_denom+=int(dec.get("kv_projection_rows_dense_denominator",0) or 0)
            text_denom+=sum(2*int(v.get("text_rows",0)) for v in kv.get("layers",{}).values())
            x=dec.get("text_diagnostic")
            if x: diagnostic.append(x)
            decision_rows.append({"suite":suite,"arm":arm,"task_id":int(d["task_id"]),"initial_state_id":int(d["initial_state_id"]),
                "policy_decision":int(dec.get("policy_decision",len(decision_rows))),"policy_latency_ms":dec.get("policy_latency_ms"),
                "prefill_cuda_ms":dec.get("paper_prefill_cuda_ms"),"decode_cuda_ms":dec.get("subsequent_decode_cuda_ms"),
                "text_mode":("control_every_decision" if arm==ARMS[0] else "refresh" if kv.get("effective_refresh") else "reuse"),
                "text_source_decision":kv.get("source_decision"),"text_source_age":kv.get("source_age"),
                "text_k_rows_skipped":text_skip_k,"text_v_rows_skipped":text_skip_v,"text_wrapper_host_ms":wrapper_ms,
                "combined_projection_rows_omitted":int(dec.get("kv_projection_rows_omitted",0) or 0),
                "visual_projection_rows_omitted_est":max(0,int(dec.get("kv_projection_rows_omitted",0) or 0)-text_skip_k-text_skip_v),
                "visual_reuse_tokens":dec.get("reusable_visual_tokens"),"visual_refresh":bool(dec.get("full_refresh_decision")),
                "active_hidden_rows":dec.get("active_hidden_rows"),"dense_hidden_rows":dec.get("hidden_rows_dense_denominator"),
                "control_hz_instant":(1000/float(dec["policy_latency_ms"]) if dec.get("policy_latency_ms") else None)})
        visual_omitted=max(0,total_omitted-text_k-text_v)
        episodes.append({"suite":suite,"arm":arm,"task_id":int(d["task_id"]),"initial_state_id":int(d["initial_state_id"]),
            "success":int(bool(d.get("success"))),"termination_reason":d.get("termination_reason"),"decisions":len(decisions),
            "episode_wall_seconds":float(d.get("episode_wall_seconds",0)),"control_hz":float(d.get("control_hz",0)),
            "policy_mean_ms":mean(lats),"policy_median_ms":quant(lats,.5),"policy_p95_ms":quant(lats,.95),
            "prefill_mean_ms":mean(paper),"decode_mean_ms":mean(decode),"text_refresh_decisions":refresh,
            "text_reuse_decisions":sum(1 for x in decisions if x.get("text_kv") and not x["text_kv"].get("effective_refresh")),
            "text_k_rows_skipped":text_k,"text_v_rows_skipped":text_v,"text_kv_rows_skipped":text_k+text_v,
            "text_kv_rows_eligible":text_denom,"text_kv_projection_row_reuse_pct":pct(text_k+text_v,text_denom),
            "combined_kv_rows_omitted":total_omitted,"visual_kv_rows_omitted_est":visual_omitted,
            "visual_kv_rows_dense_denominator":visual_denom,"diagnostic_samples":len(diagnostic),"source_file":str(f.relative_to(OUT))})
    manifest=json.loads((OUT/"campaign_plan.json").read_text())
    expected=set()
    for g in manifest["groups"]:
        for s in g["scenarios"]: expected.add((g["suite"],g["arm"],int(s["task_id"]),int(s["initial_state_id"])))
    actual={(x["suite"],x["arm"],x["task_id"],x["initial_state_id"]) for x in episodes}
    missing=sorted(expected-actual); extra=sorted(actual-expected)
    if missing or extra or len(episodes)!=144:
        atomic_json(OUT/"ANALYSIS_VALIDATION.json",{"status":"incomplete","expected":144,"actual":len(episodes),"missing":missing,"extra":extra})
        raise SystemExit(f"Episode ledger incomplete: {len(episodes)}/144, missing={len(missing)}")
    write_csv(OUT/"per_scenario_results.csv",episodes)
    write_csv(OUT/"decision_level_metrics.csv",decision_rows)
    suites=[]; overall=[]
    for arm in ARMS:
        subset=[x for x in episodes if x["arm"]==arm]
        overall.append({"arm":arm,"n":len(subset),"successes":sum(x["success"] for x in subset),"success_rate_pct":pct(sum(x["success"] for x in subset),len(subset)),
            "policy_mean_ms":mean([x["policy_mean_ms"] for x in subset]),"policy_median_ms":mean([x["policy_median_ms"] for x in subset]),
            "policy_p95_ms":mean([x["policy_p95_ms"] for x in subset]),"prefill_mean_ms":mean([x["prefill_mean_ms"] for x in subset]),
            "decode_mean_ms":mean([x["decode_mean_ms"] for x in subset]),"mean_episode_control_hz":mean([x["control_hz"] for x in subset]),
            "mean_text_kv_rows_skipped_per_episode":mean([x["text_kv_rows_skipped"] for x in subset]),
            "text_projection_row_reuse_pct":pct(sum(x["text_kv_rows_skipped"] for x in subset),sum(x["text_kv_rows_eligible"] for x in subset)),
            "mean_combined_projection_rows_omitted_per_episode":mean([x["combined_kv_rows_omitted"] for x in subset]),
            "mean_visual_projection_rows_omitted_per_episode_est":mean([x["visual_kv_rows_omitted_est"] for x in subset])})
        for suite in SUITES:
            q=[x for x in subset if x["suite"]==suite]
            suites.append({"suite":suite,"arm":arm,"n":len(q),"successes":sum(x["success"] for x in q),"success_rate_pct":pct(sum(x["success"] for x in q),len(q)),
                "policy_mean_ms":mean([x["policy_mean_ms"] for x in q]),"policy_p50_ms":mean([x["policy_median_ms"] for x in q]),"policy_p95_ms":mean([x["policy_p95_ms"] for x in q]),
                "prefill_mean_ms":mean([x["prefill_mean_ms"] for x in q]),"decode_mean_ms":mean([x["decode_mean_ms"] for x in q]),"control_hz":mean([x["control_hz"] for x in q]),
                "text_kv_rows_skipped":sum(x["text_kv_rows_skipped"] for x in q),"text_kv_rows_eligible":sum(x["text_kv_rows_eligible"] for x in q)})
    write_csv(OUT/"per_suite_summary.csv",suites); write_csv(OUT/"arm_summary.csv",overall)
    modes=[]
    for arm in ARMS:
        for mode in (["control_every_decision"] if arm==ARMS[0] else ["refresh","reuse"]):
            q=[x for x in decision_rows if x["arm"]==arm and x["text_mode"]==mode]
            lat=[float(x["policy_latency_ms"]) for x in q if x.get("policy_latency_ms") is not None]
            modes.append({"arm":arm,"decision_mode":mode,"n_decisions":len(q),"policy_mean_ms":mean(lat),"policy_median_ms":quant(lat,.5),"policy_p95_ms":quant(lat,.95),
                "prefill_mean_ms":mean([float(x["prefill_cuda_ms"]) for x in q if x.get("prefill_cuda_ms") is not None]),
                "decode_mean_ms":mean([float(x["decode_cuda_ms"]) for x in q if x.get("decode_cuda_ms") is not None]),
                "mean_text_wrapper_host_ms":mean([float(x["text_wrapper_host_ms"]) for x in q]),
                "text_k_rows_skipped":sum(int(x["text_k_rows_skipped"]) for x in q),"text_v_rows_skipped":sum(int(x["text_v_rows_skipped"]) for x in q)})
    write_csv(OUT/"text_refresh_reuse_latency.csv",modes)
    paired=[]; paired_summary=[]
    control={(x["suite"],x["task_id"],x["initial_state_id"]):x for x in episodes if x["arm"]==ARMS[0]}
    for arm in ARMS[1:]:
        wins=losses=ties=0; deltas=[]; latency=[]; rows=[]
        treatment={(x["suite"],x["task_id"],x["initial_state_id"]):x for x in episodes if x["arm"]==arm}
        for key,c in control.items():
            t=treatment[key]; ds=t["success"]-c["success"]; wins+=ds>0;losses+=ds<0;ties+=ds==0
            dlat=t["policy_mean_ms"]-c["policy_mean_ms"]; latency.append(dlat)
            row={"suite":key[0],"task_id":key[1],"initial_state_id":key[2],"arm":arm,"control_success":c["success"],"treatment_success":t["success"],"success_delta":ds,
                "control_policy_mean_ms":c["policy_mean_ms"],"treatment_policy_mean_ms":t["policy_mean_ms"],"latency_delta_ms":dlat,
                "relative_latency_delta_pct":pct(dlat,c["policy_mean_ms"])}
            paired.append(row); rows.append(row)
        ci=bootstrap_task_ci(rows,"treatment_success","control_success")
        lci=bootstrap_task_ci(rows,"treatment_policy_mean_ms","control_policy_mean_ms",seed=732)
        paired_summary.append({"arm":arm,"paired_success_wins":int(wins),"paired_success_losses":int(losses),"paired_success_ties":int(ties),
            "success_difference_pp":mean([r["success_delta"] for r in rows])*100,"success_cluster_bootstrap_95ci_pp":[x*100 for x in ci],
            "paired_latency_difference_ms":mean(latency),"paired_latency_cluster_bootstrap_95ci_ms":lci,
            "relative_paired_latency_difference_pct":mean([r["relative_latency_delta_pct"] for r in rows])})
    write_csv(OUT/"paired_success_analysis.csv",paired)
    write_csv(OUT/"arm_summary.csv",overall); write_csv(OUT/"paired_arm_summary.csv",paired_summary)
    suite_pairs=[]
    for arm in ARMS[1:]:
        for suite in SUITES:
            rows=[x for x in paired if x["arm"]==arm and x["suite"]==suite]
            if not rows: continue
            suite_pairs.append({"suite":suite,"arm":arm,"n":len(rows),"wins":sum(x["success_delta"]>0 for x in rows),
                "losses":sum(x["success_delta"]<0 for x in rows),"ties":sum(x["success_delta"]==0 for x in rows),
                "success_difference_pp":100*mean([x["success_delta"] for x in rows]),
                "mean_latency_delta_ms":mean([x["latency_delta_ms"] for x in rows]),
                "mean_relative_latency_delta_pct":mean([x["relative_latency_delta_pct"] for x in rows])})
    write_csv(OUT/"per_suite_paired_summary.csv",suite_pairs)
    diag_rows=[]
    for ep in episodes:
        f=OUT/ep["source_file"]; d=json.loads(f.read_text())
        for dec in d["decisions"]:
            x=dec.get("text_diagnostic")
            if not x: continue
            diag_rows.append({"suite":ep["suite"],"arm":ep["arm"],"task_id":ep["task_id"],"initial_state_id":ep["initial_state_id"],
                "decision":x["decision"],"actual_source_age":x.get("actual_source_age"),"dino_feature_drift_mean_relative_l2":x.get("dino_feature_drift_vs_decision0_mean_relative_l2"),
                "dino_feature_drift_p95_relative_l2":x.get("dino_feature_drift_vs_decision0_p95_relative_l2"),"semantic_fg_flip_tokens":x.get("semantic_fg_flip_tokens_vs_decision0"),
                "semantic_fg_to_bg_tokens":x.get("semantic_fg_to_bg_tokens_vs_decision0"),"semantic_bg_to_fg_tokens":x.get("semantic_bg_to_fg_tokens_vs_decision0"),
                "semantic_fg_iou":x.get("semantic_fg_iou_vs_decision0"),"task_relevance_jaccard":x.get("task_relevance_jaccard_vs_decision0"),
                "layer_schedule_jaccard":x.get("layer_schedule_jaccard_vs_decision0"),"matched_action_max_abs_error":x.get("matched_fresh_text_action_max_abs_error"),
                "matched_fresh_text_action_exact":x.get("matched_fresh_text_action_exact"),"matched_fresh_text_action_token_ids_exact":x.get("matched_fresh_text_action_token_ids_exact"),
                "matched_fresh_text_action_max_abs_error":x.get("matched_fresh_text_action_max_abs_error"),"matched_fresh_text_action_mean_abs_error":x.get("matched_fresh_text_action_mean_abs_error"),
                "counterfactual_incoming_cache_unchanged":x.get("counterfactual_incoming_cache_unchanged"),
                "matched_action_tokens_exact":x.get("matched_fresh_text_action_token_ids_exact"),"diagnostic_counterfactual_ms_excluded":x.get("counterfactual_wall_ms_excluded_from_policy_latency"),
                "artifact":x.get("artifact"),"projection_errors":x.get("fresh_projection_errors",[])})
    write_csv(OUT/"text_diagnostic_samples.csv",diag_rows)
    layer_age=[]
    for d in diag_rows:
        for projection in d["projection_errors"]:
            layer_age.append({"suite":d["suite"],"arm":d["arm"],"task_id":d["task_id"],"initial_state_id":d["initial_state_id"],"decision":d["decision"],
                "age":projection.get("source_age"),"layer":projection["layer"],"projection":projection["projection"],"relative_l2":projection["relative_l2"],
                "cosine_similarity_mean":projection["cosine_similarity_mean"],"absolute_error_q50":projection["absolute_error_q50_q95_q99"][0],
                "absolute_error_q95":projection["absolute_error_q50_q95_q99"][1],"absolute_error_q99":projection["absolute_error_q50_q95_q99"][2],"text_count":projection["text_count"]})
    write_csv(OUT/"text_kv_layer_age_metrics.csv",layer_age)
    h1=[]
    for lo,hi,label in [(0,4,"layers_0_4"),(5,9,"layers_5_9"),(10,14,"layers_10_14"),(15,19,"layers_15_19")]:
        q=[x["relative_l2"] for x in layer_age if x["arm"]=="V2-with-text-L20" and lo<=int(x["layer"])<=hi]
        h1.append({"layer_band":label,"layers":f"{lo}-{hi}","sample_count":len(q),"mean_relative_l2":mean(q)})
    matched=[]
    by={}
    for x in layer_age:
        key=(x["suite"],x["arm"],x["task_id"],x["initial_state_id"],x["decision"],x["layer"])
        by.setdefault(key,{})[x["projection"]]=x["relative_l2"]
    for key,v in by.items():
        if "K" in v and "V" in v: matched.append((v["K"],v["V"]))
    mean_k=mean([x[0] for x in matched]); mean_v=mean([x[1] for x in matched])
    h_evidence={
        "H1_early_layer_stability":{"status":"descriptive_support" if h1 and h1[0]["mean_relative_l2"] is not None and h1[-1]["mean_relative_l2"] is not None and h1[0]["mean_relative_l2"]<h1[-1]["mean_relative_l2"] else "not_supported_or_insufficient",
            "matched_layer_band_error":h1,"caveat":"Prespecified five within-episode ages are available for up to 60 selected episode-arm pairs. Error is measured at current hidden states after context differences have accumulated."},
        "H2_key_value_asymmetry":{"status":"descriptive_support" if mean_k is not None and mean_v is not None and mean_k<mean_v else "not_supported_or_insufficient",
            "matched_layer_sample_count":len(matched),"mean_K_relative_l2":mean_k,"mean_V_relative_l2":mean_v,"mean_V_minus_K":None if mean_v is None or mean_k is None else mean_v-mean_k},
        "H3_projection_row_omission":{"status":"verified_mechanism" if all(x["text_kv_rows_skipped"]>0 for x in overall if x["arm"]!="V2-Control") else "incomplete_or_not_verified",
            "by_arm":[{"arm":x["arm"],"text_kv_rows_skipped":x["mean_text_kv_rows_skipped_per_episode"],"text_projection_row_reuse_pct":x["text_projection_row_reuse_pct"]} for x in overall]},
        "H4_latency_improvement":{"status":"descriptive_outcome_only","paired_results":paired_summary,"interpretation":"A negative paired latency delta favors treatment. This is not a noninferiority test."},
        "H5_behavior_preservation":{"status":"descriptive_outcome_only","paired_success_results":[{k:x.get(k) for k in ("arm","success_difference_pp","success_cluster_bootstrap_95ci_pp","paired_success_wins","paired_success_losses","paired_success_ties")} for x in paired_summary],"interpretation":"Nonsignificance is not equivalence or noninferiority."},
        "H6_depth_tradeoff":{"status":"descriptive_outcome_only","arms":[{k:x.get(k) for k in ("arm","success_rate_pct","policy_mean_ms","policy_p95_ms","text_projection_row_reuse_pct")} for x in overall]}}
    atomic_json(OUT/"HYPOTHESIS_EVIDENCE.json",h_evidence)
    valid={"status":"passed","expected_episodes":144,"actual_episodes":len(episodes),"missing":missing,"unexpected":extra,
        "diagnostic_records":len(diag_rows),"diagnostic_expected":300,"diagnostic_episode_arm_pairs":60,"diagnostic_note":"Samples can be absent only if the selected closed-loop episode terminates before the prescribed decision age or a diagnostic error occurs; all observed records and errors are retained.",
        "arms":ARMS,"suites":SUITES,"scenario_manifest_sha256":manifest["scenario_manifest_sha256"],"checkpoint_manifest_sha256":manifest["checkpoint_manifest_sha256"]}
    atomic_json(OUT/"ANALYSIS_VALIDATION.json",valid)
    atomic_json(OUT/"summary.json",{"overall":overall,"per_suite":suites,"paired_summary":paired_summary,"per_suite_paired":suite_pairs,"paired_rows":paired,"diagnostic_count":len(diag_rows),"hypothesis_evidence":h_evidence,"ledger_complete":True})
    make_figures(overall,suites,layer_age,diag_rows)
    write_reports(overall,suites,paired_summary,suite_pairs,modes,layer_age,diag_rows,h_evidence)
    action_lines=["# Matched action deviation diagnostics","",
        "For each preselected diagnostic observation, the reference replays the same RGB, task, prompt and cloned incoming V2 cache while forcing fresh text K/V in the selected layers. It runs after the primary policy timing and restores the controller state, RNG, selector/config state and output cache boundary. These values are diagnostics and are excluded from reported production timing.",""]
    action_lines += [f"- Matched observations completed: {len(diag_rows)}/300.",
        f"- Exact continuous-action matches: {sum(bool(x.get('matched_fresh_text_action_exact')) for x in diag_rows)}/{len(diag_rows)}.",
        f"- Exact generated action-token matches: {sum(bool(x.get('matched_fresh_text_action_token_ids_exact')) for x in diag_rows)}/{len(diag_rows)}.",
        f"- Mean action max-absolute deviation: {mean([float(x['matched_fresh_text_action_max_abs_error']) for x in diag_rows if x.get('matched_fresh_text_action_max_abs_error') is not None])}.",
        f"- Mean action mean-absolute deviation: {mean([float(x['matched_fresh_text_action_mean_abs_error']) for x in diag_rows if x.get('matched_fresh_text_action_mean_abs_error') is not None])}.",
        f"- Samples where incoming cache clone remained unchanged: {sum(bool(x.get('counterfactual_incoming_cache_unchanged')) for x in diag_rows)}/{len(diag_rows)}.",
        "", "This is a finite prespecified diagnostic sample, not a proof of action equivalence or policy noninferiority."]
    (OUT/"ACTION_DEVIATION_REPORT.md").write_text("\n".join(action_lines)+"\n")
    artifact_manifest()
    print(json.dumps({"episodes":len(episodes),"diagnostics":len(diag_rows),"arms":overall},indent=2))

def make_figures(overall,suites,layer_age,diag_rows):
    try:
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    except Exception as e:
        (OUT/"FIGURE_GENERATION_WARNING.txt").write_text(repr(e)); return
    figdir=OUT/"figures";figdir.mkdir(exist_ok=True)
    colors=["#666666","#2271b2","#d55e00","#009e73"]
    fig,ax=plt.subplots(figsize=(9,5));
    for i,suite in enumerate(SUITES):
        vals=[next(x["success_rate_pct"] for x in suites if x["suite"]==suite and x["arm"]==a) for a in ARMS]
        ax.plot(range(4),vals,marker="o",label=suite)
    ax.set_xticks(range(4),ARMS,rotation=18);ax.set_ylim(0,105);ax.set_ylabel("Scenario success (%)");ax.legend();ax.grid(alpha=.25);fig.tight_layout();fig.savefig(figdir/"success_by_suite.png",dpi=150);plt.close(fig)
    fig,ax=plt.subplots(figsize=(8,5))
    for i,x in enumerate(overall):
        ax.scatter(x.get("policy_mean_ms",0),x.get("success_rate_pct",0),s=90,c=colors[i]);ax.annotate(x["arm"],(x.get("policy_mean_ms",0),x.get("success_rate_pct",0)),xytext=(5,5),textcoords="offset points")
    ax.set_xlabel("Mean synchronized policy call (ms)");ax.set_ylabel("Success rate (%)");ax.grid(alpha=.25);fig.tight_layout();fig.savefig(figdir/"success_latency_tradeoff.png",dpi=150);plt.close(fig)
    if layer_age:
        fig,axs=plt.subplots(1,2,figsize=(11,4))
        for proj,color in (("K","#0072b2"),("V","#d55e00")):
            q=[x for x in layer_age if x["projection"]==proj]
            ages=sorted(set(x["age"] for x in q if x["age"] is not None))
            axs[0].plot(ages,[np.mean([x["relative_l2"] for x in q if x["age"]==age]) for age in ages],marker="o",label=proj,color=color)
            axs[1].plot(ages,[np.mean([1-x["cosine_similarity_mean"] for x in q if x["age"]==age]) for age in ages],marker="o",label=proj,color=color)
        axs[0].set_ylabel("Mean relative L2 error");axs[1].set_ylabel("Mean cosine distance");
        for ax in axs: ax.set_xlabel("Text K/V source age (decisions)");ax.grid(alpha=.25);ax.legend()
        fig.tight_layout();fig.savefig(figdir/"text_kv_error_by_age.png",dpi=150);plt.close(fig)
    if diag_rows:
        ages=[x["actual_source_age"] for x in diag_rows if x["actual_source_age"] is not None]
        drift=[x["dino_feature_drift_mean_relative_l2"] for x in diag_rows if x["dino_feature_drift_mean_relative_l2"] is not None]
        fig,ax=plt.subplots(figsize=(7,4));ax.scatter(ages,drift,alpha=.75);ax.set_xlabel("Text source age");ax.set_ylabel("DINO block-24 feature relative drift vs decision 0");ax.grid(alpha=.25);fig.tight_layout();fig.savefig(figdir/"visual_feature_drift_by_age.png",dpi=150);plt.close(fig)

def write_reports(overall,suites,paired,suite_pairs,modes,layer_age,diag_rows,h_evidence):
    def table(rows,keys):
        head="| " + " | ".join(keys) + " |\n|"+"|".join(["---"]*len(keys))+"|\n"
        return head+"".join("| "+" | ".join(str(r.get(k,"")) for k in keys)+" |\n" for r in rows)
    latency="""# Comparative latency report\n\nPolicy-call timing is measured with synchronized CUDA events and host wall timing in the same runner for all four arms. Diagnostic fresh-text counterfactuals run after the primary call and are excluded from primary policy latency. Reported scenario means are not a substitute for paired task-cluster bootstrap results. Projection-row omission is a computation counter, not evidence of acceleration. The runner does not separately time manual attention kernels, so that component is reported as unavailable rather than estimated.\n\n"""+table(overall,["arm","successes","n","success_rate_pct","policy_mean_ms","policy_median_ms","policy_p95_ms","prefill_mean_ms","decode_mean_ms","text_projection_row_reuse_pct"])
    latency += "\n## Refresh versus reuse decisions\n\n"+table(modes,["arm","decision_mode","n_decisions","policy_mean_ms","policy_median_ms","policy_p95_ms","prefill_mean_ms","decode_mean_ms","mean_text_wrapper_host_ms","text_k_rows_skipped","text_v_rows_skipped"])
    latency += "\n## Suite-paired deltas\n\n"+table(suite_pairs,["suite","arm","wins","losses","ties","success_difference_pp","mean_latency_delta_ms","mean_relative_latency_delta_pct"])
    (OUT/"COMPARATIVE_LATENCY_REPORT.md").write_text(latency)
    text="""# Text K/V stability report\n\nText K/V errors compare cached pre-RoPE linear projection outputs against a fresh K/V projection of the same observation's layer input. This isolates projection representation drift at the sampled layer inputs. Text source-age samples were preselected from the parent scenario manifest. Full fresh-text action counterfactuals reuse a deep copy of the same incoming V2 cache, run after primary timing, and then restore RNG/controller/runtime state. The first five manifest-ordered observations per suite are spread round-robin over that suite's three task identities, mapped to ages 0–4.\n\n"""+table(layer_age[:60],["suite","arm","age","layer","projection","relative_l2","cosine_similarity_mean","absolute_error_q95","absolute_error_q99"])
    text += f"\nDiagnostic records available: {len(diag_rows)} of 300 planned. A lower number means an episode ended before a sampled observation age or a diagnostic record was not emitted. Token-role segmentation is unavailable because subword pieces were not assigned a reliable semantic category.\n"
    (OUT/"TEXT_KV_STABILITY_REPORT.md").write_text(text)
    master="""# V2-WITH-TEXT-01 master report\n\n## Status and protocol\n\nThe primary design is four matched arms over the frozen 36-scenario KEEP-B manifest: contemporaneous V2-Control, and text K/V reuse in layers 0–4, 0–9, or 0–19, all refreshing text every five policy decisions. The visual E3 foreground selector, gripper detector, inherited task relevance and layer-adaptive visual reuse are held constant. The comparison is limited to the four specified arms.\n\n## Overall summary\n\n"""+table(overall,["arm","successes","n","success_rate_pct","policy_mean_ms","policy_median_ms","policy_p95_ms","prefill_mean_ms","decode_mean_ms","text_projection_row_reuse_pct"])
    master += "\n## Per-suite results\n\n"+table(suites,["suite","arm","successes","n","success_rate_pct","policy_mean_ms","policy_p50_ms","policy_p95_ms","control_hz"])
    master += "\n## Paired success and latency\n\n"+table(paired,["arm","paired_success_wins","paired_success_losses","paired_success_ties","success_difference_pp","success_cluster_bootstrap_95ci_pp","paired_latency_difference_ms","paired_latency_cluster_bootstrap_95ci_ms"])
    master += "\n## Hypothesis evidence\n\n"+table([{"hypothesis":"H1 early-layer stability","evidence":h_evidence["H1_early_layer_stability"]["status"],"detail":h_evidence["H1_early_layer_stability"]["matched_layer_band_error"]},
        {"hypothesis":"H2 K/V asymmetry","evidence":h_evidence["H2_key_value_asymmetry"]["status"],"detail":f"K mean relative L2={h_evidence['H2_key_value_asymmetry']['mean_K_relative_l2']}; V={h_evidence['H2_key_value_asymmetry']['mean_V_relative_l2']}"},
        {"hypothesis":"H3 projection skipping","evidence":h_evidence["H3_projection_row_omission"]["status"],"detail":h_evidence["H3_projection_row_omission"]["by_arm"]},
        {"hypothesis":"H4 latency","evidence":"see paired results","detail":h_evidence["H4_latency_improvement"]["status"]},
        {"hypothesis":"H5 behavior","evidence":"see paired results","detail":h_evidence["H5_behavior_preservation"]["status"]},
        {"hypothesis":"H6 depth tradeoff","evidence":"descriptive only","detail":h_evidence["H6_depth_tradeoff"]["arms"]}], ["hypothesis","evidence","detail"])
    master += "\n## Interpretation limits\n\nNo equivalence/noninferiority conclusion follows from a nonsignificant paired result. Text K/V row omission and estimated FLOPs are implementation measures, not demonstrated latency reduction. The task-set is a 36-scenario regression benchmark. The fresh-text counterfactuals are bounded diagnostics and excluded from policy-call timing. See `ANALYSIS_VALIDATION.json`, `text_diagnostic_samples.csv`, and `text_kv_layer_age_metrics.csv`.\n"
    (OUT/"V2_WITH_TEXT_01_MASTER_REPORT.md").write_text(master)

def artifact_manifest():
    rows=[]
    for p in sorted(OUT.rglob("*")):
        if p.is_file() and p.name!="artifact_manifest.json" and "/worker_logs/" not in str(p):
            h=hashlib.sha256()
            with p.open("rb") as f:
                for b in iter(lambda:f.read(1024*1024),b""): h.update(b)
            rows.append({"path":str(p.relative_to(OUT)),"size_bytes":p.stat().st_size,"sha256":h.hexdigest()})
    atomic_json(OUT/"artifact_manifest.json",{"experiment_id":"V2-WITH-TEXT-01","artifact_count":len(rows),"artifacts":rows,
        "large_raw_artifact_retrieval":"Files remain under the persistent Jetson worktree output directory; paths are relative to this experiment directory."})

if __name__=="__main__": main()
