#!/usr/bin/env python3
"""CPU-only HTA-01 summaries from the frozen scenario ledger and observers."""
from __future__ import annotations

import csv
import json
import math
import random
import statistics
from collections import defaultdict
from pathlib import Path

import numpy as np


def percentile(values, q):
    x = sorted(float(v) for v in values if v is not None and math.isfinite(float(v)))
    if not x:
        return None
    pos = (len(x) - 1) * q
    lo, hi = int(math.floor(pos)), int(math.ceil(pos))
    return x[lo] if lo == hi else x[lo] * (hi - pos) + x[hi] * (pos - lo)


def spearman(xs, ys):
    pairs = [(float(x), float(y)) for x, y in zip(xs, ys)
             if x is not None and y is not None and math.isfinite(float(x)) and math.isfinite(float(y))]
    if len(pairs) < 3:
        return None, len(pairs)
    def rank(a):
        order = sorted(range(len(a)), key=a.__getitem__)
        out = [0.0] * len(a)
        i = 0
        while i < len(order):
            j = i + 1
            while j < len(order) and a[order[j]] == a[order[i]]:
                j += 1
            r = (i + j - 1) / 2 + 1
            for k in order[i:j]: out[k] = r
            i = j
        return out
    a, b = rank([x for x, _ in pairs]), rank([y for _, y in pairs])
    ma, mb = statistics.mean(a), statistics.mean(b)
    da, db = [v - ma for v in a], [v - mb for v in b]
    den = math.sqrt(sum(v*v for v in da) * sum(v*v for v in db))
    return (sum(x*y for x, y in zip(da, db)) / den if den else None), len(pairs)


def write_csv(path, rows, fields=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    if fields is None:
        fields = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader(); w.writerows(rows)


def svg_bars(path, title, labels, series, ylabel, y_max=None):
    width, height = 900, 510
    left, right, top, bottom = 90, 25, 65, 115
    pw, ph = width-left-right, height-top-bottom
    vals = [v for _, ys, _ in series for v in ys if v is not None]
    ymax = y_max or (max(vals, default=1.0) * 1.15 or 1.0)
    colors = ["#3b82f6", "#f97316", "#16a34a", "#9333ea"]
    sx = pw / max(1, len(labels))
    group = sx * .74
    bw = group / max(1, len(series))
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
             '<rect width="100%" height="100%" fill="white"/>',
             f'<text x="{width/2}" y="34" text-anchor="middle" font-size="21" font-family="sans-serif">{title}</text>',
             f'<text x="18" y="{height/2}" transform="rotate(-90 18 {height/2})" font-size="14" font-family="sans-serif">{ylabel}</text>']
    for t in range(6):
        v = ymax*t/5; y = top+ph-(v/ymax)*ph
        parts.append(f'<line x1="{left}" y1="{y:.1f}" x2="{left+pw}" y2="{y:.1f}" stroke="#ddd"/>')
        parts.append(f'<text x="{left-10}" y="{y+5:.1f}" text-anchor="end" font-size="12" font-family="sans-serif">{v:.3g}</text>')
    for i, lab in enumerate(labels):
        x0 = left + i*sx + (sx-group)/2
        for j, (name, ys, _) in enumerate(series):
            v = ys[i] if i < len(ys) else None
            if v is None: continue
            bh = max(0.0, min(ph, v/ymax*ph)); x=x0+j*bw; y=top+ph-bh
            parts.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{max(2,bw-3):.1f}" height="{bh:.1f}" fill="{colors[j%len(colors)]}"/>')
        parts.append(f'<text x="{left+i*sx+sx/2:.1f}" y="{top+ph+24}" text-anchor="middle" font-size="12" font-family="sans-serif">{lab}</text>')
    for j, (name, _, _) in enumerate(series):
        x=left+j*180; y=height-48
        parts.append(f'<rect x="{x}" y="{y}" width="14" height="14" fill="{colors[j%len(colors)]}"/><text x="{x+20}" y="{y+12}" font-size="13" font-family="sans-serif">{name}</text>')
    parts.append('</svg>')
    path.parent.mkdir(parents=True, exist_ok=True); path.write_text('\n'.join(parts))


def svg_scatter(path, title, points, x_label, y_label):
    width,height=900,520; left,right,top,bottom=90,30,65,90; pw,ph=width-left-right,height-top-bottom
    pts=[(float(x),float(y)) for x,y in points if x is not None and y is not None and math.isfinite(float(x)) and math.isfinite(float(y))]
    if not pts: return
    xmin,xmax=min(x for x,_ in pts),max(x for x,_ in pts); ymin,ymax=min(y for _,y in pts),max(y for _,y in pts)
    if xmin==xmax: xmax=xmin+1
    if ymin==ymax: ymax=ymin+1
    parts=[f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">','<rect width="100%" height="100%" fill="white"/>',
        f'<text x="{width/2}" y="34" text-anchor="middle" font-size="20" font-family="sans-serif">{title}</text>',
        f'<text x="{width/2}" y="{height-22}" text-anchor="middle" font-size="14" font-family="sans-serif">{x_label}</text>',
        f'<text x="18" y="{height/2}" transform="rotate(-90 18 {height/2})" font-size="14" font-family="sans-serif">{y_label}</text>',
        f'<line x1="{left}" y1="{top+ph}" x2="{left+pw}" y2="{top+ph}" stroke="#333"/>',
        f'<line x1="{left}" y1="{top}" x2="{left}" y2="{top+ph}" stroke="#333"/>']
    for x,y in pts:
        px=left+(x-xmin)/(xmax-xmin)*pw; py=top+ph-(y-ymin)/(ymax-ymin)*ph
        parts.append(f'<circle cx="{px:.2f}" cy="{py:.2f}" r="3.2" fill="#2563eb" fill-opacity="0.55"/>')
    parts += [f'<text x="{left}" y="{top+ph+25}" font-size="12" font-family="sans-serif">{xmin:.4g}</text>',
              f'<text x="{left+pw}" y="{top+ph+25}" text-anchor="end" font-size="12" font-family="sans-serif">{xmax:.4g}</text>',
              f'<text x="{left-8}" y="{top+ph}" text-anchor="end" font-size="12" font-family="sans-serif">{ymin:.4g}</text>',
              f'<text x="{left-8}" y="{top+8}" text-anchor="end" font-size="12" font-family="sans-serif">{ymax:.4g}</text>','</svg>']
    path.parent.mkdir(parents=True,exist_ok=True);path.write_text('\n'.join(parts))


def main(root: Path, allow_partial=False):
    root = root.resolve(); closed = root / "closed_loop"
    manifest = json.loads((root / "scenario_manifest.json").read_text())
    arms = ("HTA-Control", "HTA-N2")
    records = {}
    for suite in ("libero_spatial", "libero_object", "libero_goal", "libero_10"):
        for arm in arms:
            for p in sorted((closed / suite / arm / "episodes").glob("*.json")):
                d = json.loads(p.read_text())
                if d.get("episode_status") == "complete":
                    records[(suite, arm, int(d["task_id"]), int(d["initial_state_id"]))] = d
    expected = {(r["suite"], r["task_id"], r["initial_state_id"]) for r in manifest["scenarios"]}
    if not allow_partial and len(records) != 72:
        raise SystemExit(f"refusing final analysis: {len(records)}/72 completed episode-arm records")

    scenario_rows=[]; decision_rows=[]; paired_rows=[]
    for key in sorted({(s,t,i) for s,a,t,i in records}):
        suite, task, init = key
        pair={arm:records.get((suite,arm,task,init)) for arm in arms}
        for arm,d in pair.items():
            if d is None: continue
            rs=d["decisions"]; lat=[x["policy_latency_ms"] for x in rs]
            row={"suite":suite,"arm":arm,"task_id":task,"initial_state_id":init,"success":int(d["success"]),
                 "termination_reason":d.get("termination_reason"),"decisions":d["policy_decisions"],
                 "episode_wall_seconds":d["episode_wall_seconds"],"control_hz":d.get("control_hz"),
                 "latency_mean_ms":statistics.mean(lat) if lat else None,"latency_median_ms":statistics.median(lat) if lat else None,
                 "latency_p95_ms":percentile(lat,.95),"fa2_decisions":sum(x.get("actual_attention")=="flash_attention_2" for x in rs),
                 "manual_decisions":sum(x.get("actual_attention")=="manual" for x in rs),
                 "mean_reusable_visual_tokens":statistics.mean(x.get("reusable_visual_tokens",0) for x in rs),
                 "mean_kv_projection_rows_omitted":statistics.mean(x.get("kv_projection_rows_omitted",0) for x in rs),
                 "mean_hidden_rows_omitted":statistics.mean(x.get("hidden_rows_omitted",0) for x in rs),
                 "mean_attention_stats_age":statistics.mean(x.get("attention_stats_age_decisions",0) or 0 for x in rs),
                 "full_refreshes":sum(bool(x.get("full_refresh_decision")) for x in rs),
                 "fallbacks":sum(bool(x.get("full_refresh_fallback")) for x in rs)}
            scenario_rows.append(row)
            for x in rs:
                dr={"suite":suite,"arm":arm,"task_id":task,"initial_state_id":init}
                for name in ("policy_decision","actual_attention","policy_latency_ms","paper_prefill_cuda_ms","subsequent_decode_cuda_ms",
                             "common_decoder_loop_cuda_ms","fa2_attention_kernel_calls","attention_stats_age_decisions","attention_stats_source_decision_zero_based",
                             "attention_stats_newly_captured","attention_stats_refreshed_for_fallback","reusable_visual_tokens","selector_candidate_tokens",
                             "kv_projection_rows_computed","kv_projection_rows_dense_denominator","kv_projection_rows_omitted","hidden_rows_omitted",
                             "hidden_rows_dense_denominator","full_refresh_decision","full_refresh_fallback","gripper_detection_valid",
                             "keepb_schedule_host_ms","mean_action_token_confidence_margin","min_action_token_confidence_margin",
                             "confidence_margin_change_from_previous_decision","control_cycle_seconds"):
                    dr[name]=x.get(name)
                counter=x.get("attention_staleness_counterfactual") or {}
                for name in ("selection_jaccard","action_exact","action_l2_deviation","action_max_abs_deviation"):
                    dr["next_step_"+name]=counter.get(name)
                decision_rows.append(dr)
        a,b=pair[arms[0]],pair[arms[1]]
        if a is not None and b is not None:
            la=[r["policy_latency_ms"] for r in a["decisions"]]; lb=[r["policy_latency_ms"] for r in b["decisions"]]
            paired_rows.append({"suite":suite,"task_id":task,"initial_state_id":init,"control_success":int(a["success"]),
                "hta_n2_success":int(b["success"]),"outcome":"win" if b["success"] and not a["success"] else "loss" if a["success"] and not b["success"] else "tie",
                "control_steps":a["policy_decisions"],"hta_n2_steps":b["policy_decisions"],
                "steps_delta_hta_minus_control":b["policy_decisions"]-a["policy_decisions"],
                "control_latency_mean_ms":statistics.mean(la),"hta_n2_latency_mean_ms":statistics.mean(lb),
                "paired_mean_latency_delta_ms":statistics.mean(lb)-statistics.mean(la),
                "control_episode_seconds":a["episode_wall_seconds"],"hta_n2_episode_seconds":b["episode_wall_seconds"]})

    write_csv(root/"scenario_results.csv",scenario_rows)
    write_csv(root/"per_decision_metrics.csv",decision_rows)
    write_csv(root/"paired_success_analysis.csv",paired_rows)
    suite_summary=[]
    for suite in ("libero_spatial","libero_object","libero_goal","libero_10"):
        for arm in arms:
            rr=[r for r in scenario_rows if r["suite"]==suite and r["arm"]==arm]
            if rr:
                suite_summary.append({"suite":suite,"arm":arm,"episodes":len(rr),"successes":sum(r["success"] for r in rr),
                    "success_rate":statistics.mean(r["success"] for r in rr),"mean_steps":statistics.mean(r["decisions"] for r in rr),
                    "mean_episode_wall_seconds":statistics.mean(r["episode_wall_seconds"] for r in rr),
                    "mean_policy_latency_ms":statistics.mean(r["latency_mean_ms"] for r in rr),
                    "mean_reusable_tokens":statistics.mean(r["mean_reusable_visual_tokens"] for r in rr),
                    "mean_kv_rows_omitted":statistics.mean(r["mean_kv_projection_rows_omitted"] for r in rr)})
    write_csv(root/"per_suite_summary.csv",suite_summary)
    backend_summary=[]
    for backend in ("manual","flash_attention_2"):
        rr=[r for r in decision_rows if r.get("arm")=="HTA-N2" and r.get("actual_attention")==backend]
        if rr:
            backend_summary.append({"backend":backend,"decisions":len(rr),"mean_policy_latency_ms":statistics.mean(r["policy_latency_ms"] for r in rr),
                "median_policy_latency_ms":statistics.median(r["policy_latency_ms"] for r in rr),"p95_policy_latency_ms":percentile([r["policy_latency_ms"] for r in rr],.95),
                "mean_prefill_ms":statistics.mean(r["paper_prefill_cuda_ms"] for r in rr if r.get("paper_prefill_cuda_ms") is not None),
                "mean_decode_ms":statistics.mean(r["subsequent_decode_cuda_ms"] for r in rr if r.get("subsequent_decode_cuda_ms") is not None),
                "mean_fa2_kernel_calls":statistics.mean(r.get("fa2_attention_kernel_calls",0) or 0 for r in rr),
                "mean_reusable_visual_tokens":statistics.mean(r.get("reusable_visual_tokens",0) or 0 for r in rr),
                "mean_omitted_kv_rows":statistics.mean(r.get("kv_projection_rows_omitted",0) or 0 for r in rr),
                "mean_omitted_hidden_rows":statistics.mean(r.get("hidden_rows_omitted",0) or 0 for r in rr)})
    write_csv(root/"backend_latency_summary.csv",backend_summary)

    # Paired task-cluster bootstrap, stratified within suite; all states of a
    # sampled task travel together. This describes the fixed regression set.
    grouped=defaultdict(list)
    for p in paired_rows: grouped[(p["suite"],p["task_id"])].append(p)
    rng=random.Random(20261231); boot_success=[]; boot_latency=[]
    if len(paired_rows)==36:
        suite_tasks={s:sorted({t for ss,t in grouped if ss==s}) for s in ("libero_spatial","libero_object","libero_goal","libero_10")}
        for _ in range(5000):
            sample=[]
            for suite,tasks in suite_tasks.items():
                for task in [rng.choice(tasks) for __ in tasks]: sample.extend(grouped[(suite,task)])
            boot_success.append(statistics.mean(r["hta_n2_success"]-r["control_success"] for r in sample))
            boot_latency.append(statistics.mean(r["paired_mean_latency_delta_ms"] for r in sample))
    staleness=[]; predictor_rows=[]; next_rows=[]
    for (suite,arm,task,init),d in records.items():
        if arm!="HTA-N2": continue
        decision={int(x["policy_decision"]):x for x in d["decisions"]}
        for ref in d.get("attention_reference_decisions",[]):
            t=int(ref["fa2_decision_zero_based"]); event={"suite":suite,"task_id":task,"initial_state_id":init,"decision":t,
                "top120_overlap":ref.get("top120_overlap"),"top120_jaccard":ref.get("top120_jaccard"),
                "newly_relevant_count":len(ref.get("newly_relevant_patch_ids",[])),
                "stale_unnecessary_protection_count":ref.get("stale_unnecessary_protection_count"),
                "newly_relevant_but_reused_count":len(ref.get("newly_relevant_but_actually_reused_patch_ids",[])),
                "entropy_delta_mean_abs":ref.get("entropy_delta_mean_abs"),"schedule_changed_layers":ref.get("schedule_changed_layers"),
                "schedule_mean_abs_delta":ref.get("schedule_mean_abs_delta"),"same_input_action_exact":ref.get("same_input_action_exact"),
                "same_input_action_l2_deviation":ref.get("same_input_action_l2_deviation"),
                "same_input_action_token_disagreements":ref.get("same_input_action_token_disagreements"),
                "manual_reference_kv_relative_l2":ref.get("manual_reference_outgoing_kv_error",{}).get("relative_l2"),
                "manual_reference_kv_p99_abs":ref.get("manual_reference_outgoing_kv_error",{}).get("p99_abs_sampled"),
                "manual_reference_extra_latency_ms":ref.get("manual_reference_extra_latency_ms")}
            memp=root/"closed_loop"/suite/arm/"memory"/f"{task}_{init}"/f"{t:04d}.npz"
            if memp.exists():
                with np.load(memp) as m:
                    drift=np.asarray(m["consecutive_cosine_distance"],dtype=float)
                    event["feature_consecutive_cosine_mean"]=float(np.nanmean(drift)) if np.isfinite(drift).any() else None
                    event["feature_consecutive_cosine_p95"]=float(np.nanpercentile(drift,95)) if np.isfinite(drift).any() else None
                    masks={"foreground":np.asarray(m["foreground"],bool),"background":np.asarray(m["background_candidates"],bool),
                           "relevant_background":np.asarray(m["task_relevant_background"],bool),
                           "gripper":np.asarray(m["gripper"],bool),"reuse_candidate":np.asarray(m["selector_reusable"],bool)}
                    for name,mask in masks.items():
                        vals=drift[mask & np.isfinite(drift)]
                        event[f"drift_{name}_mean"]=float(np.mean(vals)) if vals.size else None
                        event[f"drift_{name}_frac_over_0_055704"]=float(np.mean(vals>0.055704)) if vals.size else None
                    source_dist=np.asarray(m["source_relative_cosine_distance"],dtype=float)
                    event["feature_source_cosine_mean"]=float(np.nanmean(source_dist)) if np.isfinite(source_dist).any() else None
                    event["foreground_token_count"]=int(np.sum(m["foreground"]))
                    if "previous_categories" in m and np.all(m["previous_categories"] != 255):
                        previous_protected_fg=np.isin(m["previous_categories"],[0,1])
                        current_protected_fg=np.isin(m["categories"],[0,1])
                        event["protected_fg_to_bg"]=int(np.sum(previous_protected_fg & ~current_protected_fg))
                        event["bg_to_protected_fg"]=int(np.sum(~previous_protected_fg & current_protected_fg))
                    else:
                        event["protected_fg_to_bg"]=None; event["bg_to_protected_fg"]=None
                    event["reusable_count"]=int(np.sum(m["selector_reusable"]))
                    event["gripper_confidence"]=float(m["gripper_confidence"])
                    event["mean_source_age"]=float(np.mean(m["age_before"]))
                    event["max_source_age"]=int(np.max(m["age_before"]))
                    event["gripper_center_x"]=float(m["gripper_center_xy"][0]); event["gripper_center_y"]=float(m["gripper_center_xy"][1])
                    event["attention_stats_age_decisions"]=decision.get(t,{}).get("attention_stats_age_decisions")
                    if t>0:
                        prevp=memp.parent/f"{t-1:04d}.npz"
                        if prevp.exists():
                            with np.load(prevp) as pm:
                                u=int(np.sum(m["selector_reusable"]|pm["selector_reusable"]))
                                event["candidate_jaccard_prev"]=float(np.sum(m["selector_reusable"]&pm["selector_reusable"])/u) if u else 1.0
                                event["fg_iou_prev"]=float(np.sum(m["foreground"]&pm["foreground"])/max(1,np.sum(m["foreground"]|pm["foreground"])))
                                event["candidate_turnover_count"]=int(np.sum(m["selector_reusable"] != pm["selector_reusable"]))
                                event["foreground_flip_count"]=int(np.sum(m["foreground"] != pm["foreground"]))
                                prev_center=np.asarray(pm["gripper_center_xy"],float); cur_center=np.asarray(m["gripper_center_xy"],float)
                                event["gripper_displacement_pixels"]=float(np.linalg.norm(cur_center-prev_center)) if np.all(cur_center>=0) and np.all(prev_center>=0) else None
                                event["gripper_state_l1_change"]=float(np.sum(np.abs(np.asarray(m["robot_state"])[-2:]-np.asarray(pm["robot_state"])[-2:])))
                                at=np.asarray(m["action_token_ids"]); pat=np.asarray(pm["action_token_ids"])
                                event["action_token_disagreements_vs_previous_decision"]=int(np.count_nonzero(at!=pat)) if at.shape==pat.shape else None
            ref_npz=Path(ref.get("artifact",""))
            if ref_npz and not ref_npz.is_absolute(): ref_npz=root/"closed_loop"/ref_npz
            if ref_npz.exists():
                with np.load(ref_npz) as z:
                    s=np.sort(np.asarray(z["stale_score_256"],dtype=float))[::-1]
                    event["relevance_top120_boundary_margin"]=float(s[119]-s[120])
                    q=np.asarray(z["stale_score_256"],dtype=float); q=np.maximum(q,0)
                    q=q/q.sum() if q.sum()>0 else np.full_like(q,1/max(1,q.size))
                    event["relevance_entropy_normalized"]=float(-(q*np.log(np.maximum(q,1e-12))).sum()/math.log(max(2,q.size)))
            prior=decision.get(t-1)
            event["previous_action_confidence_margin"]=prior.get("mean_action_token_confidence_margin") if prior else None
            staleness.append(event)
            # Direct next-decision stale-vs-refreshed replay is attached to t+1.
            nxt=decision.get(t+1,{}).get("attention_staleness_counterfactual")
            if nxt:
                next_rows.append({"suite":suite,"task_id":task,"initial_state_id":init,"source_fa2_decision":t,
                    "counterfactual_decision":nxt.get("counterfactual_decision"),"reusable_set_jaccard":nxt.get("selection_jaccard"),
                    "action_exact":nxt.get("action_exact"),"action_l2_deviation":nxt.get("action_l2_deviation"),
                    "action_max_abs_deviation":nxt.get("action_max_abs_deviation"),
                    "reused_positions_added":len(nxt.get("reusable_positions_added_by_fresh_stats",[])),
                    "reused_positions_removed":len(nxt.get("reusable_positions_removed_by_fresh_stats",[]))})
    write_csv(root/"staleness_reference_metrics.csv",staleness)
    write_csv(root/"next_step_counterfactual_metrics.csv",next_rows)
    targets=["top120_jaccard","newly_relevant_but_reused_count","schedule_changed_layers","same_input_action_l2_deviation"]
    predictors=["feature_consecutive_cosine_mean","feature_consecutive_cosine_p95","feature_source_cosine_mean",
                "drift_foreground_mean","drift_background_mean","drift_relevant_background_mean","drift_gripper_mean","drift_reuse_candidate_mean",
                "drift_foreground_frac_over_0_055704","drift_background_frac_over_0_055704","drift_relevant_background_frac_over_0_055704",
                "foreground_token_count","protected_fg_to_bg","bg_to_protected_fg","reusable_count","candidate_turnover_count","candidate_jaccard_prev","fg_iou_prev",
                "gripper_confidence","gripper_displacement_pixels","gripper_state_l1_change","mean_source_age","max_source_age","attention_stats_age_decisions",
                "relevance_top120_boundary_margin","relevance_entropy_normalized","previous_action_confidence_margin"]
    corr={}
    for y in targets:
        corr[y]={}
        for x in predictors:
            r,n=spearman([e.get(x) for e in staleness],[e.get(y) for e in staleness])
            corr[y][x]={"spearman_rho":r,"n":n}
    corr_by_suite={}
    for suite in ("libero_spatial","libero_object","libero_goal","libero_10"):
        sample=[e for e in staleness if e["suite"]==suite]
        corr_by_suite[suite]={}
        for y in targets:
            corr_by_suite[suite][y]={}
            for x in predictors:
                rho,n=spearman([e.get(x) for e in sample],[e.get(y) for e in sample])
                corr_by_suite[suite][y][x]={"spearman_rho":rho,"n":n}
    corr_by_suite_rows=[]
    for suite, outcomes in corr_by_suite.items():
        for outcome, pred in outcomes.items():
            for predictor, value in pred.items():
                corr_by_suite_rows.append({"suite":suite,"outcome":outcome,"predictor":predictor,**value})
    write_csv(root/"predictor_correlations_by_suite.csv",corr_by_suite_rows)
    summary={"experiment":"HTA-01","records":len(records),"paired_scenarios":len(paired_rows),"complete":len(records)==72,
        "success_by_arm":{arm:{"successes":sum(r["success"] for r in scenario_rows if r["arm"]==arm),"episodes":sum(r["arm"]==arm for r in scenario_rows)} for arm in arms},
        "paired_outcomes":{"wins":sum(r["outcome"]=="win" for r in paired_rows),"losses":sum(r["outcome"]=="loss" for r in paired_rows),"ties":sum(r["outcome"]=="tie" for r in paired_rows)},
        "paired_point_estimates":{"success_rate_difference_hta_minus_control":statistics.mean(r["hta_n2_success"]-r["control_success"] for r in paired_rows) if paired_rows else None,
            "paired_mean_policy_latency_difference_ms_hta_minus_control":statistics.mean(r["paired_mean_latency_delta_ms"] for r in paired_rows) if paired_rows else None,
            "control_successes":sum(r["control_success"] for r in paired_rows),"hta_n2_successes":sum(r["hta_n2_success"] for r in paired_rows)},
        "reuse_summary":{"mean_reusable_visual_tokens_control":statistics.mean(r["mean_reusable_visual_tokens"] for r in scenario_rows if r["arm"]=="HTA-Control") if scenario_rows else None,
            "mean_reusable_visual_tokens_hta_n2":statistics.mean(r["mean_reusable_visual_tokens"] for r in scenario_rows if r["arm"]=="HTA-N2") if scenario_rows else None,
            "mean_kv_projection_rows_omitted_control":statistics.mean(r["mean_kv_projection_rows_omitted"] for r in scenario_rows if r["arm"]=="HTA-Control") if scenario_rows else None,
            "mean_kv_projection_rows_omitted_hta_n2":statistics.mean(r["mean_kv_projection_rows_omitted"] for r in scenario_rows if r["arm"]=="HTA-N2") if scenario_rows else None},
        "counterfactual_summary":{"action_mismatch_count":sum(not bool(r.get("action_exact")) for r in next_rows),
            "action_mismatch_rate":statistics.mean(not bool(r.get("action_exact")) for r in next_rows) if next_rows else None},
        "task_cluster_bootstrap_95pct_ci":{"success_rate_difference_hta_minus_control":[percentile(boot_success,.025),percentile(boot_success,.975)] if boot_success else None,
             "paired_mean_policy_latency_difference_ms_hta_minus_control":[percentile(boot_latency,.025),percentile(boot_latency,.975)] if boot_latency else None,
             "bootstrap_replicates":len(boot_success),"unit":"task, stratified by suite"},
        "staleness_reference_count":len(staleness),"next_step_counterfactual_count":len(next_rows),
        "staleness_reference_summary":{"mean_top120_jaccard":statistics.mean(e["top120_jaccard"] for e in staleness) if staleness else None,
            "mean_newly_relevant_but_reused":statistics.mean(e["newly_relevant_but_reused_count"] for e in staleness) if staleness else None,
            "mean_schedule_changed_layers":statistics.mean(e["schedule_changed_layers"] for e in staleness) if staleness else None,
            "same_input_action_disagreement_rate":statistics.mean(not bool(e["same_input_action_exact"]) for e in staleness) if staleness else None},
        "predictor_spearman":corr,"predictor_spearman_by_suite":corr_by_suite,
        "interpretation_guardrail":"These are a fixed regression benchmark, not independent generalization data. A nonsignificant interval does not establish success equivalence."}
    (root/"summary.json").write_text(json.dumps(summary,indent=2,sort_keys=True)+'\n')

    suites=["libero_spatial","libero_object","libero_goal","libero_10"]
    vals={arm:[] for arm in arms}
    for arm in arms:
        for suite in suites:
            rr=[r for r in scenario_rows if r["suite"]==suite and r["arm"]==arm]
            vals[arm].append(sum(r["success"] for r in rr)/len(rr) if rr else None)
    svg_bars(root/"figures/success_by_suite.svg","HTA-01 success by suite",suites,
        [(arm,vals[arm],None) for arm in arms],"success rate",1.0)
    backends=["manual","flash_attention_2"]
    lat_by_backend=[]
    for backend in backends:
        lat_by_backend.append([r["policy_latency_ms"] for r in decision_rows if r.get("arm")=="HTA-N2" and r.get("actual_attention")==backend])
    svg_bars(root/"figures/backend_latency_mean.svg","HTA-N2 policy-call mean latency by backend",backends,
        [("Mean milliseconds",[statistics.mean(x) if x else None for x in lat_by_backend],None)],"milliseconds")
    if staleness:
        svg_bars(root/"figures/staleness_jaccard_by_suite.svg","Manual-reference top-120 relevance Jaccard",suites,
            [("Top-120 Jaccard",[statistics.mean(r["top120_jaccard"] for r in staleness if r["suite"]==s) if any(r["suite"]==s for r in staleness) else None for s in suites],None)],"Jaccard",1.0)
        svg_scatter(root/"figures/feature_drift_vs_schedule_changes.svg","Feature drift and changed layer schedule",
                    [(r.get("feature_consecutive_cosine_mean"),r.get("schedule_changed_layers")) for r in staleness],
                    "Mean consecutive patch cosine distance","Changed schedule layers (of 32)")
        svg_scatter(root/"figures/feature_drift_vs_newly_reused.svg","Feature drift and newly relevant patches reused",
                    [(r.get("feature_consecutive_cosine_mean"),r.get("newly_relevant_but_reused_count")) for r in staleness],
                    "Mean consecutive patch cosine distance","Newly relevant patches reused under stale ranking")
        svg_scatter(root/"figures/feature_drift_vs_action_deviation.svg","Feature drift and same-input action deviation",
                    [(r.get("feature_consecutive_cosine_mean"),r.get("same_input_action_l2_deviation")) for r in staleness],
                    "Mean consecutive patch cosine distance","Action L2 difference: FA2 vs manual reference")
        svg_scatter(root/"figures/relevance_boundary_vs_overlap.svg","Top-120 boundary margin and stale/reference overlap",
                    [(r.get("relevance_top120_boundary_margin"),r.get("top120_jaccard")) for r in staleness],
                    "Score margin at stale top-120 boundary","Top-120 Jaccard")

    def mdtable(headers, rows):
        return "| "+" | ".join(headers)+" |\n|"+"|".join(["---"]*len(headers))+"|\n"+"\n".join("| "+" | ".join(str(v) for v in row)+" |" for row in rows)
    def fmt(v,d=3): return "—" if v is None else f"{v:.{d}f}"
    all_arm=[]
    for arm in arms:
        rr=[r for r in scenario_rows if r["arm"]==arm]
        if rr:
            all_arm.append((arm,len(rr),sum(r["success"] for r in rr),fmt(statistics.mean(r["success"] for r in rr)),
                fmt(statistics.mean(r["decisions"] for r in rr),1),fmt(statistics.mean(r["latency_mean_ms"] for r in rr),1),
                fmt(100*sum(r["mean_reusable_visual_tokens"]*r["decisions"] for r in rr)/(256*sum(r["decisions"] for r in rr)),1)))
    suite_rows=[]
    for r in suite_summary:
        suite_rows.append((r["suite"],r["arm"],f'{r["successes"]}/{r["episodes"]}',fmt(r["success_rate"]),fmt(r["mean_steps"],1),fmt(r["mean_policy_latency_ms"],1),fmt(r["mean_reusable_tokens"],1)))
    report=("# HTA-01 master report\n\n"
        f"**Analysis state:** {'complete' if len(records)==72 else 'partial'}. Completed episode-arm records: {len(records)}/72.\n\n"
        "HTA-Control is manual attention at each complete decision. HTA-N2 alternates manual and FlashAttention 2 by complete decision. This is a fixed regression benchmark, not independent generalization data. All intervals below are task-cluster bootstrap intervals stratified by suite. A nonsignificant interval is not evidence of equivalence.\n\n"
        "## Overall results\n\n"+mdtable(["Arm","Episodes","Successes","Success rate","Mean steps","Mean policy-call ms","Effective visual reuse %"],all_arm)+"\n\n"
        "## Per-suite results\n\n"+mdtable(["Suite","Arm","Success","Rate","Mean steps","Mean call ms","Mean reusable patches"],suite_rows)+"\n\n"
        f"Paired outcome counts (HTA-N2 vs Control): {summary['paired_outcomes']['wins']} wins, {summary['paired_outcomes']['losses']} losses, {summary['paired_outcomes']['ties']} ties.\n\n"
        f"Task-cluster bootstrap 95% interval for success-rate difference: {summary['task_cluster_bootstrap_95pct_ci']['success_rate_difference_hta_minus_control']}. "
        f"For paired per-scenario mean policy latency difference (ms): {summary['task_cluster_bootstrap_95pct_ci']['paired_mean_policy_latency_difference_ms_hta_minus_control']}.\n\n"
        "## Relevance staleness\n\n"
        f"Manual references: {len(staleness)}; next-decision counterfactual comparisons: {len(next_rows)}. "
        f"Mean top-120 Jaccard: {fmt(summary['staleness_reference_summary']['mean_top120_jaccard'])}; "
        f"mean newly relevant positions still reused: {fmt(summary['staleness_reference_summary']['mean_newly_relevant_but_reused'],2)}; "
        f"mean schedule layers changed: {fmt(summary['staleness_reference_summary']['mean_schedule_changed_layers'],2)}.\n\n"
        "## Interpretation guardrails\n\n"
        "Full-refresh and fallback decisions remain part of effective reuse denominators. Latency is measured at complete policy-call level and separately with the inherited prefill and decode timers. Cloned-cache manual references are outside production timing. Their outputs are counterfactual measurements, not ground-truth relevance or proof that reuse is safe. The first-run LIBERO prompt was fixed before any episode; no episode was discarded or retrained.\n\n"
        "See `COMPARATIVE_LATENCY_REPORT.md`, `TASK_RELEVANCE_STALENESS_REPORT.md`, and `REFRESH_PREDICTOR_ANALYSIS.md` for focused interpretation.\n")
    (root/"HTA01_MASTER_REPORT.md").write_text(report)

    latency_report=("# HTA-01 comparative latency report\n\n"
        "Complete policy-call latency is the primary end-to-end measure. Inherited VLA-Cache prefill-loop and subsequent decode CUDA-event timers are reported separately. FA2 call counts expose launch fragmentation under exact sparse-position causal execution. Manual reference replays are excluded from production-call timing and included in episode-wall overhead.\n\n"
        +mdtable(["Backend in HTA-N2","Decisions","Mean ms","Median ms","P95 ms","Mean prefill ms","Mean decode ms","FA2 calls/decision","Reusable patches"],
            [(r["backend"],r["decisions"],fmt(r["mean_policy_latency_ms"],1),fmt(r["median_policy_latency_ms"],1),fmt(r["p95_policy_latency_ms"],1),fmt(r["mean_prefill_ms"],1),fmt(r["mean_decode_ms"],1),fmt(r["mean_fa2_kernel_calls"],1),fmt(r["mean_reusable_visual_tokens"],1)) for r in backend_summary])+"\n\n"
        "The comparison uses the same HTA-N2 runtime instrumentation for both backend types. Compare against HTA-Control per paired scenario and task-cluster intervals before making a net-latency claim."
        " Reuse/projection-row counts are not latency savings by themselves.\n")
    (root/"COMPARATIVE_LATENCY_REPORT.md").write_text(latency_report)
    staleness_report=("# HTA-01 task-relevance staleness report\n\n"
        f"The fixed eight-phase sampling rule produced {len(staleness)} manual-reference comparisons across completed HTA-N2 episodes and {len(next_rows)} next-decision stale-vs-refreshed counterfactuals. "
        "For each sampled FA2 decision, manual attention was recomputed on the identical observation and a cloned incoming cache. The live cache and trajectory were not advanced by this reference.\n\n"
        +mdtable(["Measure","Observed"],[("Mean top-120 Jaccard",fmt(summary['staleness_reference_summary']['mean_top120_jaccard'])),
            ("Mean newly relevant but reused patches",fmt(summary['staleness_reference_summary']['mean_newly_relevant_but_reused'],2)),
            ("Mean layers with changed schedule",fmt(summary['staleness_reference_summary']['mean_schedule_changed_layers'],2)),
            ("Same-input action disagreement rate",fmt(summary['staleness_reference_summary']['same_input_action_disagreement_rate']))])+"\n\n"
        "Ranking changes, newly relevant-but-reused patches, entropy and schedule differences are diagnostics. They do not establish that any such token would cause a policy error. Next-step action differences are paired counterfactuals with identical incoming K/V and observation.\n")
    (root/"TASK_RELEVANCE_STALENESS_REPORT.md").write_text(staleness_report)
    predictor_lines=["# HTA-01 refresh-predictor analysis","","Spearman associations are exploratory, based on sampled FA2/manual-reference events, and are not an adaptive gate. Negative values for ranking Jaccard indicate that larger predictor values are associated with lower stale/reference overlap. Correlation does not establish causality.","",mdtable(["Outcome","Predictor","Spearman rho","n"],[(y,x,fmt(v['spearman_rho'],3),v['n']) for y in targets for x,v in corr[y].items() if v['n']>=3]),"",
        "Cheap candidate signals include current/previous image feature drift, semantic-mask transitions, candidate turnover, previous action confidence, gripper displacement/confidence, and current cache age. Retrospective variables such as current-action confidence and manual-reference ranking differences are diagnostics only and cannot gate the same decision.",""]
    (root/"REFRESH_PREDICTOR_ANALYSIS.md").write_text("\n".join(predictor_lines))

    status={"experiment":"HTA-01","state":"analysis_complete" if len(records)==72 else "partial_analysis",
        "episodes":len(records),"expected_episodes":72,"analysis_timestamp_utc":__import__('datetime').datetime.now(__import__('datetime').timezone.utc).isoformat(),
        "outputs":["scenario_results.csv","per_decision_metrics.csv","paired_success_analysis.csv","per_suite_summary.csv","staleness_reference_metrics.csv","next_step_counterfactual_metrics.csv","summary.json","figures/"],
        "source":"analyze_hta.py"}
    (root/"ANALYSIS_STATUS.json").write_text(json.dumps(status,indent=2)+'\n')
    return 0


if __name__ == "__main__":
    import argparse
    p=argparse.ArgumentParser(); p.add_argument('--root',type=Path,required=True); p.add_argument('--allow-partial',action='store_true')
    a=p.parse_args(); main(a.root,a.allow_partial)
