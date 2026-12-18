#!/usr/bin/env python3
"""CPU-only MEM-02A/B/C/E/G analysis over PassiveObserver MEM-01 NPZ records.

Does not infer unavailable K/V error or action-deviation measurements. The
input NPZs are expected at MEMORY_ROOT/V2-E3-Gripper/[suite/]task_state/*.npz.
Episode ledgers provide scenario metadata and may include suite/task identifiers.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

TAU = 0.05570436269044876
CATS = {0: "GRIPPER", 1: "FOREGROUND", 2: "RELEVANT_BACKGROUND", 3: "BACKGROUND", 255: "UNKNOWN"}
STREAK_BINS = ((1, 1, "1"), (2, 2, "2"), (3, 4, "3-4"), (5, 9, "5-9"),
               (10, 19, "10-19"), (20, 39, "20-39"), (40, 79, "40-79"), (80, 10**9, "80+"))


def cosine_distance(x, y):
    x, y = np.asarray(x, np.float32), np.asarray(y, np.float32)
    den = np.linalg.norm(x, axis=-1) * np.linalg.norm(y, axis=-1)
    sim = np.divide(np.sum(x*y, axis=-1), den, out=np.full(den.shape, np.nan, np.float32), where=den > 1e-12)
    return np.clip(1.0-sim, 0., 2.)


def load_json(p):
    return json.loads(Path(p).read_text())


def write_csv(path, rows):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    if not rows: path.write_text("");return
    fields=list(dict.fromkeys(k for r in rows for k in r))
    with path.open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=fields,extrasaction="ignore",lineterminator="\n");w.writeheader();w.writerows(rows)


def task_cluster_ci(samples_by_task, seed=20261216, draws=5000):
    """Bootstrap task means; each mapping value is a list of sample values."""
    vals=[float(np.mean(v)) for v in samples_by_task.values() if len(v)]
    if not vals:return {"estimate":None,"ci95_low":None,"ci95_high":None,"tasks":0}
    x=np.asarray(vals);rng=np.random.default_rng(seed)
    boot=np.mean(rng.choice(x,size=(draws,len(x)),replace=True),axis=1)
    return {"estimate":float(x.mean()),"ci95_low":float(np.quantile(boot,.025)),"ci95_high":float(np.quantile(boot,.975)),"tasks":len(x)}


def scenario_suite(ep, ep_path, default_suite=None):
    for k in ("suite", "suite_name", "benchmark"):
        if ep.get(k):
            suite=str(ep[k]).replace("libero_", "").lower()
            return "long" if suite == "10" else suite
    # Optional suite path segment (e.g. V2-E3-Gripper/libero_goal/4_0/...).
    for part in ep_path.parts:
        p=part.lower().replace("libero_", "")
        if p == "10":return "long"
        if p in {"spatial","object","goal","long"}:return p
    if default_suite:
        suite=default_suite.lower().replace("libero_", "")
        return "long" if suite == "10" else suite
    return "unknown"


def load_dataset(memory_root, episode_root, default_suite=None):
    memroot, eproot=Path(memory_root),Path(episode_root)
    records=[];warnings=[];availability=Counter()
    for jp in sorted(eproot.rglob("*.json")):
        try:ep=load_json(jp)
        except Exception as ex:warnings.append(f"invalid episode JSON {jp}: {ex}");continue
        if not isinstance(ep.get("decisions"),list):continue
        task=int(ep.get("task_id",ep.get("task",-1)));state=int(ep.get("initial_state_id",ep.get("state_id",-1)))
        suite=scenario_suite(ep,jp,default_suite)
        episode=f"{suite}/{task}_{state}"
        # Support both historical V2 MEM-01 and suite-nested future MEM-02 trees.
        candidates=list(memroot.rglob(f"{task}_{state}"))
        folders=[p for p in candidates if p.is_dir() and any(p.glob("*.npz"))]
        if not folders:
            warnings.append(f"no NPZ folder for {episode}");continue
        # Pick path matching suite segment when present; otherwise retain the unique folder.
        matches=[p for p in folders if suite in [z.lower().replace("libero_", "") for z in p.parts]]
        folder=(matches or folders)[0]
        ledger={int(d["policy_decision"]):d for d in ep["decisions"] if "policy_decision" in d}
        previous_features=None;previous_age_after=None
        streak=np.zeros(256,np.int32)
        for p in sorted(folder.glob("*.npz"),key=lambda x:int(x.stem)):
            step=int(p.stem)
            if step not in ledger:warnings.append(f"{episode}: NPZ step {step} absent ledger")
            drow=ledger.get(step,{})
            with np.load(p,allow_pickle=False) as z:
                required={"features":(256,1024),"scores":None,"categories":(256,),"processed_by_layer":(32,256),
                          "age_before":(32,256),"age_after":(32,256),"consecutive_cosine_distance":(256,),
                          "source_relative_cosine_distance":(32,256),"foreground":(256,),"gripper":(256,),
                          "background_candidates":(256,),"task_relevant_background":(256,),"selector_reusable":(256,)}
                arrays={}
                for key,shape in required.items():
                    if key not in z:raise ValueError(f"{p}: missing {key}")
                    a=np.asarray(z[key]);
                    if shape and a.shape!=shape:raise ValueError(f"{p}: {key} shape {a.shape}; expected {shape}")
                    arrays[key]=a
            # Keep the stored fp16 feature sequence compact across the 200
            # episodes; cosine operations upcast one transition at a time.
            features=arrays["features"].astype(np.float16, copy=False)
            cats=arrays["categories"].astype(np.uint8)
            delta=(np.full(256,np.nan,np.float32) if previous_features is None else cosine_distance(features,previous_features))
            saved=arrays["consecutive_cosine_distance"].astype(np.float32)
            if previous_features is not None and not np.allclose(delta,saved,atol=.002,rtol=.02,equal_nan=True):
                warnings.append(f"{episode}/{step}: DINO feature distance parity mismatch")
            raw_age=arrays["age_before"].astype(np.int32)
            age_before=(np.full((32,256),-1,np.int32) if previous_age_after is None else previous_age_after.copy())
            age_after=arrays["age_after"].astype(np.int32)
            processed=arrays["processed_by_layer"].astype(bool)
            if np.any(age_after[processed]!=0):warnings.append(f"{episode}/{step}: processed KV age did not reset")
            if previous_age_after is not None:
                known=age_before>=0
                if np.any(raw_age[known]!=age_before[known]+1):warnings.append(f"{episode}/{step}: source age convention mismatch")
                reused=~processed
                if np.any(age_after[reused]!=raw_age[reused]):warnings.append(f"{episode}/{step}: reused age differs from observer source age")
            categories=arrays["categories"]
            fg=arrays["foreground"].astype(bool);gr=arrays["gripper"].astype(bool)
            bgcand=arrays["background_candidates"].astype(bool);taskrel=arrays["task_relevant_background"].astype(bool)
            reusable=arrays["selector_reusable"].astype(bool)
            expected=np.full(256,255,np.uint8)
            fallback=bool(drow.get("full_refresh_fallback",False));full=bool(drow.get("full_refresh_decision",step==0))
            if not (fallback or full):expected[bgcand]=3;expected[taskrel]=2
            expected[fg]=1;expected[gr]=0
            if not np.array_equal(expected,categories):warnings.append(f"{episode}/{step}: analytical category precedence mismatch")
            item={"suite":suite,"task":task,"state":state,"task_cluster":f"{suite}:{task}","episode":episode,
                  "step":step,"features":features,"categories":categories,"delta":delta,
                  "src_drift":arrays["source_relative_cosine_distance"].astype(np.float32),
                  "age_before":age_before,"age_after":age_after,"processed":processed,"fg":fg,"gripper":gr,
                  "bgcand":bgcand,"taskrel":taskrel,"reusable":reusable,"full":full,"fallback":fallback,
                  "streak_before":streak.copy(),"ledger":drow,"path":str(p)}
            records.append(item);availability.update(arrays.keys())
            streak=np.where(categories==3,streak+1,0)
            previous_features=features.copy();previous_age_after=age_after.copy()
    records.sort(key=lambda r:(r["suite"],r["task"],r["state"],r["step"]))
    return records,warnings,availability


def analyze(records, outdir, warnings, availability):
    out=Path(outdir);out.mkdir(parents=True,exist_ok=True)
    byep=defaultdict(list)
    for r in records:byep[r["episode"]].append(r)
    for seq in byep.values():seq.sort(key=lambda x:x["step"])
    # A: per-suite fixed tau; category is assigned at t-1.
    update=[];trans=Counter();trans_den=Counter();trans_ep=defaultdict(lambda:defaultdict(Counter))
    for episode,seq in byep.items():
        for prev,cur in zip(seq,seq[1:]):
            if cur["step"]!=prev["step"]+1:continue
            d=cur["delta"]
            for a,b in zip(prev["categories"],cur["categories"]):
                key=(cur["suite"],int(a),int(b));trans[key]+=1;trans_den[(cur["suite"],int(a))]+=1
                trans_ep[cur["suite"]][episode][(int(a),int(b))]+=1
            for cid,name in CATS.items():
                mask=(prev["categories"]==cid)&np.isfinite(d)
                if not mask.any():continue
                vals=(d[mask]>TAU).astype(float)
                update.append({"suite":cur["suite"],"task":cur["task"],"state":cur["state"],"episode":episode,
                    "previous_category":name,"eligible_patch_pairs":int(mask.sum()),"updates_gt_tau":int(vals.sum()),
                    "update_rate":float(vals.mean()),"mean_distance":float(d[mask].mean()),"median_distance":float(np.median(d[mask]))})
    ua=[]
    suites=sorted({r["suite"] for r in records})
    for suite in suites:
        for cid,name in CATS.items():
            rr=[r for r in update if r["suite"]==suite and r["previous_category"]==name]
            bytask=defaultdict(list)
            for r in rr:bytask[f"{suite}:{r['task']}"] .append(r["update_rate"])
            ci=task_cluster_ci(bytask)
            ua.append({"suite":suite,"category":name,"tau_frozen":TAU,"episodes":len({r['episode'] for r in rr}),
                       "eligible_patch_pairs":sum(r["eligible_patch_pairs"] for r in rr),"absolute_updates":sum(r["updates_gt_tau"] for r in rr),
                       "pooled_update_rate":sum(r["updates_gt_tau"] for r in rr)/max(1,sum(r["eligible_patch_pairs"] for r in rr)),
                       "task_equal_mean_rate":ci["estimate"],"ci95_low":ci["ci95_low"],"ci95_high":ci["ci95_high"],"tasks":ci["tasks"]})
    tr=[]
    for (suite,a,b),n in sorted(trans.items()):
        tr.append({"suite":suite,"from":CATS.get(a,"UNKNOWN"),"to":CATS.get(b,"UNKNOWN"),"count":n,
                   "row_probability":n/max(1,trans_den[(suite,a)])})
    # B: BG run ending at t-1 -> changes/transitions at t, with valid current category denominator.
    persistence=[]
    for episode,seq in byep.items():
        for prev,cur in zip(seq,seq[1:]):
            if cur["step"]!=prev["step"]+1:continue
            streak=prev["streak_before"]+(prev["categories"]==3)
            dist=cur["delta"];src=np.nanmean(cur["src_drift"],axis=0)
            known=(cur["categories"]!=255)
            for lo,hi,label in STREAK_BINS:
                m=(prev["categories"]==3)&(streak>=lo)&(streak<=hi)&np.isfinite(dist)
                if not m.any():continue
                mk=m&known;den=int(mk.sum())
                persistence.append({"suite":cur["suite"],"task":cur["task"],"episode":episode,"step":cur["step"],"streak_bin":label,
                    "n_prior_background":int(m.sum()),"n_known_next_category":den,
                    "background_retention":float(np.mean(cur["categories"][mk]==3)) if den else None,
                    "change_probability_gt_tau":float(np.mean(dist[m]>TAU)),"mean_adjacent_distance":float(np.mean(dist[m])),
                    "mean_source_relative_feature_drift":float(np.nanmean(src[m])),
                    "kv_error_available":False,"kv_error":None})
    persistence_summary=[]
    for suite in suites:
        for _,_,label in STREAK_BINS:
            rows=[r for r in persistence if r["suite"]==suite and r["streak_bin"]==label]
            for metric in ("background_retention","change_probability_gt_tau","mean_adjacent_distance","mean_source_relative_feature_drift"):
                bytask=defaultdict(list)
                for r in rows:
                    if r[metric] is not None and np.isfinite(r[metric]):bytask[f"{suite}:{r['task']}"] .append(float(r[metric]))
                ci=task_cluster_ci(bytask)
                persistence_summary.append({"suite":suite,"streak_bin":label,"outcome":metric,
                    "episodes":len({r["episode"] for r in rows}),"transition_rows":len(rows),
                    "known_next_category_samples":sum(r["n_known_next_category"] for r in rows),**ci})
    # C: patch/layer age, semantic category at t-1, feature drift; one row per suite/category/layer/age.
    agegroups=defaultdict(lambda:dict(n=0,age_b=[],age_a=[],adj=[],src=[],bgstreak=[]))
    for episode,seq in byep.items():
        for idx,r in enumerate(seq):
            prev=seq[idx-1] if idx>0 and seq[idx-1]["step"]+1==r["step"] else None
            cats=prev["categories"] if prev else np.full(256,255,np.uint8)
            for layer in range(32):
                for p in range(256):
                    cid=int(cats[p]);ab=int(r["age_before"][layer,p]);aa=int(r["age_after"][layer,p])
                    if cid==255 or ab<0:continue
                    key=(r["suite"],CATS[cid],layer)
                    g=agegroups[key];g["n"]+=1;g["age_b"].append(ab);g["age_a"].append(aa)
                    if np.isfinite(r["delta"][p]):g["adj"].append(float(r["delta"][p]))
                    if np.isfinite(r["src_drift"][layer,p]):g["src"].append(float(r["src_drift"][layer,p]))
                    if cid==3:g["bgstreak"].append(int(r["streak_before"][p]+1))
    age_rows=[]
    for (suite,cat,layer),g in sorted(agegroups.items()):
        def corr(a,b):
            return float(np.corrcoef(a,b)[0,1]) if len(a)>1 and len(b)==len(a) and np.std(a)>0 and np.std(b)>0 else None
        age_rows.append({"suite":suite,"category":cat,"layer":layer,"n_patch_layer_decisions":g["n"],
          "mean_incoming_age":float(np.mean(g["age_b"])),"p95_incoming_age":float(np.quantile(g["age_b"],.95)),"mean_outgoing_age":float(np.mean(g["age_a"])),
          "mean_consecutive_feature_drift":float(np.mean(g["adj"])) if g["adj"] else None,
          "mean_source_relative_feature_drift":float(np.mean(g["src"])) if g["src"] else None,
          "age_vs_source_drift_correlation":corr(g["age_b"],g["src"]) if len(g["src"])==len(g["age_b"]) else None,
          "kv_error_available":False})
    age_bins=((0,0,"0"),(1,2,"1-2"),(3,5,"3-5"),(6,10,"6-10"),(11,20,"11-20"),(21,40,"21-40"),(41,80,"41-80"),(81,10**9,"81+"))
    age_bin_acc=defaultdict(lambda:dict(n=0,source_sum=0.,source_n=0,adj_sum=0.,adj_n=0))
    # Patch/layer records support age-vs-drift tables, but are not K/V errors.
    for episode,seq in byep.items():
        for idx,r in enumerate(seq):
            prev=seq[idx-1] if idx>0 and seq[idx-1]["step"]+1==r["step"] else None
            if prev is None:continue
            cats=prev["categories"]
            for layer in range(32):
                for p in range(256):
                    age=int(r["age_before"][layer,p]);cat=CATS.get(int(cats[p]),"UNKNOWN")
                    drift=float(r["src_drift"][layer,p]);adj=float(r["delta"][p])
                    if age<0 or cat=="UNKNOWN":continue
                    for lo,hi,label in age_bins:
                        if lo<=age<=hi:
                            key=(r["suite"],r["task"],layer,cat,label);a=age_bin_acc[key];a["n"]+=1
                            if np.isfinite(drift):a["source_sum"]+=drift;a["source_n"]+=1
                            if np.isfinite(adj):a["adj_sum"]+=adj;a["adj_n"]+=1
                            break
    age_bin_rows=[{"suite":k[0],"task":k[1],"layer":k[2],"category":k[3],"age_bin":k[4],"patch_layer_decisions":v["n"],
        "mean_source_relative_feature_drift":v["source_sum"]/v["source_n"] if v["source_n"] else None,
        "mean_consecutive_feature_drift":v["adj_sum"]/v["adj_n"] if v["adj_n"] else None,"kv_error_available":False}
        for k,v in sorted(age_bin_acc.items())]
    # G: category transition diagnostics; transitions, age, physical processing, drift, duration.
    transitions=[]
    for episode,seq in byep.items():
        for idx in range(1,len(seq)):
            prev,cur=seq[idx-1],seq[idx]
            if cur["step"]!=prev["step"]+1:continue
            for p,(a,b) in enumerate(zip(prev["categories"],cur["categories"])):
                a=int(a);b=int(b)
                labels={(1,3):"FOREGROUND_TO_BACKGROUND",(0,3):"GRIPPER_TO_BACKGROUND",(2,3):"RELEVANT_BACKGROUND_TO_BACKGROUND",(3,3):"BACKGROUND_PERSISTENCE"}
                label=labels.get((a,b),"BACKGROUND_TO_PROTECTED" if a==3 and b in (0,1,2) else None)
                if label is None:continue
                age=cur["age_before"][:,p];proc=cur["processed"][:,p]
                d=float(cur["delta"][p]);src=cur["src_drift"][:,p]
                # Duration in the destination category until the next known category change.
                duration=0
                for fut in seq[idx:]:
                    c=int(fut["categories"][p])
                    if c==255 or c!=b:break
                    duration+=1
                transitions.append({"suite":cur["suite"],"task":cur["task"],"episode":episode,"step":cur["step"],"patch":p,
                    "transition":label,"previous_category":CATS.get(a,"UNKNOWN"),"current_category":CATS.get(b,"UNKNOWN"),
                    "adjacent_feature_distance":d,"incoming_age_min":int(age[age>=0].min()) if np.any(age>=0) else None,
                    "incoming_age_mean":float(age[age>=0].mean()) if np.any(age>=0) else None,
                    "processed_layer_count":int(proc.sum()),"reused_layer_count":int((~proc).sum()),
                    "source_relative_feature_drift_mean":float(np.nanmean(src)),"duration_until_next_transition":duration,
                    "sampled_kv_error_available":False})
    reference_note={"analysis":"MEM-02D/E/F sampled direct-reference metrics",
                    "available":"computed by analyze_mem02_references.py from matched fresh-reference artifacts",
                    "action_score_margins_available":False,
                    "reason_score_margins_unavailable":"The validated action-generation call does not request per-token score outputs; instrumentation leaves generation settings unchanged."}
    write_csv(out/"mem02a_update_frequency.csv",ua);write_csv(out/"mem02a_category_transitions.csv",tr)
    write_csv(out/"mem02b_background_persistence.csv",persistence);write_csv(out/"mem02b_task_cluster_summary.csv",persistence_summary)
    write_csv(out/"mem02c_age_feature_drift.csv",age_rows);write_csv(out/"mem02c_age_bins.csv",age_bin_rows)
    write_csv(out/"mem02g_semantic_transitions.csv",transitions)
    (out/"mem02d_e_f_reference_analysis.json").write_text(json.dumps(reference_note,indent=2)+"\n")
    summary={"experiment_id":"V2-MEM-02","tau_frozen":TAU,"episodes":len(byep),"decisions":len(records),
      "suites":suites,"k_v_error_analysis":"reported separately in mem02d_* outputs","action_deviation_analysis":"reported separately in mem02e_action_deviations.csv",
      "available_npz_fields":sorted(availability),"unavailable_metrics":{"MEM-02E_action_score_margins":"not requested by the validated generation call; action/token comparisons are available without altering generation."},
      "warnings":warnings,"cluster_uncertainty":"task-cluster bootstrap of within-task means; patch/decision pairs are not treated as independent tasks",
      "limitations":[f"Temporal analysis contains {len(byep)} observed V2 episodes across {len(suites)} suite(s); interpretation is limited to the saved records.","Semantic category persistence is not segmentation accuracy.","Action-token score margins are unavailable because generation was left unchanged."]}
    (out/"summary.json").write_text(json.dumps(summary,indent=2)+"\n")
    (out/"validation.json").write_text(json.dumps({"valid":not warnings,"warnings":warnings,"records":len(records),"episodes":len(byep)},indent=2)+"\n")
    return summary


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--memory-root",required=True);p.add_argument("--episode-root",required=True)
    p.add_argument("--out",required=True);p.add_argument("--default-suite")
    a=p.parse_args();records,warnings,availability=load_dataset(a.memory_root,a.episode_root,a.default_suite)
    result=analyze(records,a.out,warnings,availability)
    # The analyzer's summary contract intentionally records unavailable direct
    # K/V and action-deviation analyses as separate artifacts. Do not fail
    # after successfully writing valid suite outputs because optional console
    # summary keys are absent.
    print(json.dumps({k:result[k] for k in ("episodes","decisions","suites")},indent=2))


if __name__=="__main__":main()
