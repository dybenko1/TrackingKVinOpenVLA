#!/usr/bin/env python3
"""Run MEM-02H/I one suite at a time with one pooled state-0 cutoff."""
from __future__ import annotations
import argparse, csv, json, os, subprocess, sys
from pathlib import Path
import numpy as np

SUITES=("libero_spatial","libero_object","libero_goal","libero_10")
TABLES=("mem02h_group_counterfactual.csv","mem02h_group_stable_lifetimes.csv","mem02i_refresh_intervals.csv")

def cosine_distance(x,y):
    x=np.asarray(x,np.float32);y=np.asarray(y,np.float32)
    den=np.linalg.norm(x,axis=-1)*np.linalg.norm(y,axis=-1)
    sim=np.divide(np.sum(x*y,axis=-1),den,out=np.full(den.shape,np.nan,np.float32),where=den>1e-12)
    return np.clip(1-sim,0,2)

def pooled_cutoff(memroot, eproot):
    ds=[]
    for jp in sorted(eproot.rglob("*.json")):
        if "V2-E3-Gripper" not in jp.parts: continue
        try: ep=json.loads(jp.read_text())
        except Exception: continue
        if int(ep.get("initial_state_id",ep.get("state_id",-1)))!=0: continue
        task=int(ep.get("task_id",ep.get("task",-1)))
        suite=str(ep.get("suite","unknown")).lower().replace("libero_","")
        if suite=="10":suite="long"
        name=f"{task}_0"
        folders=[p for p in memroot.rglob(name) if p.is_dir() and any(p.glob("*.npz"))]
        def norm_suite(part):
            value=part.lower().replace("libero_","")
            return "long" if value=="10" else value
        matches=[p for p in folders if suite in [norm_suite(z) for z in p.parts]]
        if not matches:continue
        paths=sorted(matches[0].glob("*.npz"),key=lambda p:int(p.stem))
        prev=None;prev_step=None
        for p in paths:
            step=int(p.stem)
            with np.load(p,allow_pickle=False) as z: cur=np.asarray(z["features"],np.float16)
            if prev is not None and step==prev_step+1: ds.append(cosine_distance(cur,prev))
            prev,prev_step=cur,step
    vals=np.concatenate([x[np.isfinite(x)] for x in ds]) if ds else np.asarray([],np.float32)
    if not vals.size:raise RuntimeError("No consecutive state-0 calibration transitions for pooled cutoff")
    return float(np.quantile(vals,.95))

def merge_csvs_bounded(paths, target):
    """Merge per-suite CSVs without retaining millions of event rows in RAM."""
    paths=[Path(p) for p in paths if Path(p).exists() and Path(p).stat().st_size]
    if not paths:
        Path(target).write_text("")
        return 0
    with paths[0].open(newline="") as first:
        fields=csv.DictReader(first).fieldnames or []
    target=Path(target);tmp=target.with_suffix(target.suffix+".tmp");count=0
    with tmp.open("w",newline="") as out:
        writer=csv.DictWriter(out,fieldnames=fields,extrasaction="ignore",lineterminator="\n")
        writer.writeheader()
        for path in paths:
            with path.open(newline="") as src:
                for row in csv.DictReader(src):
                    writer.writerow(row);count+=1
    os.replace(tmp,target)
    return count

def main():
    ap=argparse.ArgumentParser();ap.add_argument("--analyzer",required=True);ap.add_argument("--memory-root",required=True);ap.add_argument("--episode-root",required=True);ap.add_argument("--out",required=True);a=ap.parse_args()
    memroot,eproot,out=map(Path,(a.memory_root,a.episode_root,a.out));work=out/"_per_suite";work.mkdir(parents=True,exist_ok=True)
    cutoff=pooled_cutoff(memroot,eproot);print(f"POOLED_STATE0_Q95_CUTOFF={cutoff:.9g}",flush=True)
    summaries=[]
    for suite in SUITES:
        so=work/suite;sp=so/"summary.json"
        if not sp.exists():
            cmd=[sys.executable,a.analyzer,"--memory-root",str(memroot/suite/"V2-E3-Gripper"),"--episode-root",str(eproot/suite/"V2-E3-Gripper"),"--out",str(so),"--cutoff",str(cutoff)]
            print(f"START {suite}",flush=True);subprocess.run(cmd,check=True)
        summaries.append(json.loads(sp.read_text()));print(f"DONE {suite}: episodes={summaries[-1]['episodes']} decisions={summaries[-1]['decision_count']}",flush=True)
    out.mkdir(parents=True,exist_ok=True)
    for name in TABLES:
        merge_csvs_bounded([work/suite/name for suite in SUITES],out/name)
    rel=[s["task_relevance_top120"] for s in summaries]
    merged={"experiment":"V2-MEM-02H/I spatial counterfactual scaffold","threshold":{"source":"pooled state-0 95th percentile","cosine_distance":cutoff},"episodes":sum(s["episodes"] for s in summaries),"decision_count":sum(s["decision_count"] for s in summaries),"group_sizes":summaries[0]["group_sizes"],"intervals":summaries[0]["intervals"],"task_relevance_top120":{"field":"task_relevance_top120","available":all(x["available"] for x in rel),"missing_npz_count":sum(x["missing_npz_count"] for x in rel),"missing_examples":[e for x in rel for e in x.get("missing_examples",[])][:10],"interpretation":summaries[0]["task_relevance_top120"]["interpretation"]},"limitations":summaries[0]["limitations"]}
    tmp=out/"summary.json.tmp";tmp.write_text(json.dumps(merged,indent=2,allow_nan=False)+"\n");os.replace(tmp,out/"summary.json")
    if merged["episodes"]!=200:raise RuntimeError(f"Expected 200 V2 episodes, got {merged['episodes']}")
    print(json.dumps({"episodes":merged["episodes"],"decisions":merged["decision_count"],"cutoff":cutoff},indent=2),flush=True)
if __name__=="__main__":main()
