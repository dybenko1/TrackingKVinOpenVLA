#!/usr/bin/env python3
"""Stream large MEM-02H/I event tables into compact per-suite summaries."""
import argparse,csv
from collections import defaultdict
from pathlib import Path

def aggregate(src,dst,keys,metrics,boolean=()):
    acc=defaultdict(lambda:{"n":0,**{m+"_sum":0.0 for m in metrics},**{m+"_n":0 for m in metrics},**{m+"_true":0 for m in boolean}})
    src=Path(src)
    if src.exists() and src.stat().st_size:
        with src.open(newline="") as f:
            for row in csv.DictReader(f):
                episode=row.get("episode","")
                suite=episode.split("/",1)[0] if "/" in episode else "unknown"
                key=(suite,)+tuple(row.get(k,"") for k in keys)
                a=acc[key];a["n"]+=1
                for name in boolean:
                    a[name+"_true"]+=int(row.get(name,"").lower() in ("true","1"))
                for name in metrics:
                    try:v=float(row[name])
                    except (KeyError,ValueError,TypeError):continue
                    if v==v and abs(v)!=float("inf"):
                        a[name+"_sum"]+=v;a[name+"_n"]+=1
    rows=[]
    for key,a in sorted(acc.items()):
        r={"suite":key[0],**{k:v for k,v in zip(keys,key[1:])},"events":a["n"]}
        for name in metrics:r["mean_"+name]=a[name+"_sum"]/a[name+"_n"] if a[name+"_n"] else ""
        for name in boolean:r["rate_"+name]=a[name+"_true"]/a["n"] if a["n"] else ""
        rows.append(r)
    if rows:
        dst=Path(dst);dst.parent.mkdir(parents=True,exist_ok=True)
        with dst.open("w",newline="") as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n");w.writeheader();w.writerows(rows)
    return len(rows)

def main():
    p=argparse.ArgumentParser();p.add_argument("--spatial-root",required=True);a=p.parse_args();root=Path(a.spatial_root)
    h=aggregate(root/"mem02h_group_counterfactual.csv",root/"mem02h_group_summary.csv",
      ("group_size",),("valid_patches","changed_patch_count","stable_patch_count","stable_members_invalidated_counterfactual","actual_stable_members_refreshed","within_group_observed_joint_change_probability","within_group_independence_expected_joint_probability","within_group_excess_joint_change_probability"),("group_refresh_triggered",))
    i=aggregate(root/"mem02i_refresh_intervals.csv",root/"mem02i_refresh_interval_summary.csv",
      ("interval",),("counterfactual_age","valid_feature_patches","mean_source_relative_cosine_drift","current_fg_patch_count","current_gripper_patch_count","actual_any_layer_refreshed_count","actual_reused_patch_layer_rows","actual_reused_rows_changed_from_previous","mean_per_layer_reuse_position_jaccard","adaptive_schedule_mean_absolute_change","refresh_mask_overlap_iou","source_current_relevance_jaccard","new_relevant_patch_count","missed_new_relevant_patch_count"),("counterfactual_full_refresh",))
    print(f"MEM02H summary groups={h}; MEM02I summary groups={i}")
    if not h or not i:raise RuntimeError("MEM-02H/I raw tables missing or empty")
if __name__=="__main__":main()
