#!/usr/bin/env python3
"""Append the BG-streak follow-up to the existing E3-vs-E2 report."""
import csv, json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[4]
PARENT=ROOT/"experiments/kv_cache/outputs/trackb_e3_global_hybrid_r5"
NEW=PARENT/"bg_streak5"

def main():
    summary=json.loads((NEW/"summary.json").read_text())
    prior=json.loads((PARENT/"summary.json").read_text())
    e3=prior["arms"]["e3_global_r5"]; fresh=prior["arms"]["fresh"]; e2=prior["arms"]["e2_r5"]
    old={(int(x["task_id"]),int(x["state_id"])):x for x in prior["all_scenario_pairs"]}
    new={(int(x["task_id"]),int(x["state_id"])):x for x in summary["scenario_results"]}
    rows=[]
    for key in sorted(new):
        n=new[key]; o=old[key]
        rows.append({"task_id":key[0],"state_id":key[1],
            "bg_streak5_success":int(n["success"]),"bg_streak5_steps":n["steps"],
            "bg_streak5_reuse_coverage":n["reuse_coverage_all_decisions"],
            "e3_r5_success":o["e3_global_r5_success"],"e3_r5_steps":o["e3_global_r5_steps"],
            "e2_r5_success":o["e2_r5_success"],"e2_r5_steps":o["e2_r5_steps"],
            "fresh_success":o["fresh_success"],"fresh_steps":o["fresh_steps"]})
    with (NEW/"paired_comparison.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n"); w.writeheader(); w.writerows(rows)
    comparison={"status":"complete", "new_configuration":summary,
        "previous_e3_global_r5":{"successes":e3["successes"],"episodes":e3["episodes"],
            "mean_steps":e3["mean_steps"],"reuse_coverage_all_decisions":e3["reuse_coverage_all_decisions"],
            "mean_latency_ms":e3["latency_ms"]["mean"]},
        "previous_e2_r5":{"successes":e2["successes"],"episodes":e2["episodes"],
            "mean_steps":e2["mean_steps"],"reuse_coverage_all_decisions":e2["reuse_coverage_all_decisions"],
            "mean_latency_ms":e2["latency_ms"]["mean"]},
        "previous_fresh":{"successes":fresh["successes"],"episodes":fresh["episodes"],
            "mean_steps":fresh["mean_steps"],"reuse_coverage_all_decisions":fresh["reuse_coverage_all_decisions"],
            "mean_latency_ms":fresh["latency_ms"]["mean"]},
        "paired_cells":rows,
        "limitations":"Same nine regression task/state cells, but each closed-loop arm follows its own actions and diverges after the initial state. Not an independent holdout or a controlled same-trajectory causal comparison."}
    (NEW/"comparison_summary.json").write_text(json.dumps(comparison,indent=2,sort_keys=True)+"\n")
    def pct(x): return f"{100*x:.1f}%"
    table=("| Configuration | Success | Mean steps | Reuse coverage (all decisions) | K rows skipped | V rows skipped | Mean latency (ms) |\n"
           "|---|---:|---:|---:|---:|---:|---:|\n"
           f"| Fresh (previous run) | {fresh['successes']}/9 | {fresh['mean_steps']:.1f} | {pct(fresh['reuse_coverage_all_decisions'])} | 0 | 0 | {fresh['latency_ms']['mean']:.2f} |\n"
           f"| E2 R5 (previous run) | {e2['successes']}/9 | {e2['mean_steps']:.1f} | {pct(e2['reuse_coverage_all_decisions'])} | {e2['actual_k_projection_rows_skipped']:,} | {e2['actual_v_projection_rows_skipped']:,} | {e2['latency_ms']['mean']:.2f} |\n"
           f"| E3 Global R5 (previous run) | {e3['successes']}/9 | {e3['mean_steps']:.1f} | {pct(e3['reuse_coverage_all_decisions'])} | {e3['actual_k_projection_rows_skipped']:,} | {e3['actual_v_projection_rows_skipped']:,} | {e3['latency_ms']['mean']:.2f} |\n"
           f"| E3 Global BG-streak-5 (new run) | {summary['successes']}/9 | {summary['mean_steps']:.1f} | {pct(summary['actual_reuse_coverage_all_decisions'])} | {summary['actual_k_projection_rows_skipped']:,} | {summary['actual_v_projection_rows_skipped']:,} | {summary['mean_policy_latency_ms']:.2f} |\n")
    per=("| Task/state | BG-streak-5 | E3 R5 | E2 R5 | Fresh |\n|---|---:|---:|---:|---:|\n")
    for r in rows:
        per+=f"| {r['task_id']}/{r['state_id']} | {'success' if r['bg_streak5_success'] else 'fail'} ({r['bg_streak5_steps']}) | {'success' if r['e3_r5_success'] else 'fail'} ({r['e3_r5_steps']}) | {'success' if r['e2_r5_success'] else 'fail'} ({r['e2_r5_steps']}) | {'success' if r['fresh_success'] else 'fail'} ({r['fresh_steps']}) |\n"
    section=("\n\n---\n\n## Addendum — E3 Global rolling cache with five-step background streak refresh\n\n"
      "This is an additional configuration; the original four-arm results above are retained unchanged. The run uses the same E3 epoch-26 block/MLP, CLIP prompt setup, threshold 0.409, OpenVLA revision, seed 7, 220-step horizon, and nine task/state cells. It begins with one independent full refresh. Thereafter it refreshes current semantic foreground every decision and refreshes a background token on its fifth consecutive BG classification since that token's latest recomputation; the streak resets for a refreshed token. Remaining K/V rows use rolling latest-computed provenance. The 10% task-relevance protection is retained, ranked from the previous decision's layer-15 scores computed from assembled Q/K; current attention scores affect only the next decision. This carries task relevance forward without an R5 full refresh, but is a temporal-attention difference from R5 and is disclosed as such.\n\n"
      "### Results\n\n"+table+"\nThe refresh rule produced **"+str(summary["refresh_decisions"])+" full refresh decisions** (one initial full refresh per episode) and **"+str(summary["policy_decisions"])+" policy decisions**. Per-token background streak refreshes averaged **"+f"{summary['mean_bg_streak_refreshes_per_decision']:.2f}"+" tokens/decision**. K/V row omissions are projection work avoided, not proof of end-to-end speedup.\n\n"
      "### Per-cell comparison (scenario-paired, not same trajectories)\n\n"+per+"\n"
      "### Interpretation and limitations\n\n"
      "The comparison reuses the established nine-cell regression benchmark and is not a blind holdout. Arms share task, initial state and seed, but their actions cause post-initial trajectories to diverge. Interpret success and step differences as scenario-level comparisons, not matched-frame causal effects. Timing also includes this implementation's rolling and attention work; compare only with caution. Full per-decision metrics and configuration are in `bg_streak5/`. No training or checkpoint changes were made.\n\n"
      "Configuration, smoke validation, per-scenario metrics, paired table, summary and durable run status are stored in `bg_streak5/`.\n")
    report=PARENT/"EXPERIMENT_REPORT.md"
    text=report.read_text()
    marker="## Addendum — E3 Global rolling cache with five-step background streak refresh"
    if marker not in text: report.write_text(text.rstrip()+section+"\n")
    readme=PARENT/"README.md"
    if readme.exists():
        rt=readme.read_text(); link="[E3 BG-streak-5 addendum](bg_streak5/ADDENDUM.md)"
        if link not in rt: readme.write_text(rt.rstrip()+"\n\n## Additional configuration\n\n"+link+"\n")
    (NEW/"ADDENDUM.md").write_text("# E3 Global BG-streak-5 Results\n\nThis addendum is also appended to the parent `EXPERIMENT_REPORT.md`.\n\n"+table+"\nSee `per_scenario_metrics.csv`, `paired_comparison.csv`, `summary.json`, and `RUN_STATUS.json` for full results.\n")
    print(json.dumps({"status":"append_complete","successes":summary["successes"],
        "scenarios":summary["scenario_count"],"reuse_coverage":summary["actual_reuse_coverage_all_decisions"],
        "appendix":str(report)},indent=2))

if __name__=="__main__": main()
