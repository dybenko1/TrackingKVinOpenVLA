"""Build the V3 comparison from the nine new episodes and the published parent."""
import csv
import html
from pathlib import Path
import sys
from statistics import mean
import json

from aggregate_parent import ARMS, aggregate, write

root = Path(sys.argv[1])
historical = Path(sys.argv[2])
if aggregate(root, historical) != 36:
    raise SystemExit("Final comparison requires 27 parent and nine V3 episodes")


def read(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


parent = read(historical / "comparative_summary.csv")
new = [row for row in read(root / "comparative_summary.csv") if row["condition"] == ARMS[3]]
write(root / "comparative_summary.csv", parent + new)
indexed = {(row["condition"], row["metric"]): row for row in parent + new}
episodes = read(root / "scenario_results.csv")
pairs = read(root / "paired_comparisons.csv")
names = ["F0-Original", "V0-Cache", "V2-E3-Gripper", "V3-NonAdaptive"]
metrics = [
    ("paper_prefill_cuda_ms", "Prefill decoder loop (ms)"),
    ("common_decoder_loop_cuda_ms", "Auxiliary layer-loop hook (ms)"),
    ("subsequent_decode_cuda_ms", "Subsequent decoding (ms)"),
    ("policy_latency_ms", "Complete policy call (ms)"),
    ("paper_action_hz", "Paper action frequency (Hz)"),
    ("control_hz", "Control loop frequency (Hz)"),
    ("visual_kv_omitted_fraction", "Visual K/V rows omitted (fraction)"),
    ("hidden_omitted_fraction", "Hidden rows omitted (fraction)"),
    ("prefill_estimated_flops", "Estimated prefill FLOPs"),
    ("kv_projection_rows_computed", "K/V rows computed"),
    ("kv_projection_rows_omitted", "K/V rows omitted"),
    ("active_hidden_rows", "Active hidden rows"),
    ("hidden_rows_omitted", "Omitted hidden rows"),
]
lines = [
    "# V3-NONADAPTIVE-01 — Uniform visual K/V reuse", "",
    "Nine new V3 episodes on LIBERO Spatial. F0, V0 and V2 are historical measurements "
    "from the same scenario matrix at commit `9c4742931c65b8dff8b36e6872745b59d62a757e`.",
    "All means in the table weight scenarios equally. The CSVs include pooled means, "
    "medians, P95, counts and matched-scenario bootstrap intervals.", "",
    "| Metric | " + " | ".join(names) + " |",
    "|---|---:|---:|---:|---:|",
]
success = [sum(r["success"] == "True" for r in episodes if r["condition"] == arm) for arm in ARMS]
lines.append("| Success | " + " | ".join(f"{n}/9" for n in success) + " |")
for metric, label in metrics:
    values = [float(indexed[arm, metric]["equal_scenario_mean"]) for arm in ARMS]
    lines.append(f"| {label} | " + " | ".join(f"{value:,.5g}" for value in values) + " |")
lines.extend(["", "## V3 versus V2", "", "| Metric | Difference (V3 − V2) | Reduction | Speedup | Paired 95% interval |", "|---|---:|---:|---:|---:|"])
for row in pairs:
    if row["control"] != ARMS[2] or not row["metric"].endswith("_ms"):
        continue
    lines.append(f"| {row['metric']} | {float(row['difference']):+.2f} ms | {float(row['latency_reduction_pct']):.2f}% | "
                 f"{float(row['speedup']):.3f}× | [{float(row['difference_ci95_low']):+.2f}, "
                 f"{float(row['difference_ci95_high']):+.2f}] ms |")
outcomes = {(r["condition"], r["task_id"], r["initial_state_id"]): (r["success"], r["policy_decisions"])
            for r in episodes}
lines.extend(["", "| Task/state | F0 | V0 | V2 | V3 |", "|---|---|---|---|---|"])
for task, state in sorted({(r["task_id"], r["initial_state_id"]) for r in episodes}):
    labels = [("Success" if ok == "True" else "Horizon") + f" ({steps})"
              for ok, steps in (outcomes[arm, task, state] for arm in ARMS)]
    lines.append(f"| {task}/{state} | " + " | ".join(labels) + " |")
lines.extend(["", "## Research findings", ""])
for metric, label in (("visual_kv_omitted_fraction", "Visual K/V reuse"),
                      ("hidden_omitted_fraction", "Hidden row reduction")):
    a, b = (float(indexed[arm, metric]["equal_scenario_mean"]) for arm in ARMS[2:])
    lines.append(f"{label} changed from {a:.1%} to {b:.1%} ({(b-a)*100:+.1f} percentage points).")
a, b = (float(indexed[arm, "prefill_estimated_flops"]["equal_scenario_mean"]) for arm in ARMS[2:])
lines.append(f"Estimated prefill matmul work changed from {a/1e12:.3f} to {b/1e12:.3f} TFLOPs ({(b/a-1)*100:+.1f}%).")
f0, v3 = (float(indexed[arm, "policy_latency_ms"]["equal_scenario_mean"]) for arm in (ARMS[0], ARMS[3]))
lines.append(f"V3's complete policy call was {v3-f0:+.2f} ms ({(v3/f0-1)*100:+.2f}%) relative to historical F0.")
lines.append(f"Task success changed from {success[2]}/9 to {success[3]}/9. The scenario table identifies recoveries and regressions.")
layer_rows = []
for arm, source in [(ARMS[2], historical), (ARMS[3], root)]:
    groups = [json.loads(path.read_text())["decisions"]
              for path in sorted((source / "episodes" / arm).glob("*.json"))]
    for layer in range(32):
        def fraction(row):
            return (
                    row["kv_projection_rows_dense_denominator"] / 32 -
                    row["prefill_k_rows"][layer] - row["prefill_v_rows"][layer]) / 512
        layer_rows.append(dict(condition=arm, layer=layer, decisions=sum(map(len, groups)),
                               visual_kv_reuse_fraction=mean(mean(map(fraction,g)) for g in groups),
                               active_hidden_rows=mean(mean(r["prefill_hidden_rows"][layer] for r in g) for g in groups)))
write(root / "per_layer_reuse_summary.csv", layer_rows)
svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="760" height="255" viewBox="0 0 760 255">',
       '<rect width="760" height="255" fill="white"/>',
       '<text x="35" y="25" font-family="sans-serif">Actual visual K/V reuse by layer · equal-scenario mean</text>',
       '<path d="M 60 45 V 210 H 700" fill="none" stroke="#777"/>']
for pct in (0,25,50,75,100):
    y = 210 - 1.65 * pct
    svg.append(f'<text x="18" y="{y+4}" font-family="sans-serif" font-size="11">{pct}%</text>')
for arm,color in [(ARMS[2],"#246b99"),(ARMS[3],"#a14b2b")]:
    points = " ".join(f"{60+20*r['layer']},{210-165*r['visual_kv_reuse_fraction']:.3f}" for r in layer_rows if r["condition"] == arm)
    svg.append(f'<polyline points="{points}" fill="none" stroke="{color}" stroke-width="3"/>')
svg.extend(['<text x="60" y="232" font-family="sans-serif" fill="#246b99">V2 adaptive</text>',
            '<text x="220" y="232" font-family="sans-serif" fill="#a14b2b">V3 uniform</text>', '</svg>'])
(root / "per_layer_reuse.svg").write_text("\n".join(svg))
lines.extend(["", "![Observed visual K/V reuse across 32 decoder layers](per_layer_reuse.svg)", "",
              "The native prefill timer includes V3 layer-zero compaction. The auxiliary hook starts after that compaction, so its interval excludes work included by the native timer. F0 uses FlashAttention 2. V2 and V3 use the same inherited manual attention fallback. "
              "Cross-run differences also include trajectory and resource conditions. V3 checks uniform per-layer row counts after each timed call, so measured control-loop frequency includes that host check. "
              "Nine regression scenarios cannot establish task equivalence or necessity on other tasks."])
for metric,label in [metrics[0], metrics[2], metrics[3]]:
    vals = [float(indexed[arm,metric]["equal_scenario_mean"]) for arm in ARMS]
    scale = 350 / max(vals)
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="700" height="190">',
           '<rect width="700" height="190" fill="white"/>',
           f'<g font-family="sans-serif" fill="#182f42"><text x="12" y="21">{html.escape(label)}</text>']
    for i,(name,val) in enumerate(zip(names,vals)):
        y = 36 + i*35
        svg.extend([f'<text x="12" y="{y+17}">{name}</text>',
                    f'<rect x="183" y="{y}" width="{val*scale:.2f}" height="23" fill="#316889"/>',
                    f'<text x="{191+val*scale:.2f}" y="{y+17}">{val:.2f}</text>'])
    svg.append('</g></svg>')
    name = metric + ".svg"
    (root / name).write_text("\n".join(svg))
    lines.extend(["",f"![{label}]({name})"])
(root / "COMPARATIVE_LATENCY_REPORT.md").write_text("\n".join(lines)+"\n")
