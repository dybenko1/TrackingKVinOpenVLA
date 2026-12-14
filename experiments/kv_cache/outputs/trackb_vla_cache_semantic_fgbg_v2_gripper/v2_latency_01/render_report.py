"""Render the comparative report from actual episode aggregates."""
import csv
import html
from pathlib import Path
import sys

from aggregate_latency import ARMS, aggregate

root = Path(sys.argv[1])
count = aggregate(root)
if count != 27:
    raise SystemExit(f"Only {count}/27 complete episodes; final report withheld")


def read(name):
    with (root / name).open() as stream:
        return list(csv.DictReader(stream))


summary = {(r["condition"], r["metric"]): r for r in read("comparative_summary.csv")}
pairs = read("paired_comparisons.csv")
scenarios = read("scenario_results.csv")
metrics = [
    ("paper_prefill_cuda_ms", "Paper-scope prefill-loop CUDA elapsed (ms)"),
    ("common_decoder_loop_cuda_ms", "Auxiliary hook interval (ms)"),
    ("subsequent_decode_cuda_ms", "Subsequent decoding CUDA span (ms)"),
    ("policy_latency_ms", "Historical policy latency (ms)"),
    ("paper_action_hz", "Paper-defined action frequency (Hz)"),
    ("visual_kv_omitted_fraction", "Visual K/V reuse fraction across all layers"),
    ("hidden_omitted_fraction", "Hidden row reduction fraction"),
    ("control_hz", "Measured control loop frequency (Hz)"),
    ("prefill_estimated_flops", "Estimated prefill FLOPs"),
    ("kv_projection_rows_omitted", "Omitted prefill K/V rows per decision"),
    ("hidden_rows_omitted", "Omitted prefill hidden rows per decision"),
]
lines = [
    "# V2-LATENCY-01 — Comparative closed-loop latency", "",
    "All 27 episodes completed on the fixed LIBERO Spatial regression matrix.",
    "Each displayed latency and compute value weights the nine scenarios equally.",
    "See the CSVs for decision counts, pooled mean, median, P95 and paired scenario uncertainty.",
    "The arms follow their own closed-loop trajectories.", "",
    "| Metric | F0-Original | V0-Cache | V2-E3-Gripper |",
    "|---|---:|---:|---:|",
]
successes = [sum(r["success"] == "True" for r in scenarios if r["condition"] == arm) for arm in ARMS]
lines.append("| Task success | " + " | ".join(f"{x}/9" for x in successes) + " |")
for key, label in metrics:
    values = [summary.get((arm, key)) for arm in ARMS]
    lines.append(f"| {label} | " + " | ".join(
        f"{float(row['equal_scenario_mean']):,.3g}" if row else "Unavailable" for row in values
    ) + " |")
lines.extend(["", "## Relative latency", "",
              "A negative paired difference favors the treatment. Intervals resample the nine scenario pairs.",
              "The reported paper comparison is 51.91 to 31.83 ms (38.7% lower), and 4.23 to 4.59 Hz.",
              "These external numbers are hardware and protocol specific.", "",
              "| Metric | Control | Treatment | Reduction | Speedup | Paired difference in ms (95% interval) |",
              "|---|---|---|---:|---:|---:|"])
for row in pairs:
    if not row["metric"].endswith("_ms"):
        continue
    lines.append("| {metric} | {control} | {treatment} | {latency_reduction_pct:.2f}% | "
                 "{speedup:.3f}× | {difference:.2f} [{difference_ci95_low:.2f}, {difference_ci95_high:.2f}] |"
                 .format(**{**row, **{k: float(row[k]) for k in
                           ("latency_reduction_pct", "speedup", "difference",
                            "difference_ci95_low", "difference_ci95_high")}}))
def paired(control, treatment, metric):
    return next((row for row in pairs if (row["control"], row["treatment"], row["metric"])
                 == (control, treatment, metric)), None)


def finding(row, label):
    if row is None:
        return f"{label} is unavailable."
    diff = float(row["difference"])
    lo, hi = (float(row[f"difference_ci95_{edge}"]) for edge in ("low", "high"))
    return (f"{label} changed by {diff:+.2f} ms "
            f"(scenario-paired 95% interval {lo:+.2f} to {hi:+.2f} ms).")


lines.extend(["", "## Measured effects", "",
              finding(paired(ARMS[1], ARMS[2], "paper_prefill_cuda_ms"),
                      "V2 versus V0 on the native upstream prefill timer"),
              finding(paired(ARMS[1], ARMS[2], "policy_latency_ms"),
                      "V2 versus V0 on the full policy timer"),
              finding(paired(ARMS[0], ARMS[2], "paper_prefill_cuda_ms"),
                      "V2 versus official OpenVLA on the released-code prefill scope"),
              finding(paired(ARMS[0], ARMS[2], "policy_latency_ms"),
                      "V2 versus official OpenVLA on the full policy timer")])
outcomes = {(r["condition"], r["task_id"], r["initial_state_id"]): r["success"] for r in scenarios}
lines.extend(["", "| Task/state | F0 | V0 | V2 |", "|---|---|---|---|"])
for task, state in sorted({(r["task_id"], r["initial_state_id"]) for r in scenarios}):
    values = ["Success" if outcomes[arm, task, state] == "True" else "Horizon" for arm in ARMS]
    lines.append(f"| {task}/{state} | " + " | ".join(values) + " |")
lines.extend(["", "## Interpretation", "",
              "The narrow decoder-loop metric excludes vision, selection, final normalization, vocabulary projection and later action tokens. "
              "Changes in this interval affect only part of the full policy call. The primary comparison uses the native fork event delta for V0 and V2 and the matching logical layer-loop hook interval for F0. The auxiliary hook span on the cache fork additionally includes the synchronization and logging after the native end event. Its difference from the native timer is reported as a sensitivity check and is not attributed to extra model work.",
              "Backend differences between official OpenVLA and the cache fork affect latency attribution. Review the runtime manifests before attributing a cross-backend difference to token pruning alone.",
              "The nine scenarios characterize regressions, and equal success counts cannot establish equivalence. "
              "An OFT transfer would require a fresh timing and closed-loop comparison under its own action head and generation path.",
              "", "[Paper timing verification](PAPER_LATENCY_MEASUREMENT_VERIFICATION.md)", ""])
for metric, title in metrics[:4]:
    values = [float(row["equal_scenario_mean"]) if (row := summary.get((arm, metric))) else None
              for arm in ARMS]
    scale = 315 / max((v for v in values if v is not None), default=1)
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="650" height="170">',
           '<rect width="650" height="170" fill="white"/>',
           f'<g font-family="sans-serif" font-size="15" fill="#18304a"><text x="15" y="22">{html.escape(title)}</text>']
    for i, (arm, value) in enumerate(zip(ARMS, values)):
        y = 40 + 38*i
        svg.append(f'<text x="15" y="{y+17}">{arm}</text>')
        if value is not None:
            width = value * scale
            svg.append(f'<rect x="190" y="{y}" width="{width:.2f}" height="24" fill="#327ca1"/>')
            svg.append(f'<text x="{200+width:.2f}" y="{y+17}">{value:.2f}</text>')
        else:
            svg.append(f'<text x="190" y="{y+17}">Unavailable</text>')
    svg.append("</g></svg>")
    name = metric + ".svg"
    (root / name).write_text("\n".join(svg))
    lines.append(f"![{title}]({name})")
(root / "COMPARATIVE_LATENCY_REPORT.md").write_text("\n".join(lines) + "\n")
