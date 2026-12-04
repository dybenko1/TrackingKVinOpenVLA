#!/usr/bin/env python3
"""Wait for bounded interventions, then generate and validate compact outputs."""
import csv, json, subprocess, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
OUT = ROOT / "experiments/kv_cache/outputs/trackb_e3_global_hybrid_r5/failure_diagnosis"
SRC = ROOT / "experiments/kv_cache/experiments/e3_global_hybrid_r5"
STATUS = OUT / "finalization_status.json"
LOG = OUT / "logs/finalization.log"


def save(stage, status, details=None):
    tmp = STATUS.with_suffix(".json.tmp")
    tmp.write_text(json.dumps({"stage": stage, "status": status, "details": details or {},
                               "updated_unix": time.time()}, indent=2) + "\n")
    tmp.replace(STATUS)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "logs").mkdir(parents=True, exist_ok=True)
    save("wait", "running")
    stage_status = OUT / "remaining_diagnostics_status.json"
    while True:
        try:
            state = json.loads(stage_status.read_text()).get("status")
        except Exception:
            state = None
        if state in ("complete", "failed"):
            break
        time.sleep(15)
    results = {}
    with LOG.open("a", buffering=1) as log:
        for name, script in (("summary", "summarize_failure_diagnosis.py"),
                             ("plots", "plot_failure_diagnosis.py")):
            save(name, "running", {"intervention_status": state})
            log.write(f"\n[{time.strftime('%FT%TZ', time.gmtime())}] START {name}\n")
            r = subprocess.run([sys.executable, "-u", str(SRC / script)], cwd=ROOT,
                               stdout=log, stderr=subprocess.STDOUT)
            results[name] = r.returncode
            log.write(f"[{time.strftime('%FT%TZ', time.gmtime())}] END {name} exit={r.returncode}\n")
            if r.returncode:
                save(name, "failed", {"exit_code": r.returncode})
                sys.exit(r.returncode)
    report = OUT / "DIAGNOSTIC_REPORT.md"
    required = [OUT / "RUN_STATUS.json", OUT / "diagnostic_configuration.json",
                OUT / "run_fingerprints.json", OUT / "hypothesis_evidence_summary.json",
                OUT / "diagnostic_data_gaps.csv", OUT / "query_intervention_metrics.csv",
                OUT / "attention_intervention_metrics.csv", OUT / "attention_qk_counterfactual_metrics.csv",
                OUT / "action_divergence_metrics.csv", OUT / "layerwise_kv_error_metrics.csv",
                OUT / "visual_gallery/README.md"]
    missing = [str(p.relative_to(OUT)) for p in required if not p.is_file()]
    if not report.is_file() or not (OUT / "README.md").is_file():
        missing.extend(x for x in ("DIAGNOSTIC_REPORT.md", "README.md") if not (OUT / x).is_file())
    figure_count = len(list((OUT / "figures").glob("*.png"))) if (OUT / "figures").exists() else 0
    gallery_count = len(list((OUT / "visual_gallery").glob("*.png")))
    run = json.loads((OUT / "RUN_STATUS.json").read_text())
    run.update({"status": "PARTIAL_DIAGNOSTIC", "publication_state": "not_published",
                "bounded_attention_interventions": json.loads((OUT / "attention_interventions_status.json").read_text()),
                "recorded_action_replay": json.loads((OUT / "replay_determinism_validation.json").read_text()).get("counts"),
                "generated_figures": figure_count, "gallery_panels": gallery_count,
                "missing_expected_compact_artifacts": missing,
                "remaining_required_causal_stages": [
                    "common-observation sequential policy replay and teacher-forced logits",
                    "query and role-targeted action interventions versus matched random/high-attention controls",
                    "B1/B3/B4, layer-restricted and multi-generation source-context tests",
                    "exact attention protection-set overlap and sequential Fresh-attention feedback",
                    "clustered uncertainty estimates and complete requested figure suite",
                    "parent report addendum and verified GitHub publication"],
                "updated_unix": time.time()})
    tmp = (OUT / "RUN_STATUS.json.tmp")
    tmp.write_text(json.dumps(run, indent=2, sort_keys=True) + "\n")
    tmp.replace(OUT / "RUN_STATUS.json")
    save("report_generation_and_validation", "complete" if not missing else "partial",
         {"intervention_status": state, "summary_exit": results.get("summary"),
          "plot_exit": results.get("plots"), "figures": figure_count,
          "gallery_panels": gallery_count, "missing": missing})
    print(json.dumps({"status": "complete" if not missing else "partial", "figures": figure_count,
                      "gallery_panels": gallery_count, "missing": missing}, indent=2))


if __name__ == "__main__":
    main()
