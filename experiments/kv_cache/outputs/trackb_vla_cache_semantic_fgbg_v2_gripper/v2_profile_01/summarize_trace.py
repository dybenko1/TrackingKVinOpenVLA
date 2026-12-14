"""Summarize inclusive host spans and correlated CUDA work without adding them."""
from bisect import bisect_left
from collections import defaultdict
import csv
import json
from pathlib import Path
import re
import sys

root = Path(sys.argv[1])
events = json.loads((root / "trace.json").read_text())["traceEvents"]
shapes = dict(json.loads((root / "shapes.json").read_text()))
spans = [event for event in events if event.get("ph") == "X" and "dur" in event]
launch_ids = {}
for event in spans:
    if event.get("cat") in {"cuda_runtime", "cuda_driver"}:
        args = event.get("args", {})
        if "correlation" in args:
            launch_ids[args["correlation"]] = event
gpu_work = []
for event in spans:
    if event.get("cat") in {"kernel", "gpu_memcpy", "gpu_memset"}:
        launch = launch_ids.get(event.get("args", {}).get("correlation"))
        if launch is not None:
            gpu_work.append((launch, event))


by_thread = defaultdict(list)
for launch, item in gpu_work:
    by_thread[launch["tid"]].append((launch["ts"], item["dur"]))
indexes = {}
for thread, work in by_thread.items():
    times, cumulative = [], [0]
    for timestamp, duration in sorted(work):
        times.append(timestamp)
        cumulative.append(cumulative[-1] + duration)
    indexes[thread] = times, cumulative


def measures(event):
    start = event["ts"]
    end = start + event["dur"]
    times, cumulative = indexes.get(event["tid"], ([], [0]))
    gpu = cumulative[bisect_left(times, end)] - cumulative[bisect_left(times, start)]
    return event["dur"] / 1000, (gpu / 1000 if gpu_work else None)


def write(name, rows):
    if not rows:
        return
    with (root / name).open("w") as stream:
        writer = csv.DictWriter(stream, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


pipeline = []
operators = []
layer_spans = defaultdict(list)
layers = {}
for event in spans:
    name = event.get("name", "")
    if name.startswith("v2/") and event.get("cat") == "user_annotation":
        cpu_ms, gpu_ms = measures(event)
        row = dict(scope=name, cpu_inclusive_ms=cpu_ms, cuda_work_ms=gpu_ms,
                   input_shape=json.dumps(shapes.get(name)))
        pipeline.append(row)
        match = re.fullmatch(r"v2/(\d+)/language_model.model.layers.(\d+)(?:\.(.*))?", name)
        if not match:
            continue
        phase, layer, operation = match.groups()
        key = (int(phase), int(layer))
        result = layers.setdefault(key, {"forward": key[0], "layer": key[1]})
        if operation is None:
            layer_spans[event["tid"]].append((event["ts"], event["ts"] + event["dur"], key))
        operation = operation or "full"
        result[operation + "_cpu_ms"] = cpu_ms
        result[operation + "_cuda_work_ms"] = gpu_ms
        result[operation + "_input_shape"] = row["input_shape"]
for thread in layer_spans:
    layer_spans[thread].sort()
starts = {thread: [span[0] for span in scopes] for thread, scopes in layer_spans.items()}
for event in spans:
    category = event.get("cat")
    if category not in {"cpu_op", "cuda_runtime", "cuda_driver", "kernel", "gpu_memcpy", "gpu_memset"}:
        continue
    origin = event
    if category in {"kernel", "gpu_memcpy", "gpu_memset"}:
        origin = launch_ids.get(event.get("args", {}).get("correlation"), event)
    thread = origin["tid"]
    index = bisect_left(starts.get(thread, []), origin["ts"]) - 1
    phase, layer = None, None
    if index >= 0:
        _, end, key = layer_spans[thread][index]
        if origin["ts"] < end:
            phase, layer = key
    operators.append(dict(forward=phase, layer=layer, name=event.get("name"),
                          category=category, start_us=event["ts"],
                          duration_us=event["dur"], thread=event["tid"]))
for (phase, _), row in layers.items():
    if phase == 1:
        for projection in ("q", "k", "v"):
            shape = row.get(f"self_attn.{projection}_proj_input_shape")
            if shape and shape != "null":
                rows = json.loads(shape)[-2]
                row[f"{projection}_rows"] = rows
                row[f"{projection}_rows_omitted_vs_292"] = 292 - rows
if layers:
    columns = list(dict.fromkeys(key for row in layers.values() for key in row))
    layer_rows = [{key: row.get(key) for key in columns} for row in layers.values()]
    write("transformer_layer_breakdown.csv", layer_rows)
write("pipeline_latency_breakdown.csv", pipeline)
write("transformer_operator_breakdown.csv", operators)
timing = json.loads((root / "timing.json").read_text())
write("selector_latency_breakdown.csv", [
    dict(component=key, baseline_host_inclusive_ms=value)
    for key, value in timing["selector_ms"].items()
])
