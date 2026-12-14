"""Sample host Jetson resources outside the timed policy process."""
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import time

ROOT = Path(__file__).resolve().parent
GPU = Path("/sys/class/devfreq/17000000.gpu")
THERMAL = Path("/sys/class/thermal")


def read(path):
    try:
        return path.read_text().strip()
    except (OSError, TypeError, UnicodeError):
        return None


while True:
    status = json.loads((ROOT / "RUN_STATUS.json").read_text())
    temperatures = {}
    for zone in THERMAL.glob("thermal_zone*"):
        label = read(zone / "type")
        if label:
            temperatures[label] = read(zone / "temp")
    ps = subprocess.run(["ps", "-eo", "user:22,pid,comm"], capture_output=True, text=True, check=True)
    known_compute = ("python", "jupyter", "tegrastats", "torchrun", "trtexec", "cuda")
    result = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "state": status["state"], "arm": status.get("arm"), "scenarios": status.get("scenarios"),
        "gpu_freq_sysfs_hz": read(GPU / "cur_freq"),
        "gpu_load_sysfs_raw": read(GPU / "device/load"),
        "temperatures_sysfs_millideg_c": temperatures,
        "memory": {line.split(":")[0]: line.split(":")[1].strip()
                   for line in Path("/proc/meminfo").read_text().splitlines()
                   if line.startswith(("MemAvailable:", "SwapFree:", "MemTotal:"))},
        "visible_compute_process_names": [line.strip() for line in ps.stdout.splitlines()[1:]
                                          if line.split()[-1].lower().startswith(known_compute)],
    }
    with (ROOT / "telemetry.jsonl").open("a") as out:
        out.write(json.dumps(result) + "\n")
    if status["state"] in ("complete", "blocked"):
        break
    time.sleep(30)
