#!/usr/bin/env bash
set -euo pipefail
data=$(cd "$(dirname "$0")" && pwd)
for ((poll=0; poll<2880; poll++)); do
    if python3 -c 'import json,sys; from pathlib import Path; p=Path(sys.argv[1]); s=json.loads(p.read_text()) if p.exists() else {}; sys.exit(not (s.get("state")=="complete" and s.get("completed_episodes")==9))' "$data/RUN_STATUS.json"; then
        for delay in 0 15 45; do
            sleep "$delay"
            if bash "$data/publish_completed.sh"; then
                exit 0
            fi
        done
        exit 1
    fi
    sleep 30
done
exit 2
