#!/usr/bin/env bash
set -euo pipefail
data=$(cd "$(dirname "$0")" && pwd)
for ((poll=0; poll<2880; poll++)); do
    if python3 -c 'import json,sys; s=json.load(open(sys.argv[1])); sys.exit(not (s["state"]=="complete" and s["completed_episodes"]==27))' "$data/RUN_STATUS.json"; then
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
