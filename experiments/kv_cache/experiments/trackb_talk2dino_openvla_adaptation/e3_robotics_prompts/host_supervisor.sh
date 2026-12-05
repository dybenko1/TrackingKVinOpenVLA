#!/usr/bin/env bash
set -Eeuo pipefail
WT=/home/oscar/projects/TrackingKVinOpenVLA/openvla/cache/worktrees/trackb-dense-grounding-v2
PKG="$WT/experiments/kv_cache/experiments/trackb_talk2dino_openvla_adaptation/e3_robotics_prompts"
OUT="$WT/experiments/kv_cache/outputs/trackb_talk2dino_openvla_e3_robotics_prompts"
COUT=/opt/openvla/cache/worktrees/trackb-dense-grounding-v2/experiments/kv_cache/outputs/trackb_talk2dino_openvla_e3_robotics_prompts
LOG=/tmp/trackb_e3_robotics_prompts_host_supervisor.log
exec >>"$LOG" 2>&1
echo "[$(date -Is)] supervisor pid=$$ starting"
echo $$ >/tmp/trackb_e3_robotics_prompts_host_supervisor.pid
starts=0;publishes=0
start_worker(){
 docker exec -d trackb-v1-coco-object-20261126 bash -lc 'cd /opt/openvla/cache/worktrees/trackb-dense-grounding-v2; mkdir -p experiments/kv_cache/outputs/trackb_talk2dino_openvla_e3_robotics_prompts/logs; nohup bash experiments/kv_cache/experiments/trackb_talk2dino_openvla_adaptation/e3_robotics_prompts/run_pipeline.sh >/dev/null 2>&1 </dev/null & echo $! > experiments/kv_cache/outputs/trackb_talk2dino_openvla_e3_robotics_prompts/pipeline_wrapper.pid'
}
worker_running(){
 local p; p="$(docker exec trackb-v1-coco-object-20261126 cat "$COUT/pipeline_wrapper.pid" 2>/dev/null || true)"; [[ "$p" =~ ^[0-9]+$ ]] || return 1
 docker exec trackb-v1-coco-object-20261126 bash -lc 'p="$1"; test -r "/proc/$p/cmdline" && tr "\\0" " " < "/proc/$p/cmdline" | grep -Eq "run_pipeline.sh|run_training.py|prepare_text_cache.py|run_evaluation.py"' _ "$p"
}
if ! worker_running; then start_worker; fi
while true; do
 state="$(python3 - "$OUT/RUN_STATUS.json" <<'PY'
import json,sys
try: print(json.load(open(sys.argv[1])).get('state',''))
except Exception: print('')
PY
)"
 case "$state" in
  complete_pending_publication)
   if ((publishes>=10)); then echo "publication retries exhausted"; exit 1; fi
   publishes=$((publishes+1)); sleep 5
   if python3 "$PKG/publish.py"; then echo "publication verified"; exit 0; fi
   echo "publish attempt $publishes failed; retrying in 5 minutes"; sleep 300;;
  failed)
   if worker_running; then sleep 30
   elif ((starts<20)); then starts=$((starts+1)); echo "restart $starts after 60s"; sleep 60; start_worker; sleep 30
   else echo "restart limit reached; inspect worker log/status"; exit 1; fi;;
  complete|published) exit 0;;
  *) sleep 30;;
 esac
done
