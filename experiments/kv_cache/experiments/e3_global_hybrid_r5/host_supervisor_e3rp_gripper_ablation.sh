#!/usr/bin/env bash
set -Eeuo pipefail

# Host-side supervisor: keeps the Docker worker alive across SSH disconnects,
# restarts only resumable episode-boundary failures, then publishes compact results.
WT=/home/oscar/projects/TrackingKVinOpenVLA/openvla/cache/worktrees/trackb-dense-grounding-v2
SRC="$WT/experiments/kv_cache/experiments/e3_global_hybrid_r5"
OUT="$WT/experiments/kv_cache/outputs/trackb_e3_global_hybrid_r5/bg_streak5/e3_rp_gripper_ablation"
CONTAINER=trackb-v1-coco-object-20261126
CROOT=/opt/openvla/cache/worktrees/trackb-dense-grounding-v2
COUT="$CROOT/experiments/kv_cache/outputs/trackb_e3_global_hybrid_r5/bg_streak5/e3_rp_gripper_ablation"
PIPE="$CROOT/experiments/kv_cache/experiments/e3_global_hybrid_r5/run_e3rp_gripper_ablation_pipeline.sh"
RUNDIR=/tmp/e3rp_gripper_ablation_host
mkdir -p "$RUNDIR"
exec 8>"$RUNDIR/.host_supervisor.lock"
flock -n 8 || { echo "host supervisor already active"; exit 73; }
exec >>"$RUNDIR/host_supervisor.log" 2>&1
echo "[$(date -Is)] supervisor started pid=$$ container=$CONTAINER"

docker inspect "$CONTAINER" >/dev/null
if [[ "$(docker inspect -f '{{.State.Running}}' "$CONTAINER")" != true ]]; then
  echo "[$(date -Is)] container stopped; starting existing container"
  docker start "$CONTAINER" >/dev/null
fi

launch_worker() {
  echo "[$(date -Is)] launching resumable container worker"
  docker exec -u 0 "$CONTAINER" mkdir -p "$COUT/logs"
  docker exec -d "$CONTAINER" bash -lc "cd '$CROOT' && nohup bash '$PIPE' >> '$COUT/logs/container_worker.log' 2>&1 </dev/null"
}

attempts=0
while :; do
  if [[ "$(docker inspect -f '{{.State.Running}}' "$CONTAINER" 2>/dev/null || true)" != true ]]; then
    echo "[$(date -Is)] container stopped unexpectedly; restarting existing container"
    docker start "$CONTAINER" >/dev/null || { sleep 30; continue; }
  fi
  state=$(docker exec -i "$CONTAINER" python - "$COUT/RUN_STATUS.json" <<'PY' 2>/dev/null || true
import json,sys
try:
 d=json.load(open(sys.argv[1]));print(d.get('status','missing')+' '+d.get('stage','unknown'))
except Exception: print('missing unknown')
PY
  )
  echo "[$(date -Is)] observed status: ${state:-unavailable}"
  case "$state" in
    "pending publication"|"publication pending"|"complete_pending_publication "*)
        echo "[$(date -Is)] experiment complete; starting publication retries"
        docker exec -u 0 "$CONTAINER" chmod a+rw "$COUT/RUN_STATUS.json"
        pub=0
        while (( pub < 48 )); do
          pub=$((pub+1))
          if bash "$SRC/publish_e3rp_gripper_ablation.sh" >>"$RUNDIR/publication.log" 2>&1; then
            echo "[$(date -Is)] publication verified"
            exit 0
          fi
          echo "[$(date -Is)] publication attempt $pub failed; retry in 300s"
          sleep 300
        done
        echo "[$(date -Is)] publication retry budget exhausted; results remain local"
        exit 5
      ;;
    "smoke_passed "*|"missing "*|"failed "*)
      if [[ "$state" == "failed "* || "$state" == "missing "* || "$state" == "smoke_passed "* ]]; then
        if (( attempts >= 5 )); then
          echo "[$(date -Is)] resumable restart budget exhausted"
          exit 6
        fi
        attempts=$((attempts+1)); sleep 20; launch_worker
      fi
      ;;
    "running "*)
      if ! docker exec "$CONTAINER" pgrep -af '[r]un_e3rp_gripper_ablation_pipeline|[r]un_e3rp_gripper_ablation.py' >/dev/null 2>&1; then
        if (( attempts >= 5 )); then echo "[$(date -Is)] worker process missing; restart budget exhausted"; exit 6; fi
        attempts=$((attempts+1)); echo "[$(date -Is)] status says running but process is absent; resumable restart $attempts"; launch_worker
      fi
      ;;
    "published "*)
      echo "[$(date -Is)] already published and remote verified"
      exit 0
      ;;
    *)
      echo "[$(date -Is)] unrecognized or transient state; will inspect again"
      ;;
  esac
  sleep 30
done
