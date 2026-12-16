#!/usr/bin/env bash
set -euo pipefail
data=$(cd "$(dirname "$0")" && pwd)
repo=$(git -C "$data" rev-parse --show-toplevel)
branch=thesis/trackb-vla-cache-semantic-fgbg
remote=git@github.com:dybenko1/TrackingKVinOpenVLA.git
p=experiments/kv_cache/outputs/trackb_vla_cache_semantic_fgbg_v3_nonadaptive
python3 "$data/report_v3.py" "$data" "$data/../v2_latency_01"
checkout=$(mktemp -d /tmp/v2-latency-publication.XXXXXX)
git -C "$checkout" init -q
export GIT_SSH_COMMAND='ssh -o BatchMode=yes -o ConnectTimeout=15'
git -C "$checkout" fetch --depth 1 "$remote" "refs/heads/$branch"
git -C "$checkout" read-tree FETCH_HEAD
git -C "$checkout" update-ref HEAD FETCH_HEAD
mkdir -p "$checkout/$p"
for file in "$data"/*.md "$data"/*.json "$data"/*.csv "$data"/*.svg "$data"/*.py "$data"/*.sh; do
    [ -f "$file" ] || continue
    cp "$file" "$checkout/$p/"
done
for dir in validation runtime; do
    if [ -d "$data/$dir" ]; then
        mkdir -p "$checkout/$p/$dir"
        for file in "$data/$dir/"*.json; do
            [ -f "$file" ] && cp "$file" "$checkout/$p/$dir/"
        done
    fi
done
for log in RUN_HISTORY.jsonl telemetry.jsonl; do
    if [ -f "$data/$log" ]; then
        cp "$data/$log" "$checkout/$p/"
    fi
done
git -C "$checkout" add -f "$p/"
git -C "$checkout" diff --cached --check
git -C "$checkout" -c user.name="$(git -C "$repo" log -1 --format=%an)" \
    -c user.email="$(git -C "$repo" log -1 --format=%ae)" commit -m "Report V3 uniform visual KV reuse ablation"
commit=$(git -C "$checkout" rev-parse HEAD)
git -C "$checkout" push "$remote" "HEAD:refs/heads/$branch"
actual=$(git ls-remote --exit-code "$remote" "refs/heads/$branch" | cut -f1)
test "$actual" = "$commit"
printf '%s\n' "$commit" > "$data/PUBLISHED_COMMIT"
