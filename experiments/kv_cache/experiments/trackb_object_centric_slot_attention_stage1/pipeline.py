from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

WORKTREE=Path("/opt/openvla/cache/worktrees/trackb-dense-grounding-v2")
OUT=WORKTREE/"experiments/kv_cache/outputs/trackb_object_centric_slot_attention_stage1"
GIT_DIR=Path("/opt/openvla/cache/worktrees/trackb-talk2dino-siglip/.git/worktrees/trackb-dense-grounding-v2")


def atomic_json(path,obj):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_suffix(path.suffix+".tmp")
    tmp.write_text(json.dumps(obj,indent=2,sort_keys=True,default=str)+"\n");os.replace(tmp,path)


def write_status(state,stage,**extra):
    previous={}
    p=OUT/"RUN_STATUS.json"
    if p.exists():
        try:previous=json.loads(p.read_text())
        except Exception:pass
    for stale in ("current_shard", "bytes_current_shard", "bytes_total_current_shard"):
        previous.pop(stale, None)
    previous.update({"state":state,"stage":stage,"updated_unix":time.time(),**extra,
                     "berkeley_tfds":"paused; not used"})
    atomic_json(p,previous)


def acquire_lock():
    OUT.mkdir(parents=True,exist_ok=True);lock=OUT/"pipeline.pid"
    if lock.exists():
        try:
            pid=int(lock.read_text().strip())
            os.kill(pid,0)
            proc_stat = Path(f"/proc/{pid}/stat")
            state = proc_stat.read_text().split(") ", 1)[1][0] if proc_stat.exists() else "?"
            if state == "Z":
                # A SIGTERM'd predecessor can remain as a zombie under the
                # container init. It cannot own GPU work or the experiment.
                lock.unlink(missing_ok=True)
            else:
                raise RuntimeError(f"Pipeline already running as pid {pid}; inspect RUN_STATUS.json and pipeline.log")
        except ProcessLookupError:lock.unlink(missing_ok=True)
        except ValueError:lock.unlink(missing_ok=True)
    lock.write_text(str(os.getpid())+"\n")
    return lock


def preflight():
    import torch
    if not torch.cuda.is_available():raise RuntimeError("NVIDIA CUDA is unavailable in the existing container")
    if torch.cuda.get_device_name(0)!="Orin":raise RuntimeError(f"Unexpected CUDA device {torch.cuda.get_device_name(0)}")
    if not (WORKTREE/"experiments/kv_cache/experiments/trackb_object_centric_slot_attention_stage1/config.json").exists():raise FileNotFoundError("Stage 1 configuration missing")
    git_prefix=["git",f"--git-dir={GIT_DIR}",f"--work-tree={WORKTREE}"]
    branch=subprocess.check_output(git_prefix+["branch","--show-current"],text=True).strip()
    head=subprocess.check_output(git_prefix+["rev-parse","HEAD"],text=True).strip()
    if branch!="thesis/trackb-dense-grounding-v2":raise RuntimeError(f"Wrong isolated branch {branch}")
    # Never stop or alter other GPU processes; a caller can restart after the resource gate clears.
    mem_free,mem_total=torch.cuda.mem_get_info(0)
    return {"host_container":"trackb-v1-coco-object-20261126","branch":branch,"source_commit":head,
        "cuda_device":torch.cuda.get_device_name(0),"cuda_memory_total_bytes":int(mem_total),"cuda_memory_free_bytes":int(mem_free),
        "persistent_disk_free_bytes":__import__("shutil").disk_usage("/opt/openvla").free,
        "model_revision_source":"existing cached OpenVLA snapshot resolved by the validated E2 loader"}


def run():
    lock=acquire_lock()
    try:
        info=preflight();os.environ["SLOT_STAGE1_SOURCE_COMMIT"]=info["source_commit"]
        write_status("running","preflight",preflight=info,source_commit=info["source_commit"],resume_command="bash /opt/openvla/cache/worktrees/trackb-dense-grounding-v2/experiments/kv_cache/experiments/trackb_object_centric_slot_attention_stage1/pipeline.sh")
        sys.path.insert(0,str(WORKTREE));sys.path.insert(0,"/opt/openvla")
        import experiments.kv_cache
        experiments.kv_cache.__path__.append(str(WORKTREE/"experiments/kv_cache"))
        import experiments.kv_cache.experiments
        experiments.kv_cache.experiments.__path__.append(str(WORKTREE/"experiments/kv_cache/experiments"))
        write_status("running","pre_extraction_smoke",preflight=info)
        from experiments.kv_cache.experiments.trackb_object_centric_slot_attention_stage1.smoke_preflight import run as smoke_preflight
        smoke_preflight()
        write_status("running","dataset_preparation",preflight=info)
        # NVIDIA BridgeData v3 camera-0 samples are prepared by the host-side
        # AV1 decoder before this worker starts. Never re-enter the paused
        # Berkeley TFDS downloader from this training pipeline.
        from experiments.kv_cache.experiments.trackb_object_centric_slot_attention_stage1.prepare_data_nvidia import prepare
        prepare()
        write_status("running","native_feature_extraction",preflight=info)
        from experiments.kv_cache.experiments.trackb_object_centric_slot_attention_stage1.extract_features import extract_all
        extract_all()
        write_status("running","bounded_training_smoke_and_full_training",preflight=info)
        from experiments.kv_cache.experiments.trackb_object_centric_slot_attention_stage1.train import train
        train(resume=True)
        write_status("running","heldout_object_discovery_evaluation",preflight=info)
        from experiments.kv_cache.experiments.trackb_object_centric_slot_attention_stage1.evaluate import run as evaluate
        evaluate()
        write_status("running","policy_path_parity_validation",preflight=info)
        from experiments.kv_cache.experiments.trackb_object_centric_slot_attention_stage1.policy_parity import run as policy_parity
        policy_parity()
        write_status("running","report_generation",preflight=info)
        from experiments.kv_cache.experiments.trackb_object_centric_slot_attention_stage1.report import make_report
        make_report()
        write_status("complete_pending_publication","completed_waiting_for_host_publish",preflight=info,
                     resume_command=None,publication="Awaiting host-side Git publication supervisor")
        print("[PIPELINE_COMPLETE_PENDING_PUBLICATION]",json.dumps(info),flush=True)
    except Exception as e:
        write_status("failed", "exception",error=f"{type(e).__name__}: {e}",resume_command="bash /opt/openvla/cache/worktrees/trackb-dense-grounding-v2/experiments/kv_cache/experiments/trackb_object_centric_slot_attention_stage1/pipeline.sh")
        raise
    finally:
        lock.unlink(missing_ok=True)


if __name__=="__main__":run()
