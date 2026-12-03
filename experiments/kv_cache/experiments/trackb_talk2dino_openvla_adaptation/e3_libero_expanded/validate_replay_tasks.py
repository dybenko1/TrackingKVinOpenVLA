#!/usr/bin/env python3
"""CPU/EGL preflight for official observation[t] -> simulator state[t+1] replay."""
import glob, hashlib, json, sys, time
from pathlib import Path

import h5py
import numpy as np
from PIL import Image

SRC = Path(__file__).resolve().parent
ROOT = SRC.parents[4]
CACHE = Path('/opt/openvla/cache/datasets/trackb_talk2dino_openvla_e3_libero_expanded')
OUT = ROOT / 'experiments/kv_cache/outputs/trackb_talk2dino_openvla_e3_libero_expanded'
sys.path[:0] = [str(SRC), str(ROOT), '/opt/openvla']

from prepare import (canonical_instance_names, direct_mapping_audit, helper_load,
                     prepare_replay_env, task_instruction)


def main():
    plan = json.loads((OUT / 'dataset_plan_preflight.json').read_text())
    helper = helper_load()
    report = {'schema_version': 2, 'created_unix': time.time(), 'image_size': 224,
              'rgb_source': 'official HDF5 obs/agentview_rgb, 128x128; direct same-state render compared at native 128px',
              'state_source': 'official HDF5 data/demo_0/states; state_index = observation_index + 1, per LIBERO create_dataset.py playback convention',
              'sampling': 'observation indices 0, midpoint, penultimate for demo_0 in every planned task; terminal observation omitted because state[t+1] is unavailable',
              'direct_128_rgb_mae_tolerance_0_255': 4.0,
              'mapping_policy': 'instance-ID map compared pixelwise; tolerate at most max(8, 0.02% of pixels) renderer edge differences',
              'tasks': []}
    failures = []
    for split_key in ('training_tasks', 'task_disjoint_final_tasks'):
        split = 'train_new' if split_key == 'training_tasks' else 'final_task_disjoint'
        for row in plan[split_key]:
            suite, filename, task_id = row[:3]
            path = CACHE / 'hdf5' / suite / filename
            bddl = Path('/opt/LIBERO/libero/libero/bddl_files') / suite / (filename.removesuffix('_demo.hdf5') + '.bddl')
            entry = {'split': split, 'suite': suite, 'file_name': filename, 'task_id': task_id,
                     'hdf5_path': str(path), 'bddl_path': str(bddl), 'frames': []}
            env = None
            try:
                if not path.is_file() or not bddl.is_file():
                    raise FileNotFoundError(f'HDF5 or official BDDL missing: {path} / {bddl}')
                task = {'suite': suite, 'file_name': filename, 'task_id': task_id,
                        'hdf5_path': str(path), 'bddl_path': str(bddl)}
                task['instruction'] = task_instruction(path)
                with h5py.File(path, 'r') as f:
                    demos = sorted(k for k in f['data'] if k.startswith('demo_'))
                    demo = 'demo_0' if 'demo_0' in demos else demos[0]
                    group = f[f'data/{demo}']
                    states = group['states']
                    n = len(states);nobs=len(group['obs/agentview_rgb']);valid_obs=min(n,nobs)-1
                    if valid_obs<3:raise RuntimeError(f'not enough state-aligned observations: states={n},obs={nobs}')
                    indices = sorted(set((0, valid_obs // 2, valid_obs - 1)))
                    state0 = np.asarray(states[0])
                    xml = group.attrs['model_file']
                    if isinstance(xml, bytes): xml = xml.decode('utf-8')
                    source_images = {ix: np.asarray(group['obs/agentview_rgb'][ix]).copy() for ix in indices}
                env, internal_names, mode = prepare_replay_env(helper, task, xml)
                canonical_names = canonical_instance_names(env, internal_names, task)
                if len(state0) != len(env.env.sim.get_state().flatten()):
                    raise RuntimeError(f'simulator state width mismatch: {len(state0)} vs {len(env.env.sim.get_state().flatten())}')
                entry.update({'demo': demo, 'demo_count': len(demos), 'state_width': len(state0),
                              'instance_count': len(canonical_names), 'replay_mode': mode,
                              'canonical_instance_names': canonical_names})
                for ix in indices:
                    state_ix=ix+1
                    with h5py.File(path, 'r') as f:
                        state = np.asarray(f[f'data/{demo}/states'][state_ix])
                    env.env.sim.set_state_from_flattened(state)
                    env.env.sim.forward()
                    env.check_success()
                    env.env._post_process()
                    env.env._update_observables(force=True)
                    obs = env.env._get_observations()
                    rgb = np.asarray(obs['agentview_image']).copy()
                    seg = np.asarray(obs['agentview_segmentation_instance']).squeeze(-1).astype(np.int32, copy=True)
                    if rgb.shape != (224, 224, 3) or seg.shape != (224, 224):
                        raise RuntimeError(f'unexpected observation shapes RGB={rgb.shape}, seg={seg.shape}')
                    # Stable snapshots are required because robosuite may reuse render buffers.
                    audit = direct_mapping_audit(env, {'agentview_image': rgb,
                        'agentview_segmentation_instance': seg[..., None]}, internal_names, 224)
                    source224 = np.asarray(Image.fromarray(source_images[ix]).resize((224, 224), Image.Resampling.BICUBIC))
                    rgb_mae = float(np.abs(source224.astype(np.float32) - rgb.astype(np.float32)).mean())
                    from robosuite import macros
                    from robosuite.utils.mjcf_utils import IMAGE_CONVENTION_MAPPING
                    conv=IMAGE_CONVENTION_MAPPING[macros.IMAGE_CONVENTION]
                    direct128=env.env.sim.render(camera_name='agentview',width=128,height=128,depth=False)
                    if isinstance(direct128,tuple):direct128=direct128[0]
                    direct128=np.asarray(direct128)[::conv].copy()
                    rgb_mae_128=float(np.abs(direct128.astype(np.float32)-source_images[ix].astype(np.float32)).mean())
                    if rgb_mae_128 > report['direct_128_rgb_mae_tolerance_0_255']:
                        raise RuntimeError(f'{demo}/{ix}: HDF5 observation[t] vs rendered state[t+1={state_ix}] native RGB MAE={rgb_mae_128:.4f}/255 (>4.0)')
                    entry['frames'].append({'frame_index': ix,'simulator_state_index':state_ix,
                                            'state_observation_alignment':'observation_t_to_state_t_plus_1',
                                            'direct_128_rgb_mae':rgb_mae_128,
                                            'cross_resolution_rgb_mae_128_to_224_diagnostic_only': rgb_mae,
                                            'direct_mapping_audit': audit,
                                            'instance_label_ids': sorted(int(x) for x in np.unique(seg))})
                entry['status'] = 'passed'
                print(f"[REPLAY_PREFLIGHT] {split} {task_id} PASS frames={indices} mode={mode}", flush=True)
            except Exception as exc:
                entry['status'] = 'failed'
                entry['error'] = f'{type(exc).__name__}: {exc}'
                failures.append({'task_id': task_id, 'error': entry['error']})
                print(f"[REPLAY_PREFLIGHT] {split} {task_id} FAIL {entry['error']}", flush=True)
            finally:
                if env is not None:
                    env.close()
                    temp_dir = getattr(env, '_e3_temp_bddl_dir', None)
                    if temp_dir is not None: temp_dir.cleanup()
            report['tasks'].append(entry)
    report['passed_tasks'] = sum(x['status'] == 'passed' for x in report['tasks'])
    report['failed_tasks'] = len(failures)
    report['failures'] = failures
    report['status'] = 'passed' if not failures else 'failed'
    out = OUT / 'replay_compatibility_audit.json'
    tmp = out.with_suffix('.json.tmp')
    tmp.write_text(json.dumps(report, indent=2, sort_keys=True) + '\n')
    tmp.replace(out)
    print(json.dumps({'status': report['status'], 'tasks': len(report['tasks']),
                      'passed': report['passed_tasks'], 'failed': report['failed_tasks'],
                      'path': str(out)}, sort_keys=True), flush=True)
    if failures: raise SystemExit(2)


if __name__ == '__main__':
    main()
