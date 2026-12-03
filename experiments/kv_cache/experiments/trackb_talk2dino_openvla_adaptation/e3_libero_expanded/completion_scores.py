"""Resume frozen inference by model and split. Store per-query maps locally."""
import copy
import os
from pathlib import Path

import numpy as np
import torch

import train

DEST = train.CACHE / 'completion'
EXPECTED = '7ee1fe84b9cec2220d5a7bd3d9c5e3eb2c3a05e9b54679d0e065e671ed8564b4'
SPLITS = {'development': (1, 1152), 'demo_holdout': (3, 768), 'task_disjoint': (2, 576)}


def save_maps(path, **values):
    temporary = path.with_suffix('.tmp')
    with temporary.open('wb') as stream:
        np.savez_compressed(stream, **values)
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


def main():
    device = torch.device('cuda:0')
    checkpoint_dir = train.CACHE / 'checkpoints'
    best_path = checkpoint_dir / 'best_development.pt'
    if train.sha(best_path) != EXPECTED:
        raise RuntimeError('Epoch-26 checkpoint SHA-256 mismatch')
    DEST.mkdir(exist_ok=True)
    arrays = train.load_arrays()
    native, dino, baseline, norm, e2, _ = train.init_models(device)
    older = train.E2.parent.parent / 'e3' / 'best_joint.pt'
    if not older.is_file():
        candidates = sorted(older.parent.glob('best*.pt'))
        older = candidates[0] if len(candidates) == 1 else older
    checkpoints = {'epoch26': best_path, 'epoch30': checkpoint_dir / 'final.pt',
                   'epoch10': checkpoint_dir / 'epoch_010.pt',
                   'epoch20': checkpoint_dir / 'epoch_020.pt'}
    if older.is_file():
        checkpoints['previous_e3'] = older
    blocks = {'original': baseline.eval()}
    projections = {'e2': e2.eval(), 'original': native.load_projection(device)[0].float().eval()}
    for name, path in checkpoints.items():
        state = torch.load(path, map_location='cpu', weights_only=False)
        block = copy.deepcopy(baseline)
        block.load_state_dict(state.get('block', state.get('block24')), strict=True)
        blocks[name] = block.eval()
        proj = copy.deepcopy(e2)
        proj.load_state_dict(state['projection'], strict=True)
        projections[name] = proj.eval()
    del dino
    for name, block_id, projection_id in (
        ('e2','original','e2'), ('openvla_original','original','original'),
        ('epoch26','epoch26','epoch26'), ('epoch30','epoch30','epoch30'),
        ('adapted_e2','epoch26','e2'), ('original_expanded','original','epoch26'),
        ('epoch10','epoch10','epoch10'), ('epoch20','epoch20','epoch20'),
        ('previous_e3','previous_e3','previous_e3'),
    ):
        if block_id not in blocks: continue
        for split, (code, count) in SPLITS.items():
            path = DEST / f'{name}_{split}.npz'
            indices = np.flatnonzero(arrays['split'] == code)
            if len(indices) != count: raise ValueError((split,len(indices),count))
            if path.exists():
                with np.load(path,allow_pickle=False) as cached:
                    if not np.array_equal(cached['indices'], indices):
                        raise ValueError(f'Stale score cache: {path}')
                continue
            raw, clean, drift = [], [], []
            with torch.inference_mode():
                for start in range(0, len(indices), 4):
                    ix = indices[start:start+4]
                    get = lambda name, dtype=torch.float32: train.batch_t(arrays[name],ix,device,dtype)
                    embedded, attention = train.compute_attention(blocks[block_id],get('block23_fp16'))
                    patches = norm(embedded)[:,5:].float()
                    _, r, c = train.scores(native,projections[projection_id],patches,attention,
                                           get('text_fp16'),get('query_valid',torch.bool))
                    raw.append(r.cpu().numpy())
                    clean.append(c.cpu().numpy())
                    drift.append((1-torch.nn.functional.cosine_similarity(patches,get('teacher_fp16'),dim=-1)).cpu().numpy())
            save_maps(path,indices=indices,raw=np.concatenate(raw),clean=np.concatenate(clean),drift=np.concatenate(drift))
            print(f'[SAVED] {name} {split} {count}',flush=True)


if __name__ == '__main__':
    main()
