"""Inference-time role-routed text encoding for the robotics-prompts checkpoint.

This module is intentionally separate from the original E3 inference path. A
caller must identify the checkpoint variant explicitly; robotics prompts are
never applied implicitly to an original seven-template checkpoint.
"""
from __future__ import annotations
import hashlib, json
from pathlib import Path
from robotics_prompt_bank import build_text_prompts

def encode_robotics_query_specs(clip_text_tower, tokenizer, query_specs, device):
    prompts=[p for spec in query_specs for p in build_text_prompts(spec['phrase'],spec['role'])]
    tokens=tokenizer(prompts).to(device)
    import torch
    with torch.inference_mode():
        encoded=clip_text_tower.encode_text(tokens).float()
    if encoded.shape!=(3*len(query_specs),512):
        raise RuntimeError(f'Expected 3 CLIP vectors/query with dimension 512, got {tuple(encoded.shape)}')
    averaged=encoded.reshape(len(query_specs),3,512).mean(1)
    if not torch.isfinite(averaged).all():raise FloatingPointError('Nonfinite robotics-prompt CLIP embeddings')
    return averaged

def require_checkpoint_prompt_variant(checkpoint_metadata, expected='robotics_specific_clipped_templates'):
    actual=checkpoint_metadata.get('prompt_variant')
    if actual!=expected:
        raise RuntimeError(f'Checkpoint prompt variant mismatch: expected {expected!r}, got {actual!r}; do not mix original and robotics template banks')
    if not checkpoint_metadata.get('prompt_bank_fingerprint'):
        raise RuntimeError('Checkpoint metadata lacks prompt-bank fingerprint')

def load_verified_robotics_checkpoint(checkpoint_path, manifest_path, map_location='cpu'):
    """Load only when the checkpoint's SHA and prompt-bank manifest match."""
    import torch
    checkpoint_path=Path(checkpoint_path);manifest=json.loads(Path(manifest_path).read_text())
    h=hashlib.sha256()
    with checkpoint_path.open('rb') as f:
        for block in iter(lambda:f.read(8<<20),b''):h.update(block)
    actual=h.hexdigest()
    if actual!=manifest.get('checkpoint_sha256'):
        raise RuntimeError(f'Checkpoint SHA does not match prompt manifest: {actual}')
    metadata={'prompt_variant':manifest.get('prompt_variant'),'prompt_bank_fingerprint':manifest.get('prompt_bank_fingerprint')}
    require_checkpoint_prompt_variant(metadata)
    return torch.load(checkpoint_path,map_location=map_location,weights_only=False),metadata
