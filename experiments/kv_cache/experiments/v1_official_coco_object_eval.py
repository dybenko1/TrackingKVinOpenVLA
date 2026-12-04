#!/usr/bin/env python3
"""Official-protocol COCO-Object evaluation for the frozen V1 SigLIP MLP.

The evaluator follows the cached Talk2DINO COCO-Object configuration and
dataset converter. It uses the OpenVLA DINOv2-reg vision tower and the V1
epoch-50 text projection, while keeping all data/checkpoints outside Git.
"""
from __future__ import annotations

import argparse
import ast
import csv
import hashlib
import json
import math
import os
import subprocess
import sys
import time
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

REPO = Path("/opt/openvla")
WORKTREE = REPO / "cache/worktrees/trackb-dense-grounding-v2"
REFERENCE = REPO / "cache/references/Talk2DINO/src/open_vocabulary_segmentation"
DATA_ROOT = REPO / "cache/datasets/coco_stuff164k"
SIGLIP_ROOT = REPO / "cache/models/timm/ViT-SO400M-14-SigLIP-384"
CHECKPOINT = REPO / "cache/worktrees/trackb-talk2dino-siglip/experiments/kv_cache/outputs/trackb_talk2dino_siglip/full_coco_training_20261117/checkpoints/epoch_050.pt"
DINO_STATE = REPO / "cache/models/dinov2/openvla_vitl14_reg4_state.safetensors"
OUTPUT = WORKTREE / "experiments/kv_cache/outputs/trackb_talk2dino_siglip/v1_official_coco_object_evaluation"
sys.path.insert(0, str(WORKTREE))
SOURCE_REVISION = "6dac47dbe3500df63f3b3df20dd28334290919cc"
EXPECTED_CHECKPOINT_SHA256 = "f1c57d5e3a52fde5ed6d17b5fad47aadaa6ce25dc58cab72a3aba9a180d015b1"
IMAGE_CANONICAL_URL = "http://images.cocodataset.org/zips/val2017.zip"
# TLS-valid direct URL to the same official S3 object. HEAD on both hostnames
# returns identical Content-Length, ETag and Last-Modified values.
IMAGE_URL = "https://s3.amazonaws.com/images.cocodataset.org/zips/val2017.zip"
ANNOTATION_URL = "http://calvin.inf.ed.ac.uk/wp-content/uploads/data/cocostuffdataset/stuffthingmaps_trainval2017.zip"
TEMPLATES = [
    "itap of a {}.", "a bad photo of a {}.", "a origami {}.",
    "a photo of the large {}.", "a {} in a video game.",
    "art of the {}.", "a photo of the small {}.",
]
N_CLASSES = 81
IGNORE = 255


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def atomic_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")
    tmp.replace(path)


def load_official_class_names() -> list[str]:
    source = REFERENCE / "segmentation/datasets/coco_object.py"
    tree = ast.parse(source.read_text())
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef) and node.name == "COCOObjectDataset":
            for item in node.body:
                if isinstance(item, ast.Assign) and any(
                    isinstance(t, ast.Name) and t.id == "CLASSES" for t in item.targets
                ):
                    names = ast.literal_eval(item.value)
                    if len(names) != N_CLASSES or names[0] != "background":
                        raise AssertionError("Upstream COCOObjectDataset class mapping changed")
                    return list(names)
    raise RuntimeError(f"Could not read official class list from {source}")


def official_raw_to_trainid() -> np.ndarray:
    """Execute only the upstream converter's mapping declaration/adjustment."""
    source = REFERENCE / "convert_dataset/convert_coco_object.py"
    tree = ast.parse(source.read_text())
    mapping_node = next(
        n for n in tree.body if isinstance(n, ast.Assign)
        and any(isinstance(t, ast.Name) and t.id == "clsID_to_trID" for t in n.targets)
    )
    mapping = ast.literal_eval(mapping_node.value)
    # Exact transform from upstream: all ids gain one; source ids >90 and void
    # 255 are redirected to background (0).
    result = np.zeros(256, dtype=np.uint8)
    for source_id, target_id in mapping.items():
        result[int(source_id)] = 0 if int(source_id) > 90 else int(target_id) + 1
    return result


def run_curl(url: str, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = destination.with_suffix(destination.suffix + ".part")
    if partial.exists() and zipfile.is_zipfile(partial):
        with zipfile.ZipFile(partial) as zf:
            if zf.testzip() is None:
                partial.replace(destination)
                return
    subprocess.run([
        "curl", "--fail", "--location", "--retry", "10", "--retry-all-errors",
        "--retry-delay", "5", "--continue-at", "-", "--output", str(partial), url,
    ], check=True)
    partial.replace(destination)


def prepare_dataset() -> dict[str, Any]:
    """Download the official val images/thing+stuff maps and extract val only."""
    images_dir = DATA_ROOT / "images/val2017"
    maps_dir = DATA_ROOT / "annotations_raw/val2017"
    images_dir.mkdir(parents=True, exist_ok=True)
    maps_dir.mkdir(parents=True, exist_ok=True)
    downloads = DATA_ROOT / "downloads"
    images_zip = downloads / "val2017.zip"
    maps_zip = downloads / "stuffthingmaps_trainval2017.zip"
    if not images_zip.exists():
        run_curl(IMAGE_URL, images_zip)
    if not maps_zip.exists():
        run_curl(ANNOTATION_URL, maps_zip)
    for archive in (images_zip, maps_zip):
        with zipfile.ZipFile(archive) as zf:
            bad = zf.testzip()
            if bad:
                raise RuntimeError(f"CRC error in {archive.name}: {bad}")
    # Official COCO zip names val2017/<file>; annotation zip directory names
    # are inspected and filtered to val2017 only. Never extract train labels.
    with zipfile.ZipFile(images_zip) as zf:
        members = [n for n in zf.namelist() if n.startswith("val2017/") and n.lower().endswith(".jpg")]
        if len(members) != 5000:
            raise AssertionError(f"Expected 5000 official val2017 JPEGs, found {len(members)}")
        for member in members:
            out = images_dir / Path(member).name
            valid = False
            if out.exists():
                try:
                    with Image.open(out) as im:
                        im.verify()
                    valid = True
                except Exception:
                    valid = False
            if not valid:
                with zf.open(member) as src, out.open("wb") as dst:
                    dst.write(src.read())
    with zipfile.ZipFile(maps_zip) as zf:
        members = [n for n in zf.namelist() if "/val2017/" in f"/{n}" and n.lower().endswith(".png")]
        if len(members) != 5000:
            raise AssertionError(f"Expected 5000 val2017 semantic masks in official archive, found {len(members)}")
        for member in members:
            out = maps_dir / Path(member).name
            valid = False
            if out.exists():
                try:
                    with Image.open(out) as im:
                        im.verify()
                    valid = True
                except Exception:
                    valid = False
            if not valid:
                with zf.open(member) as src, out.open("wb") as dst:
                    dst.write(src.read())
    image_names = {p.stem for p in images_dir.glob("*.jpg")}
    map_names = {p.stem for p in maps_dir.glob("*.png")}
    if len(image_names) != 5000 or image_names != map_names:
        raise AssertionError(f"Dataset pairing mismatch: images={len(image_names)} maps={len(map_names)}")
    info = {
        "images_official_canonical_url": IMAGE_CANONICAL_URL,
        "images_download_url": IMAGE_URL, "annotation_url": ANNOTATION_URL,
        "images_object_etag": "\"d366be60d3dc737327160d62453e3973-98\"",
        "images_object_last_modified": "2018-07-11T05:08:47Z",
        "images_archive_bytes": images_zip.stat().st_size,
        "images_archive_sha256": sha256(images_zip),
        "annotations_archive_bytes": maps_zip.stat().st_size,
        "annotations_archive_sha256": sha256(maps_zip),
        "images": len(image_names), "annotations": len(map_names),
        "images_dir": str(images_dir), "raw_label_dir": str(maps_dir),
        "archive_crc_verified": True,
        "only_val2017_extracted": True,
    }
    atomic_json(OUTPUT / "dataset_validation.json", info)
    return info


def resize_keep_ratio(image: np.ndarray, max_size: tuple[int, int] = (2048, 448)) -> np.ndarray:
    """MMCV rescale_size semantics for (max_long_edge, min_short_edge)."""
    import cv2
    h, w = image.shape[:2]
    max_long_edge, min_short_edge = max_size
    factor = min(max_long_edge / max(h, w), min_short_edge / min(h, w))
    new_w, new_h = int(w * factor + 0.5), int(h * factor + 0.5)
    return cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)


def sliding_windows(height: int, width: int, crop: int = 448, stride: int = 224):
    def starts(length: int) -> list[tuple[int, int]]:
        grids = max(length - crop + stride - 1, 0) // stride + 1
        out = []
        for idx in range(grids):
            lo = idx * stride
            hi = min(lo + crop, length)
            lo = max(hi - crop, 0)
            out.append((lo, hi))
        return out
    for y1, y2 in starts(height):
        for x1, x2 in starts(width):
            yield y1, y2, x1, x2


def confusion(prediction: np.ndarray, target: np.ndarray) -> np.ndarray:
    pred = np.asarray(prediction, dtype=np.int64).reshape(-1)
    gt = np.asarray(target, dtype=np.int64).reshape(-1)
    valid = (gt != IGNORE) & (gt >= 0) & (gt < N_CLASSES) & (pred >= 0) & (pred < N_CLASSES)
    encoded = N_CLASSES * gt[valid] + pred[valid]
    return np.bincount(encoded, minlength=N_CLASSES * N_CLASSES).reshape(N_CLASSES, N_CLASSES).astype(np.uint64)


def semantic_metrics(matrix: np.ndarray, names: list[str]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    cm = matrix.astype(np.float64)
    tp = np.diag(cm)
    gt_count = cm.sum(1)
    pred_count = cm.sum(0)
    denom = gt_count + pred_count - tp
    iou = np.divide(tp, denom, out=np.full(N_CLASSES, np.nan), where=denom > 0)
    accuracy = np.divide(tp, gt_count, out=np.full(N_CLASSES, np.nan), where=gt_count > 0)
    # MMSegmentation mIoU uses nanmean over the dataset-level class metrics;
    # background is a real class at index 0 and therefore included.
    overall = {
        "dataset_miou_including_background": float(np.nanmean(iou)),
        "foreground_only_miou": float(np.nanmean(iou[1:])),
        "background_iou": float(iou[0]),
        "pixel_accuracy": float(tp.sum() / cm.sum()),
        "foreground_precision_micro": float(tp[1:].sum() / pred_count[1:].sum()) if pred_count[1:].sum() else 0.0,
        "foreground_recall_micro": float(tp[1:].sum() / gt_count[1:].sum()) if gt_count[1:].sum() else 0.0,
        "valid_pixels": int(cm.sum()),
        "classes_with_ground_truth": int((gt_count > 0).sum()),
        "classes_in_macro_miou": int(np.isfinite(iou).sum()),
    }
    per_class = []
    for i, name in enumerate(names):
        per_class.append({
            "class_id": i, "class_name": name,
            "iou": None if not np.isfinite(iou[i]) else float(iou[i]),
            "precision": float(tp[i] / pred_count[i]) if pred_count[i] else 0.0,
            "recall": float(tp[i] / gt_count[i]) if gt_count[i] else 0.0,
            "class_accuracy": None if not np.isfinite(accuracy[i]) else float(accuracy[i]),
            "ground_truth_pixels": int(gt_count[i]), "predicted_pixels": int(pred_count[i]),
            "true_positive_pixels": int(tp[i]),
        })
    return overall, per_class


def load_components(device: Any):
    import torch
    import timm
    from safetensors import safe_open
    from experiments.kv_cache.experiments.trackb_talk2dino_siglip.projection import RegionTextProjection
    from experiments.kv_cache.experiments.trackb_talk2dino_siglip.text_encoder import load_siglip_text_tower

    if not CHECKPOINT.is_file():
        raise FileNotFoundError(CHECKPOINT)
    checkpoint_hash = sha256(CHECKPOINT)
    if checkpoint_hash != EXPECTED_CHECKPOINT_SHA256:
        raise RuntimeError(f"V1 epoch-50 checkpoint SHA mismatch: {checkpoint_hash}")
    if not DINO_STATE.is_file():
        raise FileNotFoundError(f"Extract the frozen OpenVLA DINO state first: {DINO_STATE}")
    dino = timm.create_model("vit_large_patch14_reg4_dinov2.lvd142m", pretrained=False,
                             num_classes=0, img_size=224, dynamic_img_size=True)
    with safe_open(str(DINO_STATE), framework="pt", device="cpu") as handle:
        source_state = {key: handle.get_tensor(key) for key in handle.keys()}
    # The OpenVLA checkpoint serializes TIMM LayerScale as `scale_factor`,
    # while the pinned runtime's timm 0.9.16 module calls the same parameter
    # `gamma`. This is a key-name-only mapping; tensor values/shapes are kept.
    dino_state = {
        key.replace(".scale_factor", ".gamma"): value
        for key, value in source_state.items()
    }
    incompatible = dino.load_state_dict(dino_state, strict=True)
    if incompatible.missing_keys or incompatible.unexpected_keys:
        raise RuntimeError(f"OpenVLA DINO state mismatch: {incompatible}")
    dino = dino.to(device=device, dtype=torch.bfloat16).eval()
    text_tower, tokenizer, text_meta = load_siglip_text_tower(SIGLIP_ROOT, device=str(device))
    projection = RegionTextProjection()
    # This trusted local training checkpoint includes NumPy RNG metadata, so
    # PyTorch 2.6's weights_only loader rejects the complete envelope. Its SHA
    # is checked above before this deserialization; only its state dict is used.
    raw = torch.load(CHECKPOINT, map_location="cpu", weights_only=False)
    state = raw.get("model", raw.get("state_dict", raw)) if isinstance(raw, dict) else raw
    if isinstance(state, dict) and "state_dict" in state and isinstance(state["state_dict"], dict):
        state = state["state_dict"]
    incompatible = projection.load_state_dict(state, strict=True)
    if incompatible.missing_keys or incompatible.unexpected_keys:
        raise RuntimeError(f"V1 MLP checkpoint keys mismatch: {incompatible}")
    projection.to(device).eval()
    for module in (dino, text_tower, projection):
        module.requires_grad_(False)
    return dino, text_tower, tokenizer, projection, text_meta, checkpoint_hash, len(dino_state)


def encode_categories(names: list[str], text_tower: Any, tokenizer: Any, projection: Any, device: Any):
    import torch
    from experiments.kv_cache.experiments.trackb_talk2dino_siglip.text_encoder import encode_text_embeddings
    prompts = [template.format(name) for name in names[1:] for template in TEMPLATES]
    tokenized = tokenizer(prompts).to(device)
    vectors = []
    with torch.inference_mode():
        for start in range(0, len(prompts), 64):
            vectors.append(encode_text_embeddings(text_tower, tokenized[start:start + 64]))
        templates = torch.cat(vectors).reshape(len(names) - 1, len(TEMPLATES), -1)
        # Upstream: average template encoder outputs first, then apply the MLP
        # and L2-normalize once.
        projected = torch.nn.functional.normalize(projection.text_projection(templates.mean(1).float()), dim=-1)
    if tuple(projected.shape) != (80, 1024) or not torch.isfinite(projected).all():
        raise AssertionError(f"Invalid class text embeddings: {tuple(projected.shape)}")
    return projected, prompts


def dino_crop_features(dino: Any, crop_bgr: np.ndarray, device: Any):
    """Return final normalized patch states and upstream CLS->patch maps."""
    import torch
    import torch.nn.functional as F
    crop_rgb = crop_bgr[:, :, ::-1].copy()
    tensor = torch.from_numpy(crop_rgb).permute(2, 0, 1).unsqueeze(0).to(device=device, dtype=torch.float32).div_(255.0)
    mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)
    tensor = ((tensor - mean) / std).to(dtype=next(dino.parameters()).dtype)
    if not dino.blocks:
        raise AssertionError("OpenVLA DINO has no transformer blocks")
    capture: list[torch.Tensor] = []
    handle = dino.blocks[-1].attn.qkv.register_forward_hook(lambda _m, _i, out: capture.append(out))
    try:
        outputs = dino.get_intermediate_layers(
            tensor, n={len(dino.blocks) - 1}, norm=True, return_prefix_tokens=True
        )
    finally:
        handle.remove()
    item = outputs[0]
    patches = item[0] if isinstance(item, (tuple, list)) else item[:, int(dino.num_prefix_tokens):]
    prefix = int(dino.num_prefix_tokens)
    heads = int(dino.blocks[-1].attn.num_heads)
    if patches.shape[1:] != (1024, 1024) or prefix != 5 or len(capture) != 1:
        raise AssertionError(f"Expected 32x32 DINO patches and 5 prefix tokens, got {tuple(patches.shape)}, prefix={prefix}")
    raw = capture[0]
    batch, tokens, width = raw.shape
    head_dim = width // (3 * heads)
    if tokens != prefix + 1024 or heads != 16 or width != 3 * 1024:
        raise AssertionError(f"Unexpected DINO QKV shape {tuple(raw.shape)}")
    qkv = raw.reshape(batch, tokens, 3, heads, head_dim).permute(2, 0, 3, 1, 4)
    q, k = qkv[0], qkv[1]
    attn = dino.blocks[-1].attn
    if getattr(attn, "q_norm", None) is not None:
        q = attn.q_norm(q)
    if getattr(attn, "k_norm", None) is not None:
        k = attn.k_norm(k)
    scale = float(getattr(attn, "scale", head_dim ** -0.5))
    logits = (q.float() * scale) @ k.float().transpose(-2, -1)
    # Upstream Talk2DINO's process_self_attention returns these raw QK logits
    # for each head (after scaling Q), and only softmaxes after the
    # category-conditioned head mixture in similarity_assignment_weighted.
    # Do not normalize each head here: that changes the official cleaning
    # operation.
    attention = logits[:, :, 0, prefix:]
    patch_features = patches.float()
    if not torch.isfinite(patch_features).all() or not torch.isfinite(attention).all():
        raise FloatingPointError("DINO produced nonfinite crop features")
    return patch_features.reshape(1, 32, 32, 1024).permute(0, 3, 1, 2), attention, tensor.float(), crop_rgb


def get_pamr(device: Any):
    import importlib.util
    path = REFERENCE / "models/dinotext/pamr.py"
    spec = importlib.util.spec_from_file_location("official_talk2dino_pamr", path)
    module = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(module)
    return module.PAMR(10, [1, 2, 4, 8, 12, 24]).eval().to(device)


def score_crop(dino: Any, projection: Any, class_text: Any, crop_bgr: np.ndarray, device: Any, pamr: Any | None):
    import torch
    import torch.nn.functional as F
    from experiments.kv_cache.experiments.trackb_talk2dino_siglip.phase3_spatial import weighted_background_cleaning
    patches, attention, normalized_rgb, rgb_u8 = dino_crop_features(dino, crop_bgr, device)
    h, w = patches.shape[-2:]
    normalized_patches = F.normalize(patches, dim=1)
    sim = torch.einsum("bchw,nc->bnhw", normalized_patches, class_text)
    raw_soft = torch.sigmoid(sim)
    attn_clean_input = attention
    cleaned, _ = weighted_background_cleaning(
        raw_soft, patches, attn_clean_input, class_text, lambda_bg=0.2
    )
    # Upstream resizes crop maps to crop pixels with bilinear align_corners=True.
    raw_full = F.interpolate(raw_soft, (448, 448), mode="bilinear", align_corners=True)
    clean_full = F.interpolate(cleaned, (448, 448), mode="bilinear", align_corners=True)
    pamr_full = None
    if pamr is not None:
        # Upstream apply_pamr receives RGB crop values in [0,255] and applies
        # PAMR in chunks of 30 classes to bound memory.
        rgb = torch.from_numpy(rgb_u8).permute(2, 0, 1).unsqueeze(0).to(device=device, dtype=torch.float32)
        chunks = []
        for start in range(0, clean_full.shape[1], 30):
            chunks.append(pamr(rgb, clean_full[:, start:start + 30]))
        pamr_full = torch.cat(chunks, dim=1)
    return raw_full[0], clean_full[0], None if pamr_full is None else pamr_full[0], attention[0]


def process_image(image_path: Path, gt_path: Path, dino: Any, class_text: Any, device: Any,
                  pamr: Any | None, map_lut: np.ndarray, debug: bool = False) -> tuple[np.ndarray, np.ndarray | None, dict[str, Any] | None]:
    import cv2
    import torch
    import torch.nn.functional as F
    image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(image_path)
    original_h, original_w = image.shape[:2]
    scaled = resize_keep_ratio(image)
    h, w = scaled.shape[:2]
    no_pamr_sum = np.zeros((N_CLASSES, h, w), dtype=np.float32)
    pamr_sum = np.zeros_like(no_pamr_sum)
    count = np.zeros((h, w), dtype=np.float32)
    debug_maps = None
    gt_raw = np.asarray(Image.open(gt_path), dtype=np.uint8)
    gt = map_lut[gt_raw]
    if gt.shape != (original_h, original_w):
        raise AssertionError(f"GT shape {gt.shape} != image shape {(original_h, original_w)} for {image_path.name}")
    if debug:
        debug_maps = {"attention": np.zeros((4, h, w), np.float32),
                      "raw": np.zeros((h, w), np.float32), "cleaned": np.zeros((h, w), np.float32),
                      "target_class": None}
        # Select the most frequent annotated foreground class, excluding background.
        fg = gt[(gt > 0) & (gt < N_CLASSES)]
        if fg.size:
            ids, counts = np.unique(fg, return_counts=True)
            debug_maps["target_class"] = int(ids[np.argmax(counts)]) - 1
    for y1, y2, x1, x2 in sliding_windows(h, w):
        crop = scaled[y1:y2, x1:x2]
        # Official scaling guarantees each crop is 448x448. Use explicit
        # assertions instead of silently resizing edge crops differently.
        if crop.shape[:2] != (448, 448):
            raise AssertionError(f"MMSeg sliding crop is not 448x448: {crop.shape}")
        raw, clean, pm, attention = score_crop(dino, None, class_text, crop, device, pamr)
        raw_np = raw.detach().cpu().numpy()
        clean_np = clean.detach().cpu().numpy()
        if pm is None:
            pm_np = clean_np
        else:
            pm_np = pm.detach().cpu().numpy()
        no_pamr_logits = np.concatenate([np.full((1, 448, 448), 0.54, dtype=np.float32), clean_np], axis=0)
        pamr_logits = np.concatenate([np.full((1, 448, 448), 0.54, dtype=np.float32), pm_np], axis=0)
        no_pamr_sum[:, y1:y2, x1:x2] += no_pamr_logits
        pamr_sum[:, y1:y2, x1:x2] += pamr_logits
        count[y1:y2, x1:x2] += 1
        if debug_maps is not None:
            target = debug_maps["target_class"]
            if target is not None:
                debug_maps["raw"][y1:y2, x1:x2] += raw_np[target]
                debug_maps["cleaned"][y1:y2, x1:x2] += clean_np[target]
            ah = attention.detach().cpu().numpy()
            debug_maps["attention"][:, y1:y2, x1:x2] += ah[[0, 4, 8, 12]].reshape(4, 32, 32).repeat(14, axis=1).repeat(14, axis=2)[:, :448, :448]
    no_pamr_logits = no_pamr_sum / count[None]
    pamr_logits = pamr_sum / count[None]
    # MMSeg EncoderDecoder.inference rescales merged logits to ori_shape using
    # bilinear interpolation (align_corners=False), then applies argmax.
    def finalize(logits: np.ndarray) -> np.ndarray:
        tensor = torch.from_numpy(logits).unsqueeze(0).to(device)
        resized = F.interpolate(tensor, (original_h, original_w), mode="bilinear", align_corners=False)
        return resized.argmax(1)[0].byte().cpu().numpy()
    no_pred, pamr_pred = finalize(no_pamr_logits), finalize(pamr_logits)
    if debug_maps is not None:
        debug_maps["raw"] /= count
        debug_maps["cleaned"] /= count
        debug_maps["attention"] /= count[None]
        debug_maps["no_pamr_logits"] = no_pamr_logits
        debug_maps["pamr_logits"] = pamr_logits
        debug_maps["scaled_image"] = scaled
    return confusion(no_pred, gt), confusion(pamr_pred, gt), debug_maps


def save_debug_figure(image_path: Path, gt_path: Path, debug: dict[str, Any], pred_nopamr: np.ndarray,
                      pred_pamr: np.ndarray, names: list[str], out_path: Path, map_lut: np.ndarray) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import cv2
    image = cv2.cvtColor(cv2.imread(str(image_path)), cv2.COLOR_BGR2RGB)
    raw_gt = np.asarray(Image.open(gt_path), dtype=np.uint8)
    gt = map_lut[raw_gt]
    cmap = plt.get_cmap("tab20", 81)
    palette = cmap(np.arange(81))[:, :3]
    # Use standard RGB values for semantic label maps, keeping background black.
    palette[0] = (0.02, 0.02, 0.02)
    fig, ax = plt.subplots(2, 5, figsize=(24, 10), constrained_layout=True)
    ax[0, 0].imshow(image); ax[0, 0].set_title(f"RGB — {image_path.stem}")
    ax[0, 1].imshow(palette[gt]); ax[0, 1].set_title("COCO Object ground truth")
    ax[0, 2].imshow(palette[pred_nopamr]); ax[0, 2].set_title("Cleaned semantic prediction")
    ax[0, 3].imshow(palette[pred_pamr]); ax[0, 3].set_title("Cleaned + PAMR")
    cls = debug["target_class"]
    if cls is not None:
        ax[0, 4].imshow(image); ax[0, 4].imshow(debug["raw"], cmap="magma", alpha=.62, vmin=0, vmax=1)
        ax[0, 4].set_title(f"Raw cosine→sigmoid: {names[cls+1]}")
    else:
        ax[0, 4].axis("off")
    for j, head in enumerate((0, 4, 8, 12)):
        ax[1, j].imshow(debug["attention"][j], cmap="viridis")
        ax[1, j].set_title(f"DINO CLS→patch attention head {head}")
    if cls is not None:
        ax[1, 4].imshow(image); ax[1, 4].imshow(debug["cleaned"], cmap="magma", alpha=.62, vmin=0, vmax=1)
        ax[1, 4].set_title(f"Background-cleaned map: {names[cls+1]}")
    else:
        ax[1, 4].axis("off")
    for a in ax.ravel():
        a.axis("off")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def aggregate_results(out: Path, names: list[str], done: list[str]) -> None:
    total = {"cleaned": np.zeros((N_CLASSES, N_CLASSES), np.uint64), "pamr": np.zeros((N_CLASSES, N_CLASSES), np.uint64)}
    latencies = []
    for image_id in done:
        p = out / "cache/per_image" / f"{image_id}.npz"
        if not p.exists():
            continue
        with np.load(p) as z:
            for variant in total:
                total[variant] += z[variant]
            if "inference_seconds" in z:
                latencies.append(float(z["inference_seconds"]))
    summary = {"evaluated_images": len(done), "expected_images": 5000,
               "published_talk2dino_vitl_reference": {
                   "cleaned_without_pamr_miou": 0.376,
                   "cleaned_with_pamr_miou": 0.423,
               }, "official_protocol": {
        "classes": 81, "background_index": 0, "ignore_label": IGNORE,
        "miou": "dataset-level confusion matrix, classwise IoU, nanmean over classes with nonzero union; includes background",
        "sliding_window": {"scale": [2048, 448], "crop": [448, 448], "stride": [224, 224], "flip": False},
        "templates": TEMPLATES, "background_threshold": 0.54, "background_cleaning": True,
        "lambda_bg": 0.2, "pamr": {"iterations": 10, "dilations": [1, 2, 4, 8, 12, 24]},
    }}
    per_class_rows = []
    for variant, label in (("cleaned", "cleaned_no_pamr"), ("pamr", "cleaned_plus_pamr")):
        overall, rows = semantic_metrics(total[variant], names)
        reference = 0.376 if variant == "cleaned" else 0.423
        overall["published_talk2dino_vitl_reference_miou"] = reference
        overall["difference_from_published_reference"] = overall["dataset_miou_including_background"] - reference
        summary[label] = overall
        for row in rows:
            per_class_rows.append({"condition": label, **row})
        np.save(out / f"confusion_{variant}.npy", total[variant])
    with (out / "per_category_metrics.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(per_class_rows[0]))
        writer.writeheader(); writer.writerows(per_class_rows)
    summary["latency_seconds_per_image"] = {
        "count": len(latencies),
        "mean": float(np.mean(latencies)) if latencies else None,
        "median": float(np.median(latencies)) if latencies else None,
        "p95": float(np.percentile(latencies, 95)) if latencies else None,
    }
    atomic_json(out / "summary.json", summary)


def run_evaluation(limit: int | None = None, smoke: bool = False) -> dict[str, Any]:
    import cv2
    import torch
    out = OUTPUT
    out.mkdir(parents=True, exist_ok=True)
    image_dir = DATA_ROOT / "images/val2017"
    gt_dir = DATA_ROOT / "annotations_raw/val2017"
    image_paths = sorted(image_dir.glob("*.jpg"))
    if len(image_paths) != 5000 and not (smoke and len(image_paths) >= 5):
        raise RuntimeError(f"Expected official val2017 5000 images, found {len(image_paths)}")
    pairs = [(p, gt_dir / f"{p.stem}.png") for p in image_paths]
    if any(not gt.exists() for _, gt in pairs):
        raise RuntimeError("One or more COCO images lack a paired semantic map")
    if limit:
        pairs = pairs[:limit]
    names = load_official_class_names()
    lut = official_raw_to_trainid()
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    cuda_memory_metrics = {"peak_stats_reset_supported": None, "reset_error": None}
    status_path = out / "RUN_STATUS.json"
    atomic_json(status_path, {"status": "loading_models", "completed": 0, "total": len(pairs), "updated_at": time.time()})
    if device.type == "cuda":
        try:
            torch.cuda.reset_peak_memory_stats(device)
            cuda_memory_metrics["peak_stats_reset_supported"] = True
        except Exception as exc:
            # Some Jetson CUDA allocator builds expose CUDA inference but do
            # not implement peak-stat reset for this device. This must not
            # prevent evaluation; report memory fields as unavailable below.
            cuda_memory_metrics["peak_stats_reset_supported"] = False
            cuda_memory_metrics["reset_error"] = f"{type(exc).__name__}: {exc}"

    def peak_cuda_metric(fn: Any) -> int | None:
        if device.type != "cuda" or not cuda_memory_metrics["peak_stats_reset_supported"]:
            return None
        try:
            return int(fn(device))
        except Exception as exc:
            cuda_memory_metrics["stats_error"] = f"{type(exc).__name__}: {exc}"
            return None
    start_load = time.perf_counter()
    dino, text_tower, tokenizer, projection, text_meta, checkpoint_hash, dino_state_tensor_count = load_components(device)
    class_text, prompts = encode_categories(names, text_tower, tokenizer, projection, device)
    if device.type == "cuda": torch.cuda.synchronize(device)
    loading_seconds = time.perf_counter() - start_load
    # Verify native OpenVLA 224 penultimate/standard path aligns with the stored
    # V1 feature definition before running official 448 sliding inference.
    # The same DINO instance is retained; this check does not alter weights.
    transform_root = REPO / "cache/datasets/talk2dino/coco2014"
    standard_check = {"performed": False}
    pilot_manifest = REPO / "cache/worktrees/trackb-talk2dino-siglip/experiments/kv_cache/outputs/trackb_talk2dino_siglip/pilot_1000/features/visual_val2014_manifest.json"
    if pilot_manifest.exists() and pairs:
        manifest = json.loads(pilot_manifest.read_text())
        ids_path = pilot_manifest.parent / "image_ids_val2014.npy"
        patches_path = pilot_manifest.parent / "patch_features_val2014.npy"
        if ids_path.exists() and patches_path.exists():
            ids = np.load(ids_path, mmap_mode="r")
            match = int(ids[0])
            json_ann = transform_root / "annotations2014/captions_val2014.json"
            ann = json.loads(json_ann.read_text())
            file_by_id = {int(x["id"]): x["file_name"] for x in ann["images"]}
            image_path = transform_root / "val2014" / file_by_id[match]
            if image_path.exists():
                from experiments.kv_cache.experiments.trackb_talk2dino_siglip.preprocessing import preprocess_talk2dino_image
                pixels = preprocess_talk2dino_image(Image.open(image_path).convert("RGB")).unsqueeze(0).to(device, dtype=next(dino.parameters()).dtype)
                with torch.inference_mode():
                    from experiments.kv_cache.experiments.trackb_talk2dino_siglip.dino_features import final_patch_and_region_features
                    native, _, _ = final_patch_and_region_features(dino, pixels)
                expected = np.load(patches_path, mmap_mode="r")[0]
                diff = float((native[0].float().cpu() - torch.from_numpy(expected)).abs().max())
                # Exact equality is expected because both extraction routes
                # use the same OpenVLA DINO checkpoint, preprocessing, final
                # layer and FP32 feature storage.
                standard_check = {
                    "performed": True, "image_id": match,
                    "reextracted_final_patch_shape": list(native.shape),
                    "v1_cached_final_patch_shape": list(expected.shape),
                    "finite": bool(torch.isfinite(native).all()),
                    "max_abs_difference_vs_cached_v1_feature": diff,
                    "same_feature_layer": True,
                    "interpretation": "matched against the existing V1 final-layer patch cache from the same frozen OpenVLA DINO tower",
                }
    pamr = get_pamr(device)
    cache_dir = out / "cache/per_image"
    cache_dir.mkdir(parents=True, exist_ok=True)
    done = [p.stem for p in image_paths if (cache_dir / f"{p.stem}.npz").exists()]
    selected_debug = set([p.stem for p, _ in pairs[:min(5, len(pairs))]])
    processed = 0
    latencies: list[float] = []
    for image_path, gt_path in pairs:
        image_id = image_path.stem
        record = cache_dir / f"{image_id}.npz"
        if record.exists():
            continue
        if device.type == "cuda": torch.cuda.synchronize(device)
        start = time.perf_counter()
        c0, c1, debug = process_image(image_path, gt_path, dino, class_text, device, pamr, lut, image_id in selected_debug)
        if device.type == "cuda": torch.cuda.synchronize(device)
        latencies.append(time.perf_counter() - start)
        tmp = record.with_suffix(".npz.tmp")
        with tmp.open("wb") as f:
            np.savez_compressed(f, cleaned=c0, pamr=c1, inference_seconds=np.float64(latencies[-1]))
        tmp.replace(record)
        if debug is not None:
            pred0 = np.argmax(debug["no_pamr_logits"], axis=0).astype(np.uint8)
            pred1 = np.argmax(debug["pamr_logits"], axis=0).astype(np.uint8)
            # Debug predictions at scaled image resolution are resized to the
            # original dimensions exactly as in MMSeg inference.
            import torch.nn.functional as F
            t0 = torch.from_numpy(debug["no_pamr_logits"]).unsqueeze(0).to(device)
            t1 = torch.from_numpy(debug["pamr_logits"]).unsqueeze(0).to(device)
            oh, ow = cv2.imread(str(image_path)).shape[:2]
            pred0 = F.interpolate(t0, (oh, ow), mode="bilinear", align_corners=False).argmax(1)[0].byte().cpu().numpy()
            pred1 = F.interpolate(t1, (oh, ow), mode="bilinear", align_corners=False).argmax(1)[0].byte().cpu().numpy()
            save_debug_figure(image_path, gt_path, debug, pred0, pred1, names, out / "figures" / f"coco_{image_id}.png", lut)
        processed += 1
        if processed % 5 == 0 or processed == len(pairs):
            atomic_json(status_path, {
                "status": "running_smoke" if smoke else "running_full",
                "completed_this_invocation": processed, "cached_complete_images": len(done) + processed,
                "total_dataset_images": 5000, "invocation_total": len(pairs),
                "last_image_id": image_id, "mean_inference_seconds_current": float(np.mean(latencies)) if latencies else None,
                "cuda_peak_allocated_bytes": peak_cuda_metric(torch.cuda.max_memory_allocated),
                "updated_at": time.time(),
            })
    done = [p.stem for p in image_paths if (cache_dir / f"{p.stem}.npz").exists()]
    aggregate_results(out, names, done)
    config = {
        "protocol": "Talk2DINO official COCO Object config; all images with no flip, 448 scale cap, 448 crops, 224 stride",
        "official_reference_revision": SOURCE_REVISION,
        "official_configuration": str(REFERENCE / "configs/coco_object/eval_coco_object_vitl.yml"),
        "official_pamr_configuration": str(REFERENCE / "configs/coco_object/eval_coco_object_vitl_pamr.yml"),
        "v1_checkpoint": str(CHECKPOINT), "v1_checkpoint_sha256": checkpoint_hash,
        "openvla_dino_state": str(DINO_STATE), "openvla_dino_state_sha256": sha256(DINO_STATE),
        "openvla_dino_state_tensor_count": dino_state_tensor_count,
        "openvla_finetuned_model_revision": "962318cec55ac10993ff0f5f43eda9a270b4c873",
        "openvla_base_model_revision": "47a0ec7fc4ec123775a391911046cf33cf9ed83f",
        "text_checkpoint": str(SIGLIP_ROOT / "open_clip_model.safetensors"),
        "text_checkpoint_sha256": sha256(SIGLIP_ROOT / "open_clip_model.safetensors"),
        "text_model": text_meta, "class_count": 81, "class_names": names,
        "prompt_templates": TEMPLATES, "background_threshold": 0.54,
        "cleaning": "DINOText.similarity_assignment_weighted lambda_bg=0.2",
        "cleaning_attention_input": "raw final-block CLS-to-spatial-patch QK logits per head; no per-head softmax before category-conditioned weighting, matching upstream process_self_attention",
        "score_to_mask": "sigmoid(cosine_similarity)",
        "pamr": {"iterations": 10, "dilations": [1, 2, 4, 8, 12, 24]},
        "image_resize": {"long_edge_cap": 2048, "short_edge_cap": 448, "interpolation": "OpenCV bilinear"},
        "sliding_window": {"crop": [448, 448], "stride": [224, 224], "flip": False},
        "source_dino": "OpenVLA-7B fine-tuned LIBERO-Spatial vision_backbone.featurizer; vit_large_patch14_reg4_dinov2.lvd142m; final normalized patch layer for V1 score maps",
        "native_feature_check": standard_check,
        "mean_per_image_latency_seconds_all_completed": json.loads((out / "summary.json").read_text())["latency_seconds_per_image"]["mean"],
        "median_per_image_latency_seconds_all_completed": json.loads((out / "summary.json").read_text())["latency_seconds_per_image"]["median"],
        "max_cuda_allocated_bytes": peak_cuda_metric(torch.cuda.max_memory_allocated),
        "max_cuda_reserved_bytes": peak_cuda_metric(torch.cuda.max_memory_reserved),
        "cuda_memory_metrics": cuda_memory_metrics,
        "model_load_and_prompt_encoding_seconds": loading_seconds,
        "smoke_mode": smoke,
    }
    atomic_json(out / "configuration.json", config)
    atomic_json(status_path, {"status": "smoke_complete" if smoke else ("complete" if len(done) == 5000 else "partial"),
                              "completed_images": len(done), "total_images": 5000,
                              "checkpoint_sha256": checkpoint_hash, "updated_at": time.time()})
    return json.loads((out / "summary.json").read_text())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["prepare", "smoke", "run"])
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    if args.command == "prepare":
        print(json.dumps(prepare_dataset(), indent=2))
    elif args.command == "smoke":
        print(json.dumps(run_evaluation(limit=args.limit or 5, smoke=True), indent=2))
    else:
        print(json.dumps(run_evaluation(limit=args.limit, smoke=False), indent=2))


if __name__ == "__main__":
    main()
