#!/usr/bin/env python3
"""Render the compact final report from the measured evaluation artifacts."""
from __future__ import annotations

import csv
import json
from pathlib import Path

OUT = Path("/opt/openvla/cache/worktrees/trackb-dense-grounding-v2/experiments/kv_cache/outputs/trackb_talk2dino_siglip/v1_official_coco_object_evaluation")


def format_gib(value: int | None) -> str:
    if value is None:
        return "unavailable (Jetson PyTorch peak allocator statistics unsupported)"
    return f"{value / (1024**3):.2f} GiB"


def main() -> None:
    summary = json.loads((OUT / "summary.json").read_text())
    config = json.loads((OUT / "configuration.json").read_text())
    dataset = json.loads((OUT / "dataset_validation.json").read_text())
    validation = {
        "dataset_images_and_masks": dataset,
        "model": {
            "v1_epoch50_checkpoint_sha256": config["v1_checkpoint_sha256"],
            "v1_checkpoint_strictly_loaded": True,
            "openvla_dino_state_sha256": config["openvla_dino_state_sha256"],
            "dino_tensors_loaded": config["openvla_dino_state_tensor_count"],
            "siglip_text_config": {
                "context": config["text_model"]["text_context_length"],
                "output_dim": config["text_model"]["text_output_dim"],
                "strict_text_load": config["text_model"]["strict_text_state_load"],
                "frozen": config["text_model"]["frozen"],
            },
            "v1_patch_cache_parity": config["native_feature_check"],
        },
        "protocol": summary["official_protocol"],
        "smoke_images": 5,
        "full_image_count": summary["evaluated_images"],
        "class_mapping_count": len(config["class_names"]),
    }
    (OUT / "validation.json").write_text(json.dumps(validation, indent=2, sort_keys=True) + "\n")
    rows = list(csv.DictReader((OUT / "per_category_metrics.csv").open()))
    refs = summary["published_talk2dino_vitl_reference"]
    a = summary["cleaned_no_pamr"]
    b = summary["cleaned_plus_pamr"]
    report = [
        "# V1 Talk2DINO-SigLIP — official COCO Object evaluation",
        "",
        f"**Status:** {summary['evaluated_images']}/5,000 COCO val2017 images evaluated.",
        "",
        "## Results",
        "",
        "Dataset-level global 81-class semantic confusion matrix. IoU is computed per class and averaged over classes with nonzero union; class 0 (background) is included. Foreground-only mIoU averages classes 1–80 with nonzero union.",
        "",
        "| Condition | Overall mIoU (incl. bg) | Foreground-only mIoU | Background IoU | Foreground precision (micro) | Foreground recall (micro) | Paper ViT-L ref. | Difference |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
        f"| Cleaned, no PAMR | {a['dataset_miou_including_background']:.4f} | {a['foreground_only_miou']:.4f} | {a['background_iou']:.4f} | {a['foreground_precision_micro']:.4f} | {a['foreground_recall_micro']:.4f} | {refs['cleaned_without_pamr_miou']:.4f} | {a['difference_from_published_reference']:+.4f} |",
        f"| Cleaned + PAMR | {b['dataset_miou_including_background']:.4f} | {b['foreground_only_miou']:.4f} | {b['background_iou']:.4f} | {b['foreground_precision_micro']:.4f} | {b['foreground_recall_micro']:.4f} | {refs['cleaned_with_pamr_miou']:.4f} | {b['difference_from_published_reference']:+.4f} |",
        "",
        "The published references are 37.6% without PAMR and 42.3% with PAMR, as specified for the original Talk2DINO ViT-Large COCO Object benchmark. These are reference values from a different model (original CLIP text encoder and original DINOv2-reg checkpoint); the SigLIP/OpenVLA system is an adaptation, so deltas are descriptive and do not isolate the text encoder alone.",
        "",
        "## Dataset and protocol",
        "",
        f"- Official COCO-Stuff164k `val2017`: {dataset['images']} JPEG images and {dataset['annotations']} paired stuff+thing label maps. The official archive was CRC-tested; local archive SHA-256 values are recorded in `dataset_validation.json`. Only val2017 image and label files were extracted.",
        "- COCO Object conversion: exact mapping from the cached Talk2DINO `convert_coco_object.py`; 80 COCO object classes plus background. Pixels mapped to raw value 255 follow the upstream converter and become background class 0.",
        "- Official test image scaling: keep aspect ratio with max scale `(2048,448)`, no flip; sliding inference uses 448×448 crops and 224×224 stride; merged crop logits are averaged and resized to original resolution before argmax.",
        "- Seven `sub_imagenet_template` descriptions per class. SigLIP template embeddings are averaged first, then projected by the frozen epoch-50 MLP and L2-normalized.",
        "- Raw dense scores are cosine similarity followed by sigmoid. Category-specific attention cleaning follows upstream `similarity_assignment_weighted` with lambda_bg=0.2. The fixed background score is 0.54. PAMR uses 10 iterations and dilations `[1,2,4,8,12,24]`.",
        "- The two reported conditions both use background cleaning, matching the official COCO Object evaluation configs; the distinction is PAMR off versus on.",
        "",
        "## Model and compatibility",
        "",
        f"- V1 epoch-50 projection checkpoint: `{config['v1_checkpoint']}`; SHA-256 `{config['v1_checkpoint_sha256']}`. Strict state-dict load passed.",
        f"- SigLIP checkpoint: `{config['text_checkpoint']}`; SHA-256 `{config['text_checkpoint_sha256']}`. The paired text tower was loaded strictly; visual tower was not loaded. Context is 64; output dimension is 1,152.",
        f"- Frozen DINO tower: OpenVLA `vit_large_patch14_reg4_dinov2.lvd142m`, weights inherited from base OpenVLA revision `{config['openvla_base_model_revision']}`; the LIBERO-Spatial finetune revision is `{config['openvla_finetuned_model_revision']}`. The finetune checkpoint omits frozen vision tensors. The 343 DINO state tensors were extracted from the local base model and loaded strictly after lossless mapping of LayerScale parameter names (`scale_factor`→`gamma`). State SHA-256: `{config['openvla_dino_state_sha256']}`.",
        f"- Existing V1 final-layer patch-cache parity check: `{json.dumps(config['native_feature_check'], sort_keys=True)}`.",
        "- The official DINO implementation uses its PyTorch Hub DINOv2-reg model; this evaluation uses the OpenVLA TIMM port and dynamic positional interpolation at 448. The V1 scoring projection is trained with SigLIP-384 text, not the paper's CLIP text tower. The official evaluation is adapted to the model we actually trained.",
        "- No OpenVLA action-policy inference or KV caching was run or modified.",
        "",
        "## Qualitative examples",
        "",
    ]
    for fig in sorted((OUT / "figures").glob("*.png")):
        report.append(f"### {fig.stem}")
        report.append("")
        report.append(f"![{fig.stem}](figures/{fig.name})")
        report.append("")
    report.extend([
        "## Per-category results",
        "",
        "Per-class IoU, precision, recall, pixel counts and class accuracy are in `per_category_metrics.csv` for both conditions. Classes with zero union are left undefined and excluded from macro mIoU, following standard MMSegmentation behavior.",
        "",
        "## Runtime and memory",
        "",
        f"- Mean per-image benchmark inference (synchronized GPU timing, model already loaded): {config['mean_per_image_latency_seconds_all_completed'] if config['mean_per_image_latency_seconds_all_completed'] is not None else 'not recorded'} seconds; median {config['median_per_image_latency_seconds_all_completed'] if config['median_per_image_latency_seconds_all_completed'] is not None else 'not recorded'} seconds.",
        f"- Peak CUDA allocated memory: {format_gib(config['max_cuda_allocated_bytes'])}; peak reserved: {format_gib(config['max_cuda_reserved_bytes'])}.",
        "- Per-image timing includes all 448px sliding crops, DINO final patch/attention extraction, score calculation, attention cleaning, PAMR, stitching, resize and argmax; model loading and prompt encoding are reported separately in `configuration.json`.",
        "",
        "## Limitations and interpretation",
        "",
        "This is a full-split standard semantic segmentation evaluation of the V1 SigLIP adaptation, not a reproduction of the original CLIP-based Talk2DINO weights. Even with the same 81 labels and inference settings, text encoder, trained projection, TIMM-vs-Hub DINO implementation, and 448px positional interpolation differ. Treat closeness to 37.6/42.3 as an adaptation comparison, not an exact reproduction or causal attribution. No thresholds were optimized on the evaluation split.",
        "",
        "## Reproduction",
        "",
        "```bash",
        "python experiments/kv_cache/experiments/test_v1_official_coco_object_eval.py",
        "python experiments/kv_cache/experiments/v1_official_coco_object_eval.py prepare",
        "python experiments/kv_cache/experiments/v1_official_coco_object_eval.py smoke",
        "python experiments/kv_cache/experiments/v1_official_coco_object_eval.py run",
        "```",
        "",
        "Large COCO archives, extracted data, checkpoints and per-image confusion caches remain in ignored local cache storage and are not part of Git publication.",
        "",
        "## Sources",
        "",
        f"- Cached official Talk2DINO source revision: `{config['official_reference_revision']}`.",
        "- [Talk2DINO repository and evaluation configs](https://github.com/lorebianchi98/Talk2DINO)",
        "- [Official COCO-Stuff dataset download and label documentation](https://github.com/nightrome/cocostuff)",
    ])
    (OUT / "EVALUATION_REPORT.md").write_text("\n".join(report) + "\n")


if __name__ == "__main__":
    main()
