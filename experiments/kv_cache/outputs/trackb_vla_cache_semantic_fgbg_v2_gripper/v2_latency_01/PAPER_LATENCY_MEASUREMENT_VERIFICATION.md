# V2-LATENCY-01 · Paper measurement verification

Independent verification by Agent 1. THESIS_EXPERIMENT_MANAGEMENT.md v1.1. References are the frozen V2 implementation at 0889080716028aa808af65c3321018e8d4939c57, architecture verification at 0fb07408fec0fbc91da62870277c279ea0e240b2, and representative-decision profile at 876ba44f9a75413c8346802acc896c79a77f6fe6.

## Published timing

Table 2 reports 51.91 ms for OpenVLA and 31.83 ms for OpenVLA + VLA-Cache across all four LIBERO suites. This is a 38.68% reduction or 1.63× acceleration. Reported control frequencies are 4.23 and 4.59 Hz, an 8.51% rise. Table 6 gives 52.37 and 32.22 ms for LIBERO-Spatial alone. The simulations used an RTX 4090 and BF16. [VLA-Cache §5.1–5.3 and Appendix E](https://arxiv.org/html/2502.02175v2).

The project page describes the language-backbone timing, and the author clarified that the reported number concerns the first action token. The narrow code-level interpretation is **prefill decoder-loop CUDA elapsed time**. It excludes normalization and vocabulary work needed to obtain the first token, as well as the statements that choose it. [Project page](https://vla-cache.github.io/), [April 1 maintainer reply in issue #15](https://github.com/siyuhsu/vla-cache/issues/15).

| Operation | Inside the released CUDA event interval? |
|---|---|
| Image preparation, vision, multimodal projection, pre-Llama candidate and schedule construction | No |
| Llama input, initial cache/position setup, initial causal mask | No |
| 32 decoder blocks, including layer pruning, gather, attention and cache updates | Yes |
| Final decoder normalization, vocabulary projection, first action-token selection | No |
| Subsequent autoregressive tokens | No |
| Synchronization | Host synchronization brackets the event pair; queued stream latency and launch gaps inside the event pair can contribute to the measurement. |

At the pinned fork, LlamaModel.forward initializes positions and the causal mask (lines 993–1005), synchronizes and records the start event before the decoder loop (1014–1020), and records the end event after that loop when the output has more than one row (1082–1095). The final norm occurs afterwards (1104). LlamaForCausalLM.forward applies the vocabulary projection later still (1273–1293). [Pinned Llama source](https://github.com/siyuhsu/transformers/blob/2302fce58afa3a4f8461625b1394f9e9c8a7f1ea/src/transformers/models/llama/modeling_llama.py).

## Correspondence and limits

- **V0/V2.** The per-decision difference in accumulated total_cuda_time preserves the original timer. The independent cross-check spans entry into layer zero to the point immediately before final normalization. Both arms request attention outputs; the inherited SDPA configuration consequently dispatches to manual attention.
- **F0.** Record CUDA events at the same logical loop boundaries with instrumentation hooks around its untouched dense model. The official loader requests FlashAttention 2 and does not require attention matrices. Timing boundaries are analogous but framework, backend, and exact hook placement differ. F0-relative speedups compare realized systems and cannot isolate caching effects.
- **Complete policy wall time.** The historical boundary comes after observation packing, with the wall timer bracketing get_action and a closing CUDA synchronization. In-call preprocessing, generation and decoded action return are included. Observation extraction, runner gripper conversion, simulator stepping and record writes are outside that historical timer.
- **Later decode.** The measurement from the end of the first Llama vocabulary/logit forward to generate returning includes generation bookkeeping around that boundary, including first token choice. It excludes action unnormalization. Do not sum that CUDA interval and wall-clock metrics.
- **Control frequency.** The author's January 14 reply defines the paper's action frequency as the action chunk size divided by end-to-end action-chunk generation latency. Standard OpenVLA produces one action from seven generated tokens, so total actions divided by summed action-generation wall time is the corresponding throughput estimator. Document the local host boundary, preprocessing/postprocessing gaps, and that exact historical aggregation is unavailable. Separately, actual measured simulator-loop Hz is decisions divided by observed control-cycle wall time that includes simulator stepping. [January 14 maintainer reply in issue #15](https://github.com/siyuhsu/vla-cache/issues/15).
- **FLOPs.** Estimate prefill linear and attention matrix-product cost from recorded row counts, with two FLOPs per multiply–accumulate. Report the scope. The fork’s displayed estimate is 4nd² + 2n²d + 3ndm, with a multiply–accumulate counted as one and attention context assumed equal to active rows (lines 1050–1055). Our estimate counts two and uses the recorded context, so its absolute TFLOPs are not directly comparable to the released counter. It excludes non-matmul operations, later decoding and vision. V0 follows the existing verified reproduction (pinned static top-130 and global attention top-120), which should not be described as reproducing unpublished historical settings or all the paper’s nominal hyperparameters.

## Official F0 provenance

Official OpenVLA HEAD resolved via git ls-remote upstream HEAD to c8f03f48af692657d3060c19588038c7220e9af9. Exported its exact source to /opt/openvla/cache/datasets/v2_latency_01/openvla_original. Sibling original_checkpoint uses the same Spatial snapshot as V0/V2, 962318cec55ac10993ff0f5f43eda9a270b4c873. It links the same four immutable weight blobs and copies metadata; only auto_map locators are localized to original Python files from the pinned commit. See the sibling F0 checkpoint manifest for code hashes and blob identities. A separate import root excludes the VLA-Cache Transformers fork from F0.

CPU preflight resolved official model and processor classes and the libero_spatial action normalization statistics. Jetson /opt/venv imports Torch 2.6.0, Transformers 4.49.0, TIMM 0.9.16 and FlashAttention 2.7.4.post1. Transformers confirmed FlashAttention 2 availability. The GPU smoke completed all seven Llama forwards and passed decoded-action parity. The in-process manifest records flash_attention_2, and the loaded stock 4.49.0 LlamaAttention implementation routes that configuration through ALL_ATTENTION_FUNCTIONS into the installed FlashAttention 2 integration (modeling_llama.py:282–292). Its generic class name is not the backend. This verifies the executed source dispatch without an intrusive kernel trace. Official source expects Transformers 4.40.1, so this is a runtime compatibility difference. [Official OpenVLA model loader](https://github.com/openvla/openvla/blob/c8f03f48af692657d3060c19588038c7220e9af9/experiments/robot/openvla_utils.py#L31-L53).
