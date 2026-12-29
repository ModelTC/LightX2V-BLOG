---
layout: post
title: "MAGI-2 Support in LightX2V: Long-Sequence Acceleration, End-to-End Optimization, and Multi-Platform Deployment"
author: "LightX2V Team, Ascend MindIE-SD Team, and BAAI FlagOS Team"
date: 2026-12-29
tags: [MAGI-2, Audio-Video Generation, Sparse Attention, Quantization, Multi-Platform Deployment]
---

**LightX2V** now provides full inference support for **[MAGI-2](https://huggingface.co/sand-ai/MAGI-2)**, covering end-to-end joint audio-video generation across **text-to-audio-video (T2AV)**, **first-frame image-to-audio-video (I2AV)**, and **multimodal reference generation**. Built-in output presets cover common configurations such as 540p at 12.5 fps and 720p at 25 fps across multiple aspect ratios, with both CLI launchers and an HTTP server ready for deployment.

Long-duration audio-video generation with MAGI-2 introduces several practical inference bottlenecks: quadratic attention cost over long multimodal token sequences, multi-head MoE routing and communication overhead, large model weight memory footprints, and diverse hardware deployment requirements. LightX2V addresses these challenges across four layers: H100 attention kernels, model-specific operator fusion and low-bit precision, distributed and memory scheduling, and unified multi-platform support.

---

## Dense and Sparse SageAttention2 Optimization for H100

During long-sequence MAGI-2 inference (such as 10-second to 30-second audio-video generation), attention dominates end-to-end latency. LightX2V ships two H100-optimized SageAttention2 implementations directly inside its built-in NVIDIA Triton kernel library (`lightx2v_kernel/nvidia/triton/`), requiring no modifications to external packages.

### Dense Sage2 and 8-GPU Wave-Aligned Load Balancing

- **Three-Warpgroup Shared KV Pipeline**: Implemented with Triton Gluon, the dense H100 kernel uses a warp-specialized design where three compute warpgroups (`BM=192`) share a single multi-stage K/V TMA pipeline driven by a dedicated load warp. This increases on-chip K/V reuse without adding cross-SM synchronization overhead while keeping zero register spills in the main loop.
- **In-Kernel Fusion and Tail-Wave Handling**: Smooth-K LSE correction and MAGI-2's per-head attention sink sigmoid gating are fused directly into the attention epilogue, avoiding extra memory passes and standalone kernels. When trailing query tokens form a low-occupancy partial wave at the end of the sequence, execution automatically switches to a Split-K path to eliminate tail-wave bubbles. On newer Triton versions (3.9+) with long sequences, the kernel also enables 2-CTA Cluster TMA Multicast and cross-iteration K-scale prefetching.
- **8-GPU Wave-Aligned Load Balancing**: Under 8-GPU Ulysses sequence parallelism, every rank receives the same theoretical workload, yet real-world execution often suffers from per-GPU frequency skew under power limits, stalling the subsequent `All-to-All` synchronization. LightX2V includes request-scoped online calibration that measures each GPU's per-wave execution rate (`ms/wave`), derives an identical deterministic integer-wave Q-prefix offload plan across all ranks, and transfers donor slices to faster helper GPUs over asynchronous P2P overlapped with local attention computation.

### Multimodal-Aware Sparse Sage2

For further acceleration on long sequences, LightX2V provides a block-sparse Sage2 implementation tailored to MAGI-2's multimodal token layout (supporting over 1M KV tokens, with 80% sparsity by default):

- **Modality Protection and Fixed-Budget Block Selection**: After the Ulysses sequence-to-head exchange, the selector reads the exact `[video, audio, text, references]` lengths of the request and always protects text, audio, reference blocks, and the final physical tile so semantic conditioning and audio-video alignment remain intact. For the much longer video segment, it reuses the Smooth-K mean to pool and score candidate tiles, selecting top-weighted KV blocks under a fixed sparsity budget.
- **Compact-Index Sparse Execution**: Each CTA consumes a compact list of selected KV tile indices inside a block-sparse H100 Gluon kernel, substantially reducing attention computation while preserving visual and temporal stability.

### Per-Step Denoising Speedup on H100

All measurements, including the **1.00×** baseline with the original Sage2 attention backend, come from LightX2V's optimized MAGI-2 inference pipeline. Each row reports the speedup for a single denoising step at the same video settings.

| Resolution | FPS | Video duration | Original Sage2 | Optimized Dense Sage2 | 80% sparsity | 95% sparsity |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 540p | 12.5 | 10 s | 1.00× | 1.11× | **1.55×** | 1.56× |
| 540p | 12.5 | 30 s | 1.00× | 1.17× | **2.76×** | 3.47× |
| 720p | 25 | 10 s | 1.00× | 1.18× | **3.12×** | 4.63× |
| 720p | 25 | 30 s | 1.00× | 1.37× | **4.81×** | 10.21× |

For 10-second clips at 540p, increasing sparsity from the default 80% to 95% changed the per-step speedup only slightly, from 1.55× to 1.56×. For 30-second clips at 720p and 25 fps, the speedup rose from **4.81×** to **10.21×**.

---

## MAGI-2 Operator Fusion and Low-Bit Precision

Beyond attention, LightX2V fuses frequent MAGI-2 backbone operations and provides hardware-matched precision presets:

- **mHC Residual Stream and Attention Pre/Post Fusion**: For MAGI-2's manifold-constrained hyper-connection (mHC) blocks, LightX2V provides fused `RMSNorm + projection` and fused `Sinkhorn + residual stream mixing` kernels. Around attention, QK RMSNorm, RoPE, and Ulysses head packing are fused into a single pre-exchange kernel, while output unpacking and per-head sigmoid gating are fused after the return exchange, cutting intermediate memory traffic and launch overhead.
- **Multi-Head MoE Fusion and Multi-Precision Presets**: LightX2V fuses ranked expert dispatch, SwiGLU7 activation, and FP8 quantization for MAGI-2's multi-head MoE layers. H100 configurations cover BF16 and FP8 (including FP8 quantization for both the DiT backbone and the Qwen3.5-27B text encoder). For 32 GB **RTX 5090** GPUs, in addition to BF16 and FP8 presets, LightX2V introduces native **NVFP4 dense attention** (with GQA and fused attention sinks) and row-major **NVFP4 grouped expert kernels** to lower VRAM usage and improve multi-GPU throughput.

---

## Parallelism, Memory Management, and Video Decoding

To fit diverse GPU memory capacities and interconnects, LightX2V coordinates parallel execution, memory movement, and decoding:

- **Combined SP + EP and Quantized Communication**: LightX2V combines Ulysses sequence parallelism (SP) with expert parallelism (EP), supporting `overlap_ep` compute-communication overlap and EP chunking (`ep_chunk_size`). Under tighter memory or interconnect budgets, it supports head-chunked pipelined attention (`sp_head_chunk`) and **FP8/FP4 quantized All-to-All exchanges** to cut cross-GPU transfer volume.
- **Streaming Checkpoints and Block-Level CPU Offload**: Checkpoint streaming avoids loading full weights up front, while block-level CPU offload works with configurable GPU-resident transformer blocks (`offload_resident_blocks`), pinned host memory, and asynchronous prefetching. `torch.compile` and CUDA Graph execution are also supported to reduce host scheduling overhead.
- **TurboVAE Parallel Window Decoding**: On the video decoding side, LightX2V supports TurboVAE with streaming parallel window decoding (`vae_decode_parallel`), lowering peak memory and decoding latency for long videos.

---

## Accelerating Short-Sequence Inference with GPU Weight Residency

With CPU offload, MAGI-2 streams a large volume of weights to the GPU at every denoising step. Short sequences require less computation per block but the same volume of transfers. The GPU can finish one block before the next block's weights arrive.

LightX2V keeps selected blocks' weights in GPU memory across steps and **distributes resident MoE blocks evenly** throughout the network. This breaks up long runs of offloaded blocks. While the GPU executes a resident block, LightX2V can prefetch the next offloaded block's weights.

The FP8 presets for 8 H100 GPUs keep **25 of 40 blocks** resident (all 4 multimodal blocks and 21 MoE blocks). Moving from 1 to 25 resident blocks cuts the number of blocks streamed per step **from 39 to 15**.

We measured speedups relative to the **one-block baseline** at 540p and 12.5 fps with dense Triton Sage2. Each configuration ran once after warmup with four T2AV denoising steps.

| Requested duration | Valid tokens | DiT denoising speedup | End-to-end speedup |
| --- | ---: | ---: | ---: |
| 10 s | 57,802 | **2.23×** | **1.66×** |
| 30 s | 171,566 | **1.06×** | **1.05×** |

The 30-second request had nearly three times as many tokens, giving the GPU more time to overlap computation with weight transfers even in the baseline. This helps explain why the shorter request benefited more from weight residency.

---

## MAGI-2 Acceleration on Ascend 950

On Ascend 950 NPUs, LightX2V uses MindIE-SD to accelerate expert execution and long-sequence attention.

- **Full-Path MHMoE Fusion** — MAGI-2's multi-head mixture of experts (MHMoE) routes each token independently in each head's subspace. Activating only a few experts per head lets model capacity grow without a proportional increase in computation per token. This fine-grained routing introduces many small operations that add scheduling overhead and memory traffic. MindIE-SD fuses operators in four stages across input preparation, routing, expert computation, and output processing. It uses head parallelism to distribute work across NPUs, overlaps communication with computation, and applies Cube–Vector fusion to reduce memory traffic and end-to-end latency.
- **EagleQBSA for Long-Sequence Attention** — EagleQBSA skips less relevant attention blocks and uses mixed precision for the remaining blocks. Sparse selection can amplify quantization error, so EagleQBSA exploits the spatial and temporal locality of video tokens. Queries and keys cluster within local blocks and use per-block INT8 for QKᵀ. Values are more dispersed and span a wider dynamic range, so EagleQBSA quantizes them to FP8 per channel. It also casts the softmax probabilities (P) to FP8 for the PV product. To accelerate softmax, the kernel transposes scores during transfer from the Cube unit to the Vector unit and replaces row-wise reductions with parallel pairwise reductions across multiple columns. A bitwise approximation speeds up FP16-to-FP8 conversion.

---

## Scaling Long-Sequence Inference with Context Parallelism Across H100 Nodes

[FlagOS](https://github.com/flagos-ai) uses **context parallelism (CP)** to split each sequence across two H100 nodes. Ulysses all-to-all traffic stays within each node, while MoE experts span all 16 GPUs. CP speeds up dense attention but leaves less computation to overlap with communication in other layers.

- **Cross-Node Dense Attention** — After the Ulysses exchange, each GPU keeps its queries local and gathers matching key and value heads from its peer in one collective. FlashAttention-3 (FA3) uses valid sequence lengths to exclude padding from the softmax. We reuse FA3's FP32 log-sum-exp output to preserve MAGI-2's learned attention sink without a dummy token or a full attention matrix.
- **Fewer MoE Exchanges** — Larger token chunks require fewer round trips to the experts. To make room, FlagOS keeps routed expert shards on the GPU and offloads shared-expert, head-split, and head-merge projection weights to pinned host memory. A copy stream prefetches the next layer's weights into alternating GPU buffers. CUDA events prevent premature reuse.

Across 30 matched I2AV requests, these optimizations cut total generation time by **21.5%** and reduced P95 latency **from 197 s to 153 s**. Both runs used the same **16 H100 GPUs** (`CP2/SP8/EP16`), inputs, and seeds. Each request generated a 10-second 720p video at 25 fps with BF16 precision and 16 denoising steps.

In a separate test on **Moore Threads S5000** with about 58,000 tokens, dense attention latency fell from **310–313 ms to about 27 ms**.

---

## Bringing MAGI-2 to More Accelerator Platforms

LightX2V separates hardware-specific code from the core inference engine through `lightx2v_platform`. Its **device abstractions** initialize accelerators and set up distributed communication. The inference engine uses common **operator interfaces** for attention, quantized matrix multiplication, normalization, and rotary position embeddings.

LightX2V's operator registries connect these interfaces to the active backend's native kernels. Shared templates handle weight loading and buffer management. This lets each backend optimize MAGI-2's attention and expert computation while reusing the model's denoising loop and scheduler.

LightX2V delivered day-0 support for MAGI-2 on **NVIDIA, Ascend, Moore Threads, Hygon, MetaX, Cambricon, and Biren** hardware. LightX2V also partnered with **BAAI** to enable MAGI-2 inference on **Kunlunxin and T-Head** accelerators through [FlagOS](https://github.com/flagos-ai).

| Hardware | Presets |
| --- | --- |
| H100 80 GB | [BF16 + FA3](https://github.com/ModelTC/LightX2V/blob/main/configs/magi2/h100/magi2_h100_8gpu_sp8_ep8_offload.json) · [FP8 + FA3](https://github.com/ModelTC/LightX2V/blob/main/configs/magi2/h100/magi2_h100_8gpu_sp8_ep8_fp8_offload.json) · [FP8 + Triton Sage2](https://github.com/ModelTC/LightX2V/blob/main/configs/magi2/h100/magi2_h100_8gpu_sp8_ep8_fp8_sage_attn2_triton.json) · [FP8 + Sparse Sage2](https://github.com/ModelTC/LightX2V/blob/main/configs/magi2/h100/magi2_h100_8gpu_sp8_ep8_fp8_sage_attn2_sparse.json) |
| RTX 5090 32 GB | [BF16](https://github.com/ModelTC/LightX2V/blob/main/configs/magi2/5090/magi2_5090_8gpu_sp8_ep8_bf16.json) · [FP8](https://github.com/ModelTC/LightX2V/blob/main/configs/magi2/5090/magi2_5090_8gpu_sp8_ep8_fp8.json) · [NVFP4 attention](https://github.com/ModelTC/LightX2V/blob/main/configs/magi2/5090/magi2_5090_8gpu_sp8_ep8_nvfp4.json) |
| Ascend 950 NPU | [MindIE](https://github.com/ModelTC/LightX2V/blob/main/configs/magi2/platforms/ascend_npu/magi2_npu_sp8_ep8_mindie.json) · [MindIE BF16](https://github.com/ModelTC/LightX2V/blob/main/configs/magi2/platforms/ascend_npu/magi2_npu_sp8_ep8_mindie_bf16.json) · [MindIE W8A8](https://github.com/ModelTC/LightX2V/blob/main/configs/magi2/platforms/ascend_npu/magi2_npu_sp8_ep8_mindie_w8a8.json) · [RainFusion BF16](https://github.com/ModelTC/LightX2V/blob/main/configs/magi2/platforms/ascend_npu/magi2_npu_sp8_ep8_mindie_rainfusion_bf16.json) · [RainFusion FP8](https://github.com/ModelTC/LightX2V/blob/main/configs/magi2/platforms/ascend_npu/magi2_npu_sp8_ep8_mindie_rainfusion_fp8.json) |
| Moore Threads S5000 | [BF16 offload](https://github.com/ModelTC/LightX2V/blob/main/configs/magi2/platforms/musa_s5000/magi2_8gpu_sp8_ep8_musa_offload.json) · [FP8](https://github.com/ModelTC/LightX2V/blob/main/configs/magi2/platforms/musa_s5000/magi2_8gpu_sp8_ep8_musa_fp8.json) · [FP8 offload](https://github.com/ModelTC/LightX2V/blob/main/configs/magi2/platforms/musa_s5000/magi2_8gpu_sp8_ep8_musa_fp8_offload.json) |
| Hygon BW1000 | [8 DCUs, BF16](https://github.com/ModelTC/LightX2V/blob/main/configs/magi2/platforms/hygon_bw1000/magi2_bw1000_8gpu_sp8_ep8_bf16.json) · [8 DCUs, resident service](https://github.com/ModelTC/LightX2V/blob/main/configs/magi2/platforms/hygon_bw1000/magi2_bw1000_8gpu_resident.json) · [16 DCUs, resident service](https://github.com/ModelTC/LightX2V/blob/main/configs/magi2/platforms/hygon_bw1000/magi2_bw1000_16gpu_resident.json) |
| MetaX C500 | [BF16](https://github.com/ModelTC/LightX2V/blob/main/configs/magi2/platforms/metax_c500/magi2_c500_16gpu_sp16_ep16_offload.json) |
| Cambricon MLU590 | [BF16 offload](https://github.com/ModelTC/LightX2V/blob/main/configs/magi2/platforms/mlu590/magi2_8gpu.json) |
| Biren BR166M | [540p / 12.5 fps](https://github.com/ModelTC/LightX2V/blob/main/configs/magi2/platforms/biren_br166m/magi2_biren_8gpu_sp8_ep8_540p_12p5hz.json) · [720p / 25 fps](https://github.com/ModelTC/LightX2V/blob/main/configs/magi2/platforms/biren_br166m/magi2_biren_8gpu_sp8_ep8_720p_25hz.json) |

---

## Progressive Resolution Inference Experiment

In a small T2AV experiment, we tested how much we could speed up 720p generation by doing most of the denoising at 540p. Each run produced a 10-second video with audio at 25 fps.

| Method | First pass (16 steps) | 720p refinement | End-to-end speedup |
| --- | --- | --- | ---: |
| Baseline | 720p at 25 fps | — | 1.00× |
| Super-resolution only | 540p at 25 fps | 4 steps at 25 fps | **1.63×** |
| Super-resolution + frame interpolation | 540p at 12.5 fps | 4 steps at 25 fps | **2.27×** |

For both progressive variants, we decoded the 540p video and used bilinear interpolation to resize each frame from 896 × 512 to 1280 × 720. For the 12.5 fps variant, we also used RIFE 4.26 to double the frame rate. We then re-encoded the video with the Wan2.2 VAE, added noise to the video and audio latents, and repeated steps 13–16 of the original schedule at 720p.

We measured each method once after warmup on 8 NVIDIA H100 GPUs using the same prompt and seed, FP8 weights, dense Triton Sage2, and 25 GPU-resident transformer blocks.

---

## Getting Started

All MAGI-2 inference code, launcher scripts, and platform presets are available in the [LightX2V repository](https://github.com/ModelTC/LightX2V) (see [`scripts/magi2/README.md`](https://github.com/ModelTC/LightX2V/blob/main/scripts/magi2/README.md) for weight downloads and per-platform commands). For 8-GPU NVIDIA setups (PyTorch 2.11+ and Triton 3.6+), you can pull the official Docker image directly:

```bash
docker pull lightx2v/lightx2v:261230-torch211-cu130
```

We thank the SandAI team for open-sourcing MAGI-2 and will continue to support both training-free and training-based optimizations for the model in LightX2V.
