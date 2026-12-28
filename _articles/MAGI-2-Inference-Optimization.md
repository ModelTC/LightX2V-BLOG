---
layout: post
title: "MAGI-2 Support in LightX2V: Long-Sequence Acceleration, End-to-End Optimization, and Multi-Platform Deployment"
author: "LightX2V Team and Ascend MindIE-SD Team"
date: 2026-12-28
tags: [MAGI-2, Audio-Video Generation, Sparse Attention, Quantization, Multi-Platform Deployment]
---

**LightX2V** now provides full inference support for **MAGI-2**, covering end-to-end joint audio-video generation across **text-to-audio-video (T2AV)**, **first-frame image-to-audio-video (I2AV)**, and **multimodal reference generation**. Built-in output presets cover common configurations such as 540p at 12.5 fps and 720p at 25 fps across multiple aspect ratios, with both CLI launchers and an HTTP server ready for deployment.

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

## GPU Weight Residency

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

### Four-Stage Fusion Across the MHMoE Pipeline

MAGI-2's multi-head mixture of experts (MHMoE) splits each token's representation into subspaces and routes each head independently. Each head activates only a small subset of experts, so model capacity can grow without a proportional increase in computation per token. This fine-grained routing also creates many small operations. Running them separately adds scheduling overhead and requires repeated reads and writes of intermediate results.

MindIE-SD fuses operators in four stages across the MHMoE pipeline, from input preparation through routing and expert computation to output processing. It uses **head parallelism** to distribute work across Ascend 950 NPUs and overlaps communication with computation. Within each NPU, **Cube–Vector fusion** coordinates matrix and vector operations. Together, these techniques reduce redundant memory traffic and lower end-to-end latency.

### EagleQBSA for Long-Sequence Attention

Higher resolutions and longer videos increase the number of query–key pairs in dense attention. MindIE-SD's EagleQBSA combines **block sparsity** with **mixed-precision quantization** to skip less relevant attention blocks and accelerate matrix multiplication on the remaining blocks.

Sparse block selection can amplify quantization error. EagleQBSA exploits the spatial and temporal locality of video tokens to choose how it quantizes each operand.

- **Queries and keys (Q, K)** tend to cluster within local blocks, so EagleQBSA quantizes them to **INT8 per block** for the QKᵀ product.
- **Values (V)** are more dispersed and span a wider dynamic range. EagleQBSA quantizes them to **FP8 per channel** and converts the softmax probabilities (P) to FP8 for the PV product.

To keep softmax from becoming a bottleneck, EagleQBSA transposes attention scores as they move from the Cube unit to the Vector unit. It replaces row-wise reductions with pairwise reductions across multiple columns in parallel. Bitwise operations approximate the FP16-to-FP8 conversion, reducing the cost of preparing P for the PV product.

---

## Unified Multi-Platform Support

Through the unified platform abstraction layer (`lightx2v_platform`) and hardware-specific presets under `configs/magi2/platforms/`, LightX2V supports MAGI-2 inference across **seven accelerator platforms**:

| Platform | Key Backend Integration & Presets |
| --- | --- |
| **NVIDIA (H100 / RTX 5090)** | FA3, dense/sparse Triton Sage2, BF16/FP8 presets on H100; BF16/FP8 and NVFP4 attention & grouped MoE on RTX 5090, with prebuilt Docker image support |
| **Ascend 950 NPU** | MindIE-SD fused multi-head MoE (`BF16`, `W8A8`, `MXFP8`, `MXFP4`), MindIE & RainFusion BF16/FP8 presets, fast checkpoint reader, and offline quantized weight loading |
| **Moore Threads S5000 (MUSA)** | MUSA kernels, offline per-channel FP8 weight loading, BF16/FP8 block offload presets, and TurboVAE integration |
| **Hygon BW1000 (DCU)** | Custom attention, transport, MoE, and offload paths, with 8-DCU BF16 and 8/16-DCU resident service presets |
| **MetaX C500** | 16-GPU SP16+EP16 topology, mcTLASS MoE kernels, custom attention mesh, and block offload |
| **Cambricon MLU590** | MLU FlashAttention, grouped MoE, packed expert weights, `safetensors` prefetching, and staged block offload |
| **Biren BR166M (SUPA)** | 8-GPU SP8+EP8 inference, SUPA-specific kernels, TurboVAE integration, and 540p/12.5fps & 720p/25fps presets |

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

We welcome feedback and contributions from the community as we continue to expand model coverage and hardware support in LightX2V.
