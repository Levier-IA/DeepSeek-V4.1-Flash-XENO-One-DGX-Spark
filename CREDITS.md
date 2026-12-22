# Credits

This repository is a recipe: scripts, a Dockerfile, and a patch series that run **DeepSeek-V4.1-Flash-1214** (`EXL3 1.7.1`, `mul1` codebook) on a **single NVIDIA DGX Spark (GB10, TP=1, 1.55 bpw + DSpark + Native CUDA Vision + 1M KV)** or across **two NVIDIA DGX Sparks (TP=2, 2.92 bpw)**. Its own work is licensed under the Apache License 2.0 ([`LICENSE`](LICENSE)); [`NOTICE`](NOTICE) carries the accompanying notices.

## Model and Weights

- **[DeepSeek](https://huggingface.co/deepseek-ai)**: DeepSeek-V4.1-Flash-1214, its DSpark draft blocks, its reference vision/inference code, and its unquantized Engram n-gram tables (shards 47 and 48 of `deepseek-ai/DeepSeek-V4.1-Flash-1214`, MIT).
- **[Mia's AI Lab](https://huggingface.co/Mia-AiLab)**: the `DeepSeek-V4.1-Flash-1214-One-DGX-Spark` & `DeepSeek-V4.1-Flash-1214-DERISKED-One-DGX-Spark` (1.55 bpw + DSpark + Vision) and `DeepSeek-V4.1-Flash-1214-EXL3-v3-2.9bpw` (2.92 bpw) EXL3 1.7.1 (`mul1`) quantizations served by this recipe (MIT).
- **[turboderp](https://github.com/turboderp-org)**: [ExLlamaV3](https://github.com/turboderp-org/exllamav3), the EXL3 quantization format (`mul1` codebook), and its quantizer (MIT).

## Engine, Memory, and Kernels

- **[TensorFold](https://github.com/ashhart/TensorFold)** by **Ash Hart ([ashhart](https://github.com/ashhart))** and the TensorFold contributors (Apache-2.0): the native Zig (`0.17.0`) `dsv41-serve` engine, CUDA kernels, display-carveout client, dual-rail RoCEv2 transport, and OpenAI/Anthropic-compatible server (`83b5b7f1`).
- **[bertholomus](https://github.com/bertholomus)**: [`spark-attic`](https://github.com/bertholomus/spark-attic), the GB10 display-carveout memory-lending daemon (`+2,044 MiB`) that makes fitting 1M KV + DSpark + Vision on a single DGX Spark possible.
- **[jayleaton](https://github.com/jayleaton)**: DeepSeek-V4.1 EXL3 integration and reference Triton AOT / RoPE asset tooling ([`jayleaton/deepseek-v41-tensorfold-spark`](https://github.com/jayleaton/deepseek-v41-tensorfold-spark)).
- **[Mia's AI Lab](https://github.com/MiaAI-Lab)**: the GB10 / DGX Spark CUDA & Zig optimization and single-Spark memory patch series (`zig/patches-upstream/0001`–`0102`) — including FP8 `QMMA.16832` `mul1` prefill, FP8 E4M3 routed experts, full-vocab graphed Markov-Gumbel DSpark drafting, `W=3→J=2` draft compaction, `KV_SPLIT=0` replicated compressed MLA KV, Engram WKV sharding & NVMe APST keepalive, `spark-attic` extra-buffer placement, lazy Markov host mirror, stream/scores scratch aliasing, VMM-backed sparse FP32 RoPE tables, native embedded streaming BF16 CUDA Vision, HTTP/SSE logprobs, adaptive prefill chunking, and 5-state unified memory guard.

## Recipe Scripts and Validation Tools

- **[Mia's AI Lab](https://github.com/MiaAI-Lab)**: `start.sh`, `stop.sh`, `scripts/prepare-tp1.sh`, `scripts/config.sh`, `scripts/prepare.sh`, `scripts/generate_assets.sh`, `scripts/memguard.sh`, `scripts/fleet-doctor.py`, `scripts/qualify.sh`, `tools/exact.py`, `tools/compare_quality.py`, `tools/compare_hard.py`, and `tools/vision/vision_encoder.py` (adapted from [DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks), [DeepSeek-V4.1-Flash-1214-4x-DGX-Sparks](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-4x-DGX-Sparks), and [GLM-5.3-Flash-EXL3-2x-DGX-Sparks-TensorFold](https://github.com/MiaAI-Lab/GLM-5.3-Flash-EXL3-2x-DGX-Sparks-TensorFold)).
- **webzone**: dual PCIe ConnectX-7 twin-rail RoCE detection in `scripts/nodes.sh`.
- **[Alexbob0](https://github.com/Alexbob0)**: SSH hostname worker support and `tools/end_of_turn.py`.
- **john**: per-rank rendezvous addressing.
- **[SvangenStudios](https://github.com/SvangenStudios)**: `stop.sh` exit status handling and `tools/validate.py` checks.
- **[yume-arasaki](https://github.com/yume-arasaki)**: `tools/bench.py` port default resolution.
- **Eduardo Florencio ([eduffd](https://github.com/eduffd))**: `tools/anthropiccheck.py`.

## Hardware and Base Container

- **[NVIDIA](https://www.nvidia.com)**: DGX Spark / GB10 hardware and the `nvcr.io/nvidia/pytorch:26.07-py3` base container (CUDA, NCCL, cuBLAS; under NVIDIA's container license).
