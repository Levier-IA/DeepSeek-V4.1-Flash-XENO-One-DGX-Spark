# DeepSeek-V4.1-Flash-1214 (DERISKED, 1.55 bpw) — XENO on One DGX Spark (GB10)

[![CI](https://github.com/Levier-IA/DeepSeek-V4.1-Flash-XENO-One-DGX-Spark/actions/workflows/ci.yml/badge.svg)](https://github.com/Levier-IA/DeepSeek-V4.1-Flash-XENO-One-DGX-Spark/actions/workflows/ci.yml)
[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)
[![Weights: Hugging Face](https://img.shields.io/badge/🤗_Weights-DERISKED--One--Spark--XENO-yellow.svg)](https://huggingface.co/Levier-IA/DeepSeek-V4.1-Flash-1214-DERISKED-One-Spark-XENO)
[![Hardware: 1× DGX Spark GB10](https://img.shields.io/badge/hardware-1×_DGX_Spark_GB10_(sm__121)-76b900.svg)](#certified-gb10-benchmarks)

**Turnkey single-node deployment of [`DeepSeek-V4.1-Flash-1214`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) (`1.55 bpw` EXL3 `DERISKED`, `512K` context headless / `1M` with `spark-attic`) on a single NVIDIA DGX Spark (GB10 `sm_121`, `121.69 GiB` unified LPDDR5X)** with bit-exact lossless **XENO** codecs (`XNT1 mode 3` `v7e4` + `XNF8 v1.1` 16-thread persistent-pool MT scatter), VMM paged RoPE (`0085`), native streaming CUDA Vision (`0086`), and `O_TMPFILE` zero-`Shmem` decoding.

> **Sibling repositories / Dépôts liés :**
> - **2× DGX Sparks (`TP=2`, `2.92 bpw`, `1M` ctx + 4-slot `SELFWRITE` Sidecar):** [`Levier-IA/DeepSeek-V4.1-Flash-XENO-2x-DGX-Sparks`](https://github.com/Levier-IA/DeepSeek-V4.1-Flash-XENO-2x-DGX-Sparks) · [`HF 2× Sparks`](https://huggingface.co/Levier-IA/DeepSeek-V4.1-Flash-1214-DERISKED-XENO)
> - **Companion Lead/Team model (`Mode A Dual-Spark`):** [`Levier-IA/Qwen4-35B-XENO-DGX-Spark`](https://github.com/Levier-IA/Qwen4-35B-XENO-DGX-Spark) · [`HF Qwen4-35B-A3B-XENO-v7e4`](https://huggingface.co/Levier-IA/Qwen4-35B-A3B-XENO-v7e4)
> - **Upstream single-Spark engine base:** [`MiaAI-Lab/DeepSeek-V4.1-Flash-1214-One-DGX-Spark`](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-One-DGX-Spark) · [`ashhart/TensorFold`](https://github.com/ashhart/TensorFold) · [`bahira/xeno`](https://github.com/bahira/xeno)

![DeepSeek-V4.1-Flash-1214 1.55 bpw XENO on One DGX Spark](benchmarks/hero_onespark_xeno_gb10.png)

---

## Certified GB10 Benchmarks (Live under Mode A Dual-Spark Load)

Measured directly on headless `1× DGX Spark` (`ATTIC=0`, `CONTEXT=524288`, `POOL_TOKENS=524288`, `VISION_NATIVE=1`, `DRAFTS=1`, `T=0`, thinking OFF) while the sibling Spark simultaneously served `Qwen4-35B-A3B-XENO-v7e4`:

| Metric | Value | Notes |
|---|---:|---|
| **Prefill `2K` / `8K` / `32K`** | **`1,064.25` / `1,571.96` / `1,633.95 tok/s`** | TTFT `1.90 / 5.01 / 19.23 s` |
| **Single-stream Decode (`C=1`)** | **`33.51 tok/s`** (`34.47` multi) | TTFT `0.33 s`, draft accept **`53.8%`** |
| **Multi-stream Decode (`C=2` / `C=4`)** | **`52.12` / `75.17 tok/s`** | `0` errors across all runs |
| **Combined Mode A Dual-Spark** | **`79.72`** (`C=1+1`) / **`274.62 tok/s`** (`Q8+D4`) | `Qwen4 C=8 (199.45)` + `DSV41 C=4 (75.17)` |
| **Smoke / Tool JSON / Vision CUDA** | **PASS / PASS / PASS** | `64×64` red PNG → `"Red"` (`9.084 s`) |
| **UMA Headroom (`34` samples)** | `3.68` pre / `1.32` min / `4.82 GiB` post | `max Shmem 182.1 MiB`, `0` OOM, `0` restarts |

Full sanitized receipt: [`benchmarks/certified_onespark_xeno_bench.json`](benchmarks/certified_onespark_xeno_bench.json).

---

## Lossless XENO Compression (`-37.66 GB`, `0` Mismatches)

### 1. BF16 Weights — `XNT1 mode 3` (`v7e4`)
| Shard | Raw Bytes | `.xnt` Bytes | Saved | Ratio | Tensors | Mismatches |
|---|---:|---:|---:|---:|---:|---:|
| `native.safetensors.xnt` | `1,642,295,120 B` | `1,143,238,909 B` | `499.06 MB` | `69.61%` | `542` (`49` BF16) | **`0`** |
| `vision.safetensors.xnt` | `970,631,352 B` | `644,192,608 B` | `326.44 MB` | `66.37%` | `309` (`131` BF16) | **`0`** |
| `mtp-native.safetensors.xnt` | `148,221,040 B` | `126,132,270 B` | `22.09 MB` | `85.10%` | `44` (`1` BF16) | **`0`** |
| **Total** | **`2.761 GB`** | **`1.914 GB`** | **`847.58 MB`** | **`69.30%`** | **`895`** | **`0`** |

Report: [`benchmarks/xnt_pack_report.json`](benchmarks/xnt_pack_report.json).

### 2. FP8 E4M3 + UE8M0 Engram Tables — `XNF8 v1.1` (`r0of1` merged)
- **`engram-l1-r0of1.xnf8`**: `82,969,446,400 B` (`81.84%` of `101,377,632,448 B`, `384,006,168` rows)
- **`engram-l14-r0of1.xnf8`**: `82,975,507,968 B` (`81.85%` of `101,380,408,144 B`, `384,016,682` rows)
- **Total saved**: **`-36.81 GB`** (`202.76 GB → 165.94 GB`), `512 B` `O_DIRECT` aligned, CRC32C.
- **16-thread persistent-pool MT scatter (`xnf8_scatter_rows_mt`)**: **`0.39 → 4.60 GB/s` (`11.87×`)** on GB10 `aarch64` NEON.
- **Zero-download `TP=2 → TP=1` merge**: `xeno-xnf8 merge` combines `r0of2.xnf8` + `r1of2.xnf8` (handling odd 64-row split boundaries) with zero HF re-download:
  ```bash
  gcc -O3 -std=c99 -Wall -Wextra -Werror -Ixeno/core xeno/cli/xeno_xnf8.c xeno/core/xeno_fp8.c -o xeno-xnf8 -lpthread
  ./xeno-xnf8 merge --r0 engram-l1-r0of2.xnf8 --r1 engram-l1-r1of2.xnf8 --out engram-l1-r0of1.xnf8 --verify
  ./xeno-xnf8 merge --r0 engram-l14-r0of2.xnf8 --r1 engram-l14-r1of2.xnf8 --out engram-l14-r0of1.xnf8 --verify
  ```

---

## Quick Start

1. Copy the config template and point `MODEL_DIR` at your downloaded `Levier-IA/DeepSeek-V4.1-Flash-1214-DERISKED-One-Spark-XENO` directory:
   ```bash
   cp scripts/local.sh.example scripts/local.sh
   ```
2. Apply [`patches/onespark_dsv41_xeno.patch`](patches/onespark_dsv41_xeno.patch) on top of `TensorFold @ 83b5b7f1` + `One-DGX-Spark` patches `0001..0102` and build `tensorfold-dsv41:levier-onespark-xeno-v1`.
3. Launch headless (`512K` context, `ATTIC=0`, no `sudo` needed):
   ```bash
   ./start-xeno.sh
   ```
   *(Set `ATTIC=1 CONTEXT=1048576 POOL_TOKENS=1048576` in `scripts/local.sh` if `spark-attic` is enabled.)*

### Pairing with `MiaAI-Lab/omp-persistent-mode` (Mode A Dual-Spark)
Run this `1.55 bpw` DeepSeek model as the **Lead Agent** (`512K` ctx, `effort: high/xhigh/max`, dedicated KV cache) and pair it with [`Levier-IA/Qwen4-35B-A3B-XENO-v7e4`](https://huggingface.co/Levier-IA/Qwen4-35B-A3B-XENO-v7e4) on a second Spark as `teamModel` (`4` parallel read-only specialists + cross-family reviewer, `111–199.5 tok/s`, zero cache eviction):
```bash
omp plugin install github:MiaAI-Lab/omp-persistent-mode
omp plugin config set omp-persistent-mode teamModel spark1/Qwen4-35B-A3B-XENO-v7e4
omp plugin config set omp-persistent-mode maxParallelAgents 4
```

---

## Résumé Français

**`DeepSeek-V4.1-Flash-XENO-One-DGX-Spark`** déploie `DeepSeek-V4.1-Flash-1214` (`1.55 bpw` EXL3 `DERISKED`) sur **1 seul NVIDIA DGX Spark (GB10 `sm_121`)** avec **`512K` de contexte sans `spark-attic` (`ATTIC=0`)** — ou **`1M` avec `spark-attic`** — compression sans perte **`XNT1 v7e4` + `XNF8 v1.1`** (`-37,66 Go`, `0` erreur), Vision CUDA native (`0086`) et décodage `O_TMPFILE` zéro-`Shmem` (`max 182,1 MiB`).

- **Prefill** : `1 064 / 1 572 / 1 634 tok/s` (`2K / 8K / 32K`)
- **Decode** : `33,51 tok/s` (`C=1`) · `52,12 tok/s` (`C=2`) · **`75,17 tok/s`** (`C=4`)
- **Mode A Dual-Spark** (avec `Qwen4-35B-A3B-XENO-v7e4` sur un 2ᵉ Spark) : **`274,62 tok/s` combinés** (`Q8+D4`, idéal avec `MiaAI-Lab/omp-persistent-mode`).
- **Fusion locale `TP=2 → TP=1`** : `xeno-xnf8 merge` reconstruit `engram-l{1,14}-r0of1.xnf8` à partir des shards `r0of2`/`r1of2` sans re-téléchargement.

## License
- Recipe scripts, XENO patches, benchmarks & docs: **Apache-2.0** ([`LICENSE`](LICENSE), [`NOTICE`](NOTICE)).
- Base weights & Engram tables: **MIT** (`deepseek-ai/DeepSeek-V4.1-Flash-1214` / `Mia-AiLab`).
