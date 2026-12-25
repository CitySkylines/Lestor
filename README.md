# Lestor

Source code for **"Lestor: Lossless LLM Storage with Tensor-Centric Data Reduction and Selective DPU Offloading"**.

**Lestor** is a lossless data reduction system for Large Language Model (LLM) storage that co-designs a tensor-centric reduction stack with selective hardware offloading on heterogeneous CPU–DPU architectures. By jointly exploiting hierarchical tensor layouts, cross-model weight stability, and deterministic tensor topology, Lestor minimizes both intra- and inter-tensor redundancy across a base model and its fine-tuned variants while resolving the semantic mismatch between tensor structures and byte-oriented deduplication. To alleviate compute–I/O contention on the host critical path, Lestor orchestrates an asynchronous batched pipeline that offloads compute-intensive hashing and lossless compression to an NVIDIA BlueField-2 Data Processing Unit (DPU) via DOCA 2.6, enabling verified, byte-exact reconstruction of BF16 Safetensors shards.

- **Hierarchical Tensor-Defined Chunking (`HTDC`)**: Confines variable-size chunking strictly within tensor boundaries at BF16 weight granularity, deriving primary exponent and fallback sign-mantissa cut points via AVX-512 extremum scans to eliminate intra- and inter-tensor misalignments.
- **Frozen Weight Reordering (`FWR`)**: Profiles cross-model weight stability across a model family and constructs a stable, invertible permutation that consolidates unchanged weights into contiguous, reduction-friendly regions.
- **Deterministic Delta Compression (`DDC`)**: Leverages consistent tensor topology to deterministically pair unique variant chunks with aligned base-tensor windows without resemblance search, applying AVX-512 XOR delta encoding and field-level exponent/sign-mantissa decomposition prior to compression.
- **Selective DPU Offloading (`SPP` & `APO`)**: Retains tensor-centric processing and storage I/O on the host CPU while asynchronously offloading batched SHA-256 fingerprinting and raw DEFLATE (de)compression to the BlueField-2 DPU over DOCA Comm Channel and DMA.

## Code Organization

| Paper Component / Stage | Source Files | Key Functions / Classes |
| --- | --- | --- |
| **HTDC** | [tensorcdc_chunking.cpp](host/src/chunking/tensorcdc_chunking.cpp), [avx_chunking_common.cpp](host/src/chunking/avx_chunking_common.cpp) | `Tensorcdc_Chunking::find_cutpoint()`, `find_max_bf16_avx512()`, `range_scan_geq_bf16_avx512()` |
| **FWR** | [freeze_mask.cpp](host/src/chunking/freeze_mask.cpp), [perm_layout.cpp](host/src/chunking/perm_layout.cpp) | `perm_pass1()`, `fm_accumulate_counts_u16()`, `perm_transform_tensor()`, `PiXfPool` |
| **DDC** | [tensor_index.cpp](host/src/index/tensor_index.cpp), [benchmark.cpp](host/src/benchmark.cpp), [tools.cpp](host/src/tools/tools.cpp) | `TensorIndex::link_base_tensor()`, `prepare_chunk()`, `XOR_avx512()`, `split_bf16_avx512()` |
| **SPP & APO** | [chunking_common.cpp](host/src/chunking/chunking_common.cpp), [benchmark.cpp](host/src/benchmark.cpp), [host/src/init.cpp](host/src/init.cpp), [dpu_main.cpp](dpu/src/dpu_main.cpp), [dpu_hashing.cpp](dpu/src/hashing/dpu_hashing.cpp), [dpu_dma.cpp](dpu/src/dma/dpu_dma.cpp), [dpu_compress.cpp](dpu/src/compression/dpu_compress.cpp) | `create_chunk()`, `deduplicate()`, `store_chunks()`, `dpu_hasher()`, `dpu_compresser()`, `sha_create_batch()`, `dpu_compress_batch()` |
| **Store & Manifest** | [packfile.cpp](host/src/index/packfile.cpp), [manifest.cpp](host/src/index/manifest.cpp) | `PackWriter`, `PackReader`, `manifest_write()`, `manifest_load()`, `manifest_compare()` |
| **Restore & Verify** | [benchmark.cpp](host/src/benchmark.cpp), [perm_layout.cpp](host/src/chunking/perm_layout.cpp), [dpu_main.cpp](dpu/src/dpu_main.cpp), [tools.cpp](host/src/tools/tools.cpp) | `RestoreCache`, `restore_stream()`, `RestoreWriter`, `perm_restore_tensor_compute()`, `dpu_decompresser()`, `check_files_equal()` |

## Requirements

| Component | Requirements |
| --- | --- |
| Both systems | Linux, CMake `>= 3.25`, C++17 compiler, NVIDIA DOCA `2.6` |
| Host | x86-64 CPU with `AVX-512F`, `AVX-512BW`, and `AVX-512VL`; `zlib`; `nlohmann/json` |
| DPU | NVIDIA BlueField-2 (AArch64 Linux, **DPU mode**) with Comm Channel, DMA, SHA-256, and DEFLATE support |

Both processes require DOCA device and DMA access permissions. On the host, reserve sufficient memory for two 2 GiB DMA rings alongside base tensors, permutation masks, and restore buffers, as well as disk capacity for both the packed store and the restored shards.

## Build

Run the corresponding commands from the repository root on each machine:

**Host (x86-64)**

```sh
cmake -S host -B host/build -DCMAKE_BUILD_TYPE=Release
cmake --build host/build --parallel
```

**DPU (BlueField-2 AArch64)**

```sh
cmake -S dpu -B dpu/build -DCMAKE_BUILD_TYPE=Release
cmake --build dpu/build --parallel
```

Pass `-DDOCA_ROOT=/path/to/doca` to override `/opt/mellanox/doca`, and `-DJSON_INCLUDE_DIR=/path/to/include` on the host if `nlohmann/json.hpp` resides outside standard include paths. Build both binaries from the same source tree to preserve wire-protocol compatibility.

## Input and Configuration

Supply BF16 `.safetensors` weights locally on the host and keep them unmodified throughout the run. Lestor reads `.safetensors` shards in each model directory in lexicographical filename order and ignores all other files.

The `.conf` file requires six `key=value` entries (full-line `#` comments only; inline `#` comments are not supported):

| Key | Value | Description |
| --- | --- | --- |
| `chunking_algo` | `tensorcdc` | Selects `HTDC` chunking. |
| `hashing_algo` | `sha256` | Selects DPU hardware SHA-256 hashing. |
| `simd_mode` | `avx512` | Selects AVX-512 host kernels. |
| `ram_avg_block_size` | Even integer `> 256` | Target chunk size in bytes (`HTDC` window = `ram_avg_block_size - 256`). |
| `ram_max_block_size` | Positive even integer | Maximum chunk size in bytes (clamped to `2 MiB - 8 KiB` for per-plane compression headroom). |
| `models_to_process` | Path | Model list file (relative paths resolve against the `.conf` directory). |

In the model list, specify the base model on the first line followed by one variant per line (blank and `#`-prefixed lines are ignored). The first `/` in a model name maps to `_` under `<dataset-root>` (e.g., `Qwen/Qwen3-0.6B-Base` → `Qwen_Qwen3-0.6B-Base`).

The supplied [host/config/tensorcdc512.conf](host/config/tensorcdc512.conf) (1 MiB target chunk size) references [host/config/Qwen3-0.6B-models.txt](host/config/Qwen3-0.6B-models.txt) and expects:

```text
weights/
├── Qwen_Qwen3-0.6B-Base/model.safetensors
├── Qwen_Qwen3-0.6B/model.safetensors
├── Qwen_Qwen3-0.6B-MLX-bf16/model.safetensors
├── Qwen_Qwen3-Embedding-0.6B/model.safetensors
└── Qwen_Qwen3-Reranker-0.6B/model.safetensors
```

Multi-shard checkpoints (e.g., `model-00001-of-00004.safetensors`, ...) are processed automatically in lexicographical filename order.

## Run

Identify the BlueField-2 PCI addresses on both machines via `lspci | grep -i mellanox` (`bb:dd.f` format) and verify that the card is configured in DPU mode.

**1. Start the DPU** and wait for `Waiting for Lestor host.`:

```sh
export LESTOR_DPU_PCI='<dpu-pci>'
export LESTOR_DPU_REP='<host-function-pci>'
./dpu/build/lestor_dpu
```

**2. Start the host** with two separate, empty (or non-existent) output directories outside the input weight directories:

```sh
export LESTOR_HOST_PCI='<host-function-pci>'
export LESTOR_DEDUP_PATH="$PWD/deduplicated"
export LESTOR_RESTORE_PATH="$PWD/restored"
export LESTOR_RESTORE_FROM_MANIFEST=1
export LESTOR_VERIFY=1
./host/build/lestor_host "$PWD/weights" host/config/tensorcdc512.conf
```

## Third-Party Code

- The host chunking framework is adapted from [WASL DedupBench](https://github.com/UWASL/dedup-bench).
- The DOCA host/DPU integration includes code adapted from NVIDIA DOCA samples.
- The lock-free ring slot queue uses [Erik Rigtorp's MPMCQueue](host/include/rigtorp/MPMCQueue.h).
