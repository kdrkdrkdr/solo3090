# solo3090

**Gemma 4 31B on a single RTX 3090, about 37% faster than vLLM.**

solo3090 is an inference engine built for one job: serving Gemma 4 31B on a single 24 GB RTX 3090 as fast as the card allows.
It speaks the same OpenAI-compatible HTTP API as vLLM, so existing clients work unchanged.

| Benchmark: 177 translation requests, 101,840 prompt tokens | vLLM 0.32 | **solo3090** |
|---|---|---|
| Offline throughput | 513.9 tok/s | **705 tok/s** (+37%) |
| HTTP server (same client, same requests) | 512 tok/s | **690 tok/s** (+35%), 0 errors |
| Output quality (2,015 lines: empty / untranslated / name hits) | 2 / 10 / 568 | 1–3 / 6–14 / 567–569 (within vLLM's own run-to-run range) |
| Same input twice | — | identical output, 177 / 177 |

With short English prompts, where speculative decoding accepts more tokens, the engine reaches **1,029 tok/s**.

## Why it is faster

vLLM is general: it supports many models, GPUs and settings. solo3090 supports exactly one model on exactly one GPU type, with one fixed configuration, so every piece can be tuned for that case.

- **Custom CUDA kernels for sm_86.** All of the hot paths are hand-written CUDA (`csrc/`): the W4A8 matrix multiply (int4 weights × int8 activations), int4 KV-cache attention for decode and prefill, the output layer (int8 GEMV + softcap + argmax), fused glue ops with KV writes, and step-boundary ops. They are compiled to cubins and loaded directly through the CUDA driver API.
- **More memory for the KV cache.** Shared work buffers, one weight buffer and a smaller RoPE table free up VRAM, so the KV pool grows from 4,734 to 7,800 blocks. More requests fit at once (26 instead of 16) and requests are almost never preempted.
- **Smarter speculative decoding.** Gemma's MTP draft model proposes 3 tokens per step. The engine hands out verification rows by draft confidence instead of a fixed number per request.
- **Measured, not guessed.** Every change was profiled with Nsight Systems/Compute and checked twice: same input gives the same output, and translation quality stays within vLLM's own variation. The full log is in [`docs/stage2_progress.md`](docs/stage2_progress.md).

### The limit

The RTX 3090 runs at its power limit (about 340 W) for the whole run. In that regime, time = energy ÷ 340 W, and the matrix multiplies, which take two thirds of the time, are already at that wall. So on this benchmark (long Japanese prompts, average 1.6 of 3 draft tokens accepted), 1,000 tok/s is out of reach on this card without changing the power limit, which this project deliberately leaves alone.

## Requirements

- NVIDIA RTX 3090 (24 GB, sm_86). Nothing else should be using the GPU.
- Windows 11 (native, not WSL) or Linux.
- Python 3.12 and vLLM 0.32.0 with the included patch. vLLM is only used to borrow a few kernels and at startup; it does not run the model.
  - Windows: torch 2.11.0+cu130, the Windows build of vLLM 0.32.0
  - Linux: torch 2.13.0+cu132, vLLM 0.32.0
- To build the kernels: CUDA 12.8 `nvcc` (on Windows also Visual Studio 2019 build tools).

## Setup

**1. Install and patch vLLM**

```bash
pip install vllm==0.32.0          # on Windows: the Windows build of vLLM 0.32.0
python patches/vllm_0.32_windows/apply.py --check
python patches/vllm_0.32_windows/apply.py
```

**2. Build the CUDA kernels** (writes 6 cubins to `build/`)

```bash
bash tools/build_cubins.sh        # Linux
tools\build_cubins.bat            # Windows
```

**3. Prepare the model.** Weights are not included. They are made from Google's official checkpoints, with no calibration data (accept the Gemma terms on Hugging Face first):

```bash
huggingface-cli download google/gemma-4-31B-it-qat-w4a16-ct --local-dir models/gemma-4-31B-it-qat-w4a16-ct
huggingface-cli download google/gemma-4-31B-it-qat-q4_0-unquantized --local-dir models/gemma-4-31B-it-qat-q4_0-unquantized
huggingface-cli download google/gemma-4-31B-it-qat-q4_0-unquantized-assistant --local-dir models/gemma4-31b-mtp

python tools/model_prep/make_emb8.py models/gemma-4-31B-it-qat-w4a16-ct   # embedding -> int8
python tools/model_prep/make_rotdown.py --block 1024                       # down_proj: Hadamard rotation + int4
mv models/gemma-4-31B-it-qat-w4a16-ct-emb8-rotdown1024 models/gemma4-31b-w4a8
```

## Run

```bash
export VLLM_MARLIN_INPUT_DTYPE=int8 PYTHONUTF8=1
python -m solo3090.server          # http://127.0.0.1:8000, model name "gemma4-31b"
```

Then use any OpenAI-compatible client:

```bash
curl http://127.0.0.1:8000/v1/chat/completions -H "Content-Type: application/json" -d '{
  "model": "gemma4-31b",
  "messages": [{"role": "user", "content": "Translate to Korean: 今日はいい天気ですね。"}],
  "max_tokens": 128
}'
```

The first start takes a few extra minutes while Triton and CUDA graphs are compiled for your machine; later starts use the cache.

## Model format

| Part | Format |
|---|---|
| Linear layers (qkv, o, gate_up, down) | int4 weights (Google QAT, group 32) × int8 activations per token |
| down_proj | block Hadamard rotation (1024) baked into the weights, applied online to the input |
| Embedding = output layer | int8 per row + bf16 scale |
| KV cache | int4 per token and head, with a random Hadamard rotation before quantization |
| MTP draft model (4 layers) | bf16, output layer int8; reads the main model's KV cache |

The model has 60 layers (50 sliding-window, 10 global), a 262,144-token vocabulary and up to 8,192 tokens per request (prompt + output).

## Repository layout

| Path | What it is |
|---|---|
| `solo3090/server.py` | OpenAI-compatible HTTP server |
| `solo3090/engine.py`, `scheduler.py`, `kvcache.py` | engine loop, scheduler and KV block manager (vLLM-compatible behavior, prefix caching) |
| `solo3090/runner.py`, `forward.py`, `model.py`, `drafter.py` | batching, CUDA graphs, forward passes, weights, MTP drafter |
| `csrc/` | the CUDA kernels |
| `tests/` | comparisons against vLLM (outputs, schedules, layer-by-layer hashes, API) |
| `tools/`, `bench/` | kernel build, model prep, benchmarks, profiling helpers |
| `docs/` | design notes and the full optimization log (Korean) |
| `patches/` | the vLLM 0.32 patch |

## How it was built

1. **Stage 1: match vLLM exactly.** The engine was first written to reproduce vLLM's output token for token (177 / 177 identical requests), checked step by step against vLLM traces: schedules, block numbers and per-layer hashes.
2. **Stage 2: replace the hot paths.** Each vLLM kernel on the critical path was replaced by a custom CUDA kernel, one at a time, measuring before and after. From this stage on the goal is equal quality rather than identical tokens.

Every step, including the attempts that did not work, is written up in [`docs/stage2_progress.md`](docs/stage2_progress.md) (Korean).

## License

Apache License 2.0. See [LICENSE](LICENSE) and [NOTICE](NOTICE): parts are derived from [vLLM](https://github.com/vllm-project/vllm) (Apache-2.0) and the layout follows [nano-vllm](https://github.com/GeeeekExplorer/nano-vllm) (MIT). Gemma weights are subject to Google's Gemma terms of use.
