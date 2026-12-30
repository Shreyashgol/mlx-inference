# inference-engineering

Hands-on labs and scripts for LLM inference engineering—covering KV cache sizing, quantization, memory bandwidth, roofline modeling, concurrency, continuous batching, prefill/decode scaling, and speculative decoding.

## Requirements

- Python `>=3.11` (managed with `uv`)
- `httpx` (required for server benchmark scripts)
- Local OpenAI-compatible inference server (e.g., `mlx_lm.server` on `127.0.0.1:8080` or `8081`) for live benchmark scripts

## Setup

```bash
uv sync
```

## Scripts & Labs

| Script | Topic |
| --- | --- |
| `benchmark.py` | Streaming latency and throughput benchmark |
| `kv_cache_calculator.py` | KV cache memory calculator |
| `kv_quantization.py` | KV cache size across FP16, BF16, INT8, INT4 |
| `memory_bandwidth.py` | Memory transfer time estimation |
| `roofline.py` | Roofline performance ceiling calculation |
| `lab06_concurrency.py` | Concurrent request benchmarking |
| `lab07_concurrency_saturation.py` | Concurrency saturation testing |
| `lab08_continuous_batching.py` | Continuous batching simulation |
| `lab08_batching_comparison.py` | Static vs. continuous batching comparison |
| `lab09_prefill_decode.py` | Prefill scaling across prompt lengths |
| `lab09-b_prefill_decode.py` | Decode scaling across output lengths |
| `lab10_speculative_simulation.py` | Speculative decoding speedup simulation |
| `lab10_speculative_benchmark.py` | Speculative decoding live benchmark |

## Usage

Run any standalone calculation or simulation directly:

```bash
uv run python kv_cache_calculator.py
```

For live benchmark scripts, start your local inference server first, then run:

```bash
uv run python benchmark.py
```
