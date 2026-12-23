import pypandoc

readme = r"""# FerroServe

A lightweight, CPU-based LLM inference server built in Rust using Candle and Qwen2. FerroServe explores efficient model inference through quantization, KV caching, request scheduling, batched execution, and streaming generation.

## Features

- **Rust-based inference server** built with Axum and Tokio.
- **Quantized model inference** using GGUF Qwen2 models, including Q4_K_M and Q8_0.
- **Per-sequence KV caching** to maintain inference state independently for concurrent requests.
- **Batched prefill and decoding** for multiple admitted requests.
- **Request scheduling** with a collection window for concurrent requests.
- **HTTP text generation** through a standard generation endpoint.
- **Streaming generation** through Server-Sent Events (SSE).
- **CPU execution** without requiring a dedicated GPU.

## Architecture

```text
Client Requests
      |
      v
   Axum API
      |
      v
 Request Scheduler
      |
      v
 Batch Admission
      |
      v
 Batched Prefill
      |
      v
 Autoregressive Decode
      |
      v
 Per-Sequence KV Cache
      |
      v
 Generated Tokens
      |
      v
 HTTP Response / SSE Stream
```

## Technology Stack

- Rust
- Tokio
- Axum
- Candle
- Tokenizers
- Qwen2-0.5B-Instruct
- GGUF quantization
- Server-Sent Events (SSE)

## Benchmark Results

Measured with the Qwen2-0.5B-Instruct Q4_K_M model on a system with an Intel Core i7-1255U processor and approximately 16 GB RAM.

### FerroServe — Release Build

| Metric | Result |
|---|---:|
| Average throughput | 7.956 tokens/sec |
| TTFT across trials | 827–1410 ms |
| p50 inter-token latency | 74.05 ms |
| p95 inter-token latency | 124.06 ms |
| Peak sampled memory | 492 MB |

The results above are from three trials, each generating 20 tokens using the streaming endpoint. The release build was run with native CPU target optimizations:

```powershell
$env:RUSTFLAGS="-C target-cpu=native"
cargo run --release
```

### Runtime Comparison

| Runtime | Model precision | Measured throughput |
|---|---|---:|
| FerroServe | Q4_K_M | 7.956 tokens/sec |
| Hugging Face Transformers | FP32 | 3.196 tokens/sec |
| llama.cpp | Q4_K_M | 18.22 tokens/sec |

**Comparison caveat:** These measurements are indicative, not a perfectly controlled benchmark. The runtimes used different model precisions and benchmark paths, and prompt/measurement configurations were not identical. They should not be interpreted as a definitive head-to-head performance ranking.

## API

The server currently exposes these endpoints:

| Endpoint | Purpose |
|---|---|
| `/generate` | Standard text generation |
| `/generate/stream` | Streaming text generation using Server-Sent Events (SSE) |

The exact request and response schemas should be documented from the current API implementation.

## Running

From the project directory, run the optimized release build:

```powershell
$env:RUSTFLAGS="-C target-cpu=native"
cargo run --release
```

Ensure the required model and tokenizer files are available at the paths configured by the project before starting the server.

## Engineering Focus

FerroServe is an exploration of the systems concepts involved in LLM inference:

1. Loading and running quantized language models.
2. Prefill and autoregressive token decoding.
3. Managing KV cache state per sequence.
4. Scheduling concurrent inference requests.
5. Batching prefill and decode operations.
6. Streaming generated output to clients.
7. Measuring CPU inference latency, throughput, and memory use.

## Future Work

- Reduce time-to-first-token (TTFT).
- Improve token-generation throughput.
- Optimize KV-cache memory usage.
- Explore more advanced scheduling and batching strategies.

## Author

**Twinkle Pal**

GitHub: [twnkl2713](https://github.com/twnkl2713)
"""

output_path = "/mnt/data/README.md"
pypandoc.convert_text(readme, "md", format="md", outputfile=output_path, extra_args=["--standalone"])
print(f"Created: {output_path}")
