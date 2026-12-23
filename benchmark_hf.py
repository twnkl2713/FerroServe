import time
import statistics
import threading
import torch
import psutil
from transformers import AutoTokenizer, AutoModelForCausalLM
from transformers.generation.streamers import BaseStreamer

MODEL_DIR = r"models/Qwen2-0.5B-Instruct"
PROMPT = (
    "Explain the difference between machine learning and deep learning. "
    "Describe how neural networks learn through training, and give one "
    "practical real-world application of each."
)
MAX_NEW_TOKENS = 20
WARMUP_TOKENS = 5
TRIALS = 3


class TimingStreamer(BaseStreamer):
    def __init__(self):
        self.first_put = True
        self.token_times = []

    def put(self, value):
        # Transformers first sends the prompt; ignore it.
        if self.first_put:
            self.first_put = False
            return
        self.token_times.append(time.perf_counter())

    def end(self):
        pass


def run_trial(model, tokenizer, process, max_new_tokens):
    inputs = tokenizer(PROMPT, return_tensors="pt")
    streamer = TimingStreamer()

    memory_samples = [process.memory_info().rss / (1024 * 1024)]
    stop_sampling = threading.Event()

    def sample_memory():
        while not stop_sampling.is_set():
            memory_samples.append(process.memory_info().rss / (1024 * 1024))
            stop_sampling.wait(0.1)

    sampler = threading.Thread(target=sample_memory, daemon=True)
    sampler.start()

    start = time.perf_counter()
    try:
        with torch.inference_mode():
            model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                use_cache=True,
                pad_token_id=tokenizer.eos_token_id,
                streamer=streamer,
            )
    finally:
        end = time.perf_counter()
        stop_sampling.set()
        sampler.join()

    token_times = streamer.token_times
    elapsed = end - start
    intervals_ms = [
        (token_times[i] - token_times[i - 1]) * 1000
        for i in range(1, len(token_times))
    ]

    return {
        "tokens": len(token_times),
        "ttft_ms": (
            (token_times[0] - start) * 1000 if token_times else 0.0
        ),
        "total_seconds": elapsed,
        "throughput": len(token_times) / elapsed if elapsed else 0.0,
        "peak_memory_mb": max(memory_samples),
        "intervals_ms": intervals_ms,
    }


def percentile(values, p):
    if not values:
        return 0.0
    ordered = sorted(values)
    index = max(0, min(len(ordered) - 1, int((p * len(ordered) + 0.999999)) - 1))
    return ordered[index]


def main():
    torch.set_num_threads(torch.get_num_threads())
    process = psutil.Process()

    print("Loading local Hugging Face Qwen2-0.5B model on CPU...")
    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_DIR, local_files_only=True
    )
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_DIR,
        local_files_only=True,
        torch_dtype=torch.float32,
    )
    model.eval()
    print("Model loaded.")

    print(f"\nWarm-up: {WARMUP_TOKENS} tokens...")
    run_trial(model, tokenizer, process, WARMUP_TOKENS)

    results = []
    all_intervals = []

    for trial in range(1, TRIALS + 1):
        print(f"\nRunning measured trial {trial}/{TRIALS} ({MAX_NEW_TOKENS} tokens)...")
        result = run_trial(model, tokenizer, process, MAX_NEW_TOKENS)
        results.append(result)
        all_intervals.extend(result["intervals_ms"])

        print(
            f"Tokens={result['tokens']} | "
            f"TTFT={result['ttft_ms']:.2f} ms | "
            f"Total={result['total_seconds']:.2f} s | "
            f"Throughput={result['throughput']:.3f} tokens/s | "
            f"Memory={result['peak_memory_mb']:.2f} MB"
        )

    print("\n===== HUGGING FACE CPU BENCHMARK =====")
    print("Trial | Tokens | TTFT_ms | TotalSeconds | Throughput_tok/s | Memory_MB")
    for i, result in enumerate(results, 1):
        print(
            f"{i:>5} | {result['tokens']:>6} | "
            f"{result['ttft_ms']:>7.2f} | "
            f"{result['total_seconds']:>12.2f} | "
            f"{result['throughput']:>16.3f} | "
            f"{result['peak_memory_mb']:>9.2f}"
        )

    average_throughput = statistics.mean(r["throughput"] for r in results)
    max_memory = max(r["peak_memory_mb"] for r in results)

    print(f"\nPer-token latency p50: {percentile(all_intervals, 0.50):.2f} ms")
    print(f"Per-token latency p95: {percentile(all_intervals, 0.95):.2f} ms")
    print(f"Average throughput: {average_throughput:.3f} tokens/sec")
    print(f"Maximum sampled process memory: {max_memory:.2f} MB")


if __name__ == "__main__":
    main()
