
import json
import time
import statistics
import httpx


# ==========================================
# CONFIGURATION
# ==========================================

URL = "http://127.0.0.1:8081/v1/chat/completions"

MODEL = "mlx-community/Qwen3-1.7B-4bit"

PROMPT_WORDS = 1024
MAX_TOKENS = 64

REPETITIONS = 3
WARMUP_REQUESTS = 1

TEMPERATURE = 0

# Disable Qwen3 reasoning output
CHAT_TEMPLATE_KWARGS = {
    "enable_thinking": False
}


# ==========================================
# PROMPT GENERATION
# ==========================================

def build_prompt(target_words):

    sentence = (
        "Explain how transformer language models process input tokens, "
        "use attention mechanisms, maintain contextual information, "
        "and generate responses autoregressively. "
    )

    words = sentence.split()

    prompt_words = (
        words * ((target_words // len(words)) + 1)
    )[:target_words]

    return " ".join(prompt_words)


PROMPT = build_prompt(PROMPT_WORDS)


# ==========================================
# SINGLE STREAMING REQUEST
# ==========================================

def benchmark_request(client):

    payload = {
        "model": MODEL,
        "messages": [
            {
                "role": "user",
                "content": PROMPT
            }
        ],
        "max_tokens": MAX_TOKENS,
        "temperature": TEMPERATURE,
        "stream": True,
        "stream_options": {
            "include_usage": True
        },
        "chat_template_kwargs": CHAT_TEMPLATE_KWARGS
    }

    start_time = time.perf_counter()

    first_content_time = None
    completion_tokens = None

    with client.stream(
        "POST",
        URL,
        json=payload,
        timeout=300
    ) as response:

        response.raise_for_status()

        for line in response.iter_lines():

            if not line.startswith("data:"):
                continue

            data = line[len("data:"):].strip()

            if not data:
                continue

            if data == "[DONE]":
                break

            try:
                chunk = json.loads(data)
            except json.JSONDecodeError:
                continue

            # Extract visible generated content
            choices = chunk.get("choices", [])

            if choices:
                delta = choices[0].get("delta", {})

                content = delta.get("content")

                if isinstance(content, str) and content:

                    if first_content_time is None:
                        first_content_time = (
                            time.perf_counter()
                        )

            # Extract final usage information
            usage = chunk.get("usage")

            if usage:
                completion_tokens = usage.get(
                    "completion_tokens"
                )

    end_time = time.perf_counter()

    if first_content_time is None:
        raise RuntimeError(
            "No visible content received. "
            "Check server logs and thinking settings."
        )

    if completion_tokens is None:
        raise RuntimeError(
            "Completion token usage missing. "
            "Check stream_options support."
        )

    ttft = first_content_time - start_time

    e2e = end_time - start_time

    decode_duration = e2e - ttft

    decode_tps = (
        completion_tokens / decode_duration
        if decode_duration > 0 else 0
    )

    return {
        "ttft": ttft,
        "e2e": e2e,
        "decode_duration": decode_duration,
        "completion_tokens": completion_tokens,
        "decode_tps": decode_tps
    }


# ==========================================
# MAIN BENCHMARK
# ==========================================

def main():

    results = []

    with httpx.Client() as client:

        # Warmup requests are excluded from measurements
        print("Running warmup...")

        for _ in range(WARMUP_REQUESTS):
            benchmark_request(client)

        print("\nStarting benchmark...\n")

        for i in range(REPETITIONS):

            result = benchmark_request(client)

            results.append(result)

            print(f"Repetition {i + 1}")

            print(f"TTFT: {result['ttft']:.4f} sec")
            print(f"E2E: {result['e2e']:.4f} sec")
            print(
                "Decode duration: "
                f"{result['decode_duration']:.4f} sec"
            )
            print(
                "Completion tokens: "
                f"{result['completion_tokens']}"
            )
            print(
                f"Decode TPS: {result['decode_tps']:.2f}"
            )

            print("-" * 40)

    # ======================================
    # SUMMARY
    # ======================================

    def mean(key):
        return statistics.mean(
            item[key] for item in results
        )

    print("\n" + "=" * 45)
    print("FINAL BENCHMARK SUMMARY")
    print("=" * 45)

    print(f"Prompt target words: {PROMPT_WORDS}")

    print(f"Mean TTFT: {mean('ttft'):.4f} sec")

    print(f"Mean E2E: {mean('e2e'):.4f} sec")

    print(
        "Mean decode duration: "
        f"{mean('decode_duration'):.4f} sec"
    )

    print(
        "Mean completion tokens: "
        f"{mean('completion_tokens'):.2f}"
    )

    print(
        "Approx decode TPS: "
        f"{mean('completion_tokens') / mean('decode_duration'):.2f}"
    )


if __name__ == "__main__":
    main()
