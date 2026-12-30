
import json
import statistics
import time

import httpx

URL = "http://127.0.0.1:8080/v1/chat/completions"

MODEL = "mlx-community/Qwen3-0.6B-4bit"

PROMPT = (
    "Explain how prefill and decode work in transformer inference. "
    "Include the role of the KV cache."
)

MAX_TOKENS = 128
RUNS = 5


def payload(stream=False):
    return {
        "model": MODEL,
        "messages": [{"role": "user", "content": PROMPT}],
        "temperature": 0.0,
        "max_tokens": MAX_TOKENS,
        "stream": stream,
    }


def get_completion_token_count(client):
    """Get an exact completion token count from a non-streaming response."""
    response = client.post(URL, json=payload(stream=False))
    response.raise_for_status()

    data = response.json()
    usage = data.get("usage", {})

    if "completion_tokens" not in usage:
        raise RuntimeError(f"Token usage missing: {data}")

    return usage["completion_tokens"]


def stream_once(client):
    """Measure client-observed streaming timings."""
    start = time.perf_counter()
    first_content_time = None
    last_content_time = None
    chunk_times = []
    output_parts = []

    with client.stream("POST", URL, json=payload(stream=True)) as response:
        response.raise_for_status()

        for line in response.iter_lines():
            if not line.startswith("data:"):
                continue

            data = line[len("data:"):].strip()

            if data == "[DONE]":
                break

            if not data:
                continue

            event = json.loads(data)
            choices = event.get("choices", [])

            if not choices:
                continue

            delta = choices[0].get("delta", {})

            content = delta.get("content")
            reasoning = delta.get("reasoning")

            if content is None and reasoning is None:
                continue

            text = content if content is not None else reasoning

            now = time.perf_counter()

            if first_content_time is None:
                first_content_time = now

            last_content_time = now
            chunk_times.append(now)
            output_parts.append(text)


    end = time.perf_counter()

    if first_content_time is None:
        raise RuntimeError("No streamed content received.")

    return {
        "ttft": first_content_time - start,
        "e2e": end - start,
        "decode_span": last_content_time - first_content_time,
        "chunk_times": chunk_times,
        "text": "".join(output_parts),
    }


def percentile(values, p):
    values = sorted(values)
    if not values:
        return None

    index = round((len(values) - 1) * p / 100)
    return values[index]


def main():
    with httpx.Client(timeout=None) as client:
        print("Getting completion token count...")
        completion_tokens = get_completion_token_count(client)

        if completion_tokens < 2:
            raise RuntimeError("Need at least 2 output tokens for TPOT.")

        print(f"Completion tokens: {completion_tokens}")

        print("\nWarm-up run...")
        stream_once(client)

        results = []

        print(f"\nRunning {RUNS} measured requests...")

        for i in range(RUNS):
            result = stream_once(client)

            result["tpot"] = (
                result["decode_span"] / (completion_tokens - 1)
            )

            result["output_tps"] = (
                completion_tokens / result["decode_span"]
                if result["decode_span"] > 0
                else 0
            )

            chunk_gaps = [
                (b - a) * 1000
                for a, b in zip(
                    result["chunk_times"],
                    result["chunk_times"][1:]
                )
            ]

            result["chunk_gaps_ms"] = chunk_gaps
            results.append(result)

            print(
                f"Run {i + 1}: "
                f"TTFT={result['ttft'] * 1000:.2f} ms, "
                f"E2E={result['e2e']:.2f} s, "
                f"TPOT={result['tpot'] * 1000:.2f} ms, "
                f"Output TPS={result['output_tps']:.2f}"
            )

        ttfts = [r["ttft"] * 1000 for r in results]
        e2es = [r["e2e"] * 1000 for r in results]
        tpots = [r["tpot"] * 1000 for r in results]
        tps = [r["output_tps"] for r in results]

        all_chunk_gaps = [
            gap
            for r in results
            for gap in r["chunk_gaps_ms"]
        ]

        print("\n========== BENCHMARK SUMMARY ==========")
        print(f"Model: {MODEL}")
        print(f"Completion tokens per matching request: {completion_tokens}")
        print(f"Measured runs: {RUNS}")

        print(f"Mean TTFT: {statistics.mean(ttfts):.2f} ms")
        print(f"Median TTFT: {statistics.median(ttfts):.2f} ms")
        print(f"Mean E2E: {statistics.mean(e2es):.2f} ms")
        print(f"Mean TPOT: {statistics.mean(tpots):.2f} ms")
        print(f"Mean output TPS: {statistics.mean(tps):.2f}")

        if all_chunk_gaps:
            print(
                "Median chunk interval: "
                f"{statistics.median(all_chunk_gaps):.2f} ms"
            )
            print(
                "P95 chunk interval: "
                f"{percentile(all_chunk_gaps, 95):.2f} ms"
            )

        print("=======================================")


if __name__ == "__main__":
    main()
