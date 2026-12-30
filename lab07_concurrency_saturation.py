
import asyncio
import time
import statistics
import httpx

URL = "http://127.0.0.1:8081/v1/chat/completions"
MODEL = "mlx-community/Qwen3-0.6B-4bit"

TOTAL_REQUESTS = 24
CONCURRENCY_LEVELS = [1, 2, 4, 8]
REPETITIONS = 3


async def send_request(client):
    payload = {
        "model": MODEL,
        "messages": [
            {
                "role": "user",
                "content": (
                    "Explain how an LLM generates text, "
                    "using simple language."
                )
            }
        ],
        "max_tokens": 64,
        "temperature": 0
    }

    start = time.perf_counter()

    try:
        response = await client.post(URL, json=payload)
        response.raise_for_status()

    except httpx.ConnectError as e:
        print("\nCONNECTION ERROR")
        print(f"Time: {time.strftime('%H:%M:%S')}")
        print(f"Details: {repr(e)}")
        print(f"URL: {URL}")
        raise

    except httpx.TimeoutException as e:
        print(f"\nTIMEOUT ERROR: {e}")
        raise

    data = response.json()

    latency = time.perf_counter() - start

    tokens = data.get("usage", {}).get("completion_tokens")

    if tokens is None:
        raise ValueError("Missing completion token usage")

    return latency, tokens


async def run_once(concurrency, repetition):
    limits = httpx.Limits(
        max_connections=concurrency,
        max_keepalive_connections=0
    )

    async with httpx.AsyncClient(
        timeout=300,
        limits=limits
    ) as client:

        # Warm-up request: excluded from measurements
        await send_request(client)

        semaphore = asyncio.Semaphore(concurrency)

        async def limited_request():
            async with semaphore:
                return await send_request(client)

        start = time.perf_counter()

        results = await asyncio.gather(
            *[limited_request() for _ in range(TOTAL_REQUESTS)],
            return_exceptions=True
        )

        # Wait for all requests to finish before handling failures.
        errors = [r for r in results if isinstance(r, Exception)]

        if errors:
            raise RuntimeError(
                f"{len(errors)} out of {TOTAL_REQUESTS} requests failed. "
                f"First error: {errors[0]}"
            )

        total_time = time.perf_counter() - start

    latencies = [r[0] for r in results]
    total_tokens = sum(r[1] for r in results)

    sorted_latencies = sorted(latencies)

    # Nearest-rank P95
    import math
    p95_index = max(
        0,
        math.ceil(0.95 * len(sorted_latencies)) - 1
    )

    return {
        "concurrency": concurrency,
        "repetition": repetition,
        "total_time": total_time,
        "mean_latency": statistics.mean(latencies),
        "p95_latency": sorted_latencies[p95_index],
        "request_throughput": TOTAL_REQUESTS / total_time,
        "aggregate_tps": total_tokens / total_time
    }


def print_result(result):
    print(f"\nConcurrency: {result['concurrency']}")
    print(f"Repetition: {result['repetition']}")
    print(f"Total requests: {TOTAL_REQUESTS}")
    print(f"Total time: {result['total_time']:.2f} sec")
    print(f"Mean latency: {result['mean_latency']:.2f} sec")
    print(f"P95 latency: {result['p95_latency']:.2f} sec")
    print(
        f"Request throughput: "
        f"{result['request_throughput']:.2f} req/sec"
    )
    print(
        f"Aggregate output TPS: "
        f"{result['aggregate_tps']:.2f} tokens/sec"
    )


async def main():
    all_results = []

    for concurrency in CONCURRENCY_LEVELS:
        print("\n" + "=" * 40)
        print(f"Testing concurrency {concurrency}")
        print("=" * 40)

        for repetition in range(1, REPETITIONS + 1):
            result = await run_once(concurrency, repetition)
            all_results.append(result)
            print_result(result)

    print("\n\nFINAL SUMMARY")
    print("=" * 75)

    print(
        f"{'Concurrency':<15}"
        f"{'Mean RPS':<15}"
        f"{'Mean TPS':<15}"
        f"{'Mean Latency':<15}"
    )

    for concurrency in CONCURRENCY_LEVELS:
        group = [
            r for r in all_results
            if r["concurrency"] == concurrency
        ]

        mean_rps = statistics.mean(
            r["request_throughput"] for r in group
        )

        mean_tps = statistics.mean(
            r["aggregate_tps"] for r in group
        )

        mean_latency = statistics.mean(
            r["mean_latency"] for r in group
        )

        print(
            f"{concurrency:<15}"
            f"{mean_rps:<15.2f}"
            f"{mean_tps:<15.2f}"
            f"{mean_latency:<15.2f}"
        )


if __name__ == "__main__":
    asyncio.run(main())
