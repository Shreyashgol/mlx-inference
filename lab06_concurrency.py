import asyncio
import time
import statistics
import httpx

URL = "http://127.0.0.1:8080/v1/chat/completions"
MODEL = "mlx-community/Qwen3-0.6B-4bit"

TOTAL_REQUESTS = 8
CONCURRENCY_LEVELS = [1, 2, 4]


async def send_request(client):
    payload = {
        "model": MODEL,
        "messages": [
            {
                "role": "user",
                "content": "Explain what an API is in two simple sentences."
            }
        ],
        "max_tokens": 64,
        "temperature": 0
    }

    start = time.perf_counter()

    response = await client.post(URL, json=payload)
    response.raise_for_status()

    data = response.json()
    latency = time.perf_counter() - start

    tokens = data.get("usage", {}).get("completion_tokens")

    if tokens is None:
        raise ValueError("Response does not contain usage.completion_tokens")

    return latency, tokens


async def run_experiment(concurrency):
    limits = httpx.Limits(
        max_connections=concurrency,
        max_keepalive_connections=concurrency
    )

    async with httpx.AsyncClient(timeout=300, limits=limits) as client:

        # Warm-up request; excluded from measurements
        await send_request(client)

        semaphore = asyncio.Semaphore(concurrency)

        async def limited_request():
            async with semaphore:
                return await send_request(client)

        start = time.perf_counter()

        results = await asyncio.gather(
            *[limited_request() for _ in range(TOTAL_REQUESTS)]
        )

        total_time = time.perf_counter() - start

    latencies = [result[0] for result in results]
    total_tokens = sum(result[1] for result in results)

    request_throughput = TOTAL_REQUESTS / total_time
    aggregate_tps = total_tokens / total_time

    sorted_latencies = sorted(latencies)
    p95_index = max(0, int(0.95 * len(sorted_latencies)) - 1)

    print(f"\nConcurrency: {concurrency}")
    print(f"Total requests: {TOTAL_REQUESTS}")
    print(f"Total time: {total_time:.2f} sec")
    print(f"Mean latency: {statistics.mean(latencies):.2f} sec")
    print(f"P95 latency: {sorted_latencies[p95_index]:.2f} sec")
    print(f"Request throughput: {request_throughput:.2f} req/sec")
    print(f"Aggregate output TPS: {aggregate_tps:.2f} tokens/sec")


async def main():
    for concurrency in CONCURRENCY_LEVELS:
        await run_experiment(concurrency)


if __name__ == "__main__":
    asyncio.run(main())
