
import asyncio
import json
import time
import httpx

from statistics import mean

URL = "http://127.0.0.1:8080/v1/chat/completions"
MODEL = "mlx-community/Qwen3-0.6B-4bit"

OUTPUT_LENGTHS = [16, 32, 64, 128]
REPETITIONS = 3


def make_prompt(target_words=128):
    base = "Explain how artificial intelligence systems learn from data."
    words = base.split()

    return " ".join(
        (words * ((target_words // len(words)) + 1))[:target_words]
    )


async def benchmark(client, prompt, output_limit):

    payload = {
        "model": MODEL,
        "messages": [
            {"role": "user", "content": prompt}
        ],
        "max_tokens": output_limit,
        "temperature": 0,
        "stream": True,
        "stream_options": {
            "include_usage": True
        },
        "chat_template_kwargs": {
            "enable_thinking": False
        }
    }

    start = time.perf_counter()

    first_content_time = None
    completion_tokens = None

    async with client.stream("POST", URL, json=payload) as response:

        response.raise_for_status()

        async for line in response.aiter_lines():

            if not line.startswith("data: "):
                continue

            data = line[6:]

            if data == "[DONE]":
                break

            chunk = json.loads(data)

            usage = chunk.get("usage")

            if usage:
                completion_tokens = usage.get("completion_tokens")

            choices = chunk.get("choices", [])

            if not choices:
                continue

            delta = choices[0].get("delta", {})
            content = delta.get("content")

            if isinstance(content, str) and content:

                if first_content_time is None:
                    first_content_time = time.perf_counter()

    end = time.perf_counter()

    if first_content_time is None:
        raise RuntimeError("No content received from the model.")

    ttft = first_content_time - start
    e2e = end - start
    decode_duration = end - first_content_time

    if completion_tokens is None:
        raise RuntimeError("Completion token usage was not returned.")

    return {
        "ttft": ttft,
        "e2e": e2e,
        "decode_duration": decode_duration,
        "completion_tokens": completion_tokens
    }


async def main():

    prompt = make_prompt(128)

    async with httpx.AsyncClient(timeout=300) as client:

        for output_limit in OUTPUT_LENGTHS:

            results = []

            for repetition in range(REPETITIONS):

                result = await benchmark(
                    client,
                    prompt,
                    output_limit
                )

                results.append(result)

            mean_ttft = mean(r["ttft"] for r in results)
            mean_e2e = mean(r["e2e"] for r in results)
            mean_decode = mean(r["decode_duration"] for r in results)
            mean_tokens = mean(r["completion_tokens"] for r in results)

            decode_tps = mean_tokens / mean_decode

            print("\n" + "=" * 45)
            print(f"Output limit: {output_limit}")
            print(f"Mean TTFT: {mean_ttft:.4f} sec")
            print(f"Mean E2E: {mean_e2e:.4f} sec")
            print(f"Mean decode duration: {mean_decode:.4f} sec")
            print(f"Mean completion tokens: {mean_tokens:.2f}")
            print(f"Approx decode TPS: {decode_tps:.2f}")
            print("=" * 45)


if __name__ == "__main__":
    asyncio.run(main())
