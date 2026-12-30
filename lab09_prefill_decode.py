
import asyncio
import json
import time
import httpx
from statistics import mean

URL = "http://127.0.0.1:8081/v1/chat/completions"
MODEL = "mlx-community/Qwen3-1.7B-4bit"

PROMPT_LENGTHS = [32, 128, 512, 1024]
OUTPUT_LIMIT = 64
REPETITIONS = 3


def make_prompt(target_words):
    base = "Explain how artificial intelligence systems learn from data."
    words = base.split()

    return " ".join(
        (words * ((target_words // len(words)) + 1))[:target_words]
    )


async def benchmark(client, prompt):
    payload = {
    "model": MODEL,
    "messages": [
        {"role": "user", "content": prompt}
    ],
    "max_tokens": OUTPUT_LIMIT,
    "temperature": 0,
    "stream": True,
    "stream_options": {"include_usage": True},

    # Add this:
    "chat_template_kwargs": {
        "enable_thinking": False
    }
    }

    start = time.perf_counter()
    first_content_time = None
    end_time = None
    completion_tokens = None
    content_chunks = 0

    async with client.stream(
        "POST", URL, json=payload
    ) as response:

        response.raise_for_status()

        async for line in response.aiter_lines():
            if not line.startswith("data: "):
                continue

            data = line[6:]

            if data == "[DONE]":
                break

            chunk = json.loads(data)

            if content_chunks < 8:
                print("\nRAW STREAM EVENT:")
                print(json.dumps(chunk, indent=2)[:1500])

            usage = chunk.get("usage")
            if usage:
                completion_tokens = usage.get(
                    "completion_tokens"
                )

            choices = chunk.get("choices", [])
            if not choices:
                continue

            delta = choices[0].get("delta", {})
            content = delta.get("content")

            if isinstance(content, str) and content:
                content_chunks += 1

                if first_content_time is None:
                    first_content_time = time.perf_counter()

            if content:
                content_chunks += 1

                if first_content_time is None:
                    print("\nNo content chunks received.")
                    print("Total events with content:", content_chunks)
                    return None

    end_time = time.perf_counter()

    if first_content_time is None:
        raise RuntimeError(
            "No content received. Check the server's streaming response."
        )

    ttft = first_content_time - start
    e2e = end_time - start
    decode_duration = end_time - first_content_time

    return {
        "ttft": ttft,
        "e2e": e2e,
        "decode_duration": decode_duration,
        "tokens": completion_tokens,
        "chunks": content_chunks
    }


async def main():
    async with httpx.AsyncClient(timeout=300) as client:

        for target_words in PROMPT_LENGTHS:
            prompt = make_prompt(target_words)
            results = []

            for _ in range(REPETITIONS):
                result = await benchmark(client, prompt)
                if result is None:
                    return
                results.append(result)

            print("\nPrompt target words:", target_words)
            print("Mean TTFT:",
                  round(mean(r["ttft"] for r in results), 4))
            print("Mean E2E:",
                  round(mean(r["e2e"] for r in results), 4))
            print("Mean decode duration:",
                  round(mean(r["decode_duration"] for r in results), 4))
            print("Mean completion tokens:",
                  mean(r["tokens"] for r in results
                       if r["tokens"] is not None))


if __name__ == "__main__":
    asyncio.run(main())

