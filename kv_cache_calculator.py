# Qwen3-0.6B architecture
NUM_LAYERS = 28
NUM_KV_HEADS = 8
HEAD_DIM = 128

# FP16 / BF16 = 2 bytes
BYTES_PER_ELEMENT = 2

def calculate_kv_cache(
    sequence_length,
    batch_size=1
):
    memory_bytes = (
        2
        * NUM_LAYERS
        * sequence_length
        * NUM_KV_HEADS
        * HEAD_DIM
        * BYTES_PER_ELEMENT
        * batch_size
    )

    return {
        "bytes": memory_bytes,
        "MiB": memory_bytes / (1024 ** 2),
        "GiB": memory_bytes / (1024 ** 3),
    }

sequence_lengths = [128, 1024, 4096, 8192, 32768, 40960]

for seq_len in sequence_lengths:
    result = calculate_kv_cache(seq_len)

    print(
        f"Tokens: {seq_len:>6} | "
        f"KV Cache: {result['MiB']:>9.2f} MiB"
    )

print("\nConcurrent requests at 4096 tokens:")

for batch_size in [1, 2, 4, 8, 16]:
    result = calculate_kv_cache(
        sequence_length=4096,
        batch_size=batch_size
    )

    print(
        f"Requests: {batch_size:>2} | "
        f"KV Cache: {result['MiB']:.2f} MiB"
    )
