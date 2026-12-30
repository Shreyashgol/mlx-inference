NUM_LAYERS = 28
NUM_KV_HEADS = 8
HEAD_DIM = 128

PRECISIONS = {
    "FP16": 2,
    "BF16": 2,
    "INT8": 1,
    "INT4": 0.5,
}

def calculate_cache(sequence_length, batch_size, bytes_per_element):
    return (
        2
        * NUM_LAYERS
        * sequence_length
        * NUM_KV_HEADS
        * HEAD_DIM
        * bytes_per_element
        * batch_size
    )

sequence_length = 8192
batch_size = 1

print(f"Sequence length: {sequence_length}")
print(f"Concurrent sequences: {batch_size}\n")

for precision, element_size in PRECISIONS.items():
    memory = calculate_cache(
        sequence_length,
        batch_size,
        element_size
    )

    mib = memory / (1024 ** 2)

    print(f"{precision:6} | {mib:9.2f} MiB")

