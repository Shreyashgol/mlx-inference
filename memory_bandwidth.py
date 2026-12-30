def calculate_transfer_time(memory_mib, bandwidth_gbps):
    # Convert MiB to bytes.
    memory_bytes = memory_mib * (1024 ** 2)

    # Convert GB/s to bytes/second.
    bandwidth_bytes_per_sec = bandwidth_gbps * (10 ** 9)

    time_seconds = memory_bytes / bandwidth_bytes_per_sec

    return time_seconds * 1000


cache_sizes = {
    "FP16": 896,
    "INT8": 448,
    "INT4": 224,
}

# Hypothetical bandwidth for learning.
BANDWIDTH_GBPS = 100

print(f"Assumed bandwidth: {BANDWIDTH_GBPS} GB/s\n")

for precision, memory_mib in cache_sizes.items():
    latency_ms = calculate_transfer_time(
        memory_mib,
        BANDWIDTH_GBPS
    )

    print(
        f"{precision:6} | "
        f"{memory_mib:6} MiB | "
        f"{latency_ms:.2f} ms"
    )
