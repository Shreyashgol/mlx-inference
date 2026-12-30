def roofline(
    peak_tflops,
    bandwidth_gbps,
    arithmetic_intensity
):
    # Convert hardware specifications into base units.
    peak_flops = peak_tflops * 1e12
    bandwidth_bytes = bandwidth_gbps * 1e9

    # Calculate the two performance ceilings.
    memory_limit = (
        bandwidth_bytes * arithmetic_intensity
    )

    # Roofline performance.
    attainable = min(peak_flops, memory_limit)

    # Calculate the ridge point.
    ridge_point = peak_flops / bandwidth_bytes

    bottleneck = (
        "Memory-bound"
        if memory_limit < peak_flops
        else "Compute-bound"
    )

    return {
        "memory_limit_tflops": memory_limit / 1e12,
        "attainable_tflops": attainable / 1e12,
        "ridge_point": ridge_point,
        "bottleneck": bottleneck,
    }


# Hypothetical accelerator.
PEAK_TFLOPS = 10
BANDWIDTH_GBPS = 100

intensities = [1, 10, 20, 50, 100, 200, 500]

print(f"Peak compute: {PEAK_TFLOPS} TFLOPs")
print(f"Bandwidth: {BANDWIDTH_GBPS} GB/s\n")

for ai in intensities:
    result = roofline(
        PEAK_TFLOPS,
        BANDWIDTH_GBPS,
        ai
    )

    print(
        f"AI: {ai:>4} FLOPs/byte | "
        f"Performance: {result['attainable_tflops']:>5.2f} TFLOPs | "
        f"{result['bottleneck']}"
    )

print("\nRidge point:")
print(roofline(
    PEAK_TFLOPS,
    BANDWIDTH_GBPS,
    100
)["ridge_point"])
