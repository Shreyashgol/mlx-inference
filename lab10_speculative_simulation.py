
# Lab 10: Speculative Decoding Simulation

DRAFT_TOKENS = 10
ACCEPTED_TOKENS = 8

DRAFT_TIME_MS = 10
VERIFICATION_TIME_MS = 20
TARGET_TOKEN_TIME_MS = 20

# 1. Calculate acceptance rate
acceptance_rate = (
    ACCEPTED_TOKENS / DRAFT_TOKENS
) * 100

# 2. Calculate tokens produced in speculative cycle
# One correction token is produced after rejection.
speculative_output_tokens = ACCEPTED_TOKENS + 1

# 3. Normal autoregressive decoding
normal_time = (
    speculative_output_tokens * TARGET_TOKEN_TIME_MS
)

# 4. Speculative decoding
speculative_time = DRAFT_TIME_MS + VERIFICATION_TIME_MS

# 5. Calculate speedup
speedup = normal_time / speculative_time

print("=" * 45)
print("SPECULATIVE DECODING SIMULATION")
print("=" * 45)

print(f"Draft tokens proposed: {DRAFT_TOKENS}")
print(f"Accepted tokens: {ACCEPTED_TOKENS}")
print(f"Acceptance rate: {acceptance_rate:.2f}%")

print(f"\nTokens generated in speculative cycle: {speculative_output_tokens}")

print(f"\nNormal decoding time: {normal_time} ms")
print(f"Speculative decoding time: {speculative_time} ms")

print(f"\nIllustrative speedup: {speedup:.2f}x")
print("=" * 45)

