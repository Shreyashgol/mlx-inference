
from collections import deque

# Each request represents the number of tokens it must generate.
requests = [
    ("A", 5),
    ("B", 2),
    ("C", 4),
    ("D", 3),
    ("E", 2),
    ("F", 4),
]

MAX_BATCH_SIZE = 3

waiting_queue = deque(requests)
active_sequences = {}

iteration = 0

print("CONTINUOUS BATCHING SIMULATION")
print("=" * 55)

# Initially fill the batch.
while waiting_queue and len(active_sequences) < MAX_BATCH_SIZE:
    request_id, tokens = waiting_queue.popleft()
    active_sequences[request_id] = tokens

while active_sequences:

    iteration += 1

    print(f"\nIteration {iteration}")

    # Generate one token for every active sequence.
    for request_id in list(active_sequences):
        active_sequences[request_id] -= 1

    # Identify completed sequences.
    completed = [
        request_id
        for request_id, remaining in active_sequences.items()
        if remaining == 0
    ]

    # Remove completed sequences.
    for request_id in completed:
        del active_sequences[request_id]

    # Admit new requests into available slots.
    admitted = []

    while waiting_queue and len(active_sequences) < MAX_BATCH_SIZE:
        request_id, tokens = waiting_queue.popleft()
        active_sequences[request_id] = tokens
        admitted.append(request_id)

    print("Completed:", completed)
    print("Admitted:", admitted)
    print("Active:", active_sequences)

