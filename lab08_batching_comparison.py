
from collections import deque
import statistics

REQUESTS = [
    ("A", 5),
    ("B", 2),
    ("C", 4),
    ("D", 3),
    ("E", 2),
    ("F", 4),
]

BATCH_SIZE = 3


def static_batching(requests):
    waiting = deque(requests)
    completion_times = {}
    timeline = []
    current_time = 0

    while waiting:
        batch = [
            waiting.popleft()
            for _ in range(min(BATCH_SIZE, len(waiting)))
        ]

        batch_duration = max(tokens for _, tokens in batch)

        for request_id, tokens in batch:
            completion_times[request_id] = current_time + tokens

        for step in range(1, batch_duration + 1):
            active = [
                request_id
                for request_id, tokens in batch
                if tokens >= step
            ]

            timeline.append(active)

        current_time += batch_duration

    return completion_times, timeline


def continuous_batching(requests):
    waiting = deque(requests)
    active = {}
    completion_times = {}
    timeline = []
    current_time = 0

    while waiting and len(active) < BATCH_SIZE:
        request_id, tokens = waiting.popleft()
        active[request_id] = tokens

    while active:
        current_time += 1

        # Generate one token per active sequence.
        for request_id in list(active):
            active[request_id] -= 1

        # Remove completed sequences.
        completed = [
            request_id
            for request_id, remaining in active.items()
            if remaining == 0
        ]

        for request_id in completed:
            del active[request_id]
            completion_times[request_id] = current_time

        # Admit new sequences.
        while waiting and len(active) < BATCH_SIZE:
            request_id, tokens = waiting.popleft()
            active[request_id] = tokens

        if active:
            timeline.append(list(active.keys()))

    return completion_times, timeline


def calculate_metrics(completion_times, timeline):
    total_slots = len(timeline) * BATCH_SIZE

    occupied_slots = sum(len(active) for active in timeline)

    utilization = (
        occupied_slots / total_slots * 100
        if total_slots else 0
    )

    average_completion_time = statistics.mean(
        completion_times.values()
    )

    return utilization, average_completion_time


def print_results(name, completion_times, timeline):
    utilization, avg_completion = calculate_metrics(
        completion_times, timeline
    )

    print(f"\n{name}")
    print("=" * 50)

    for i, active in enumerate(timeline, start=1):
        print(f"Iteration {i}: {active}")

    print(f"\nTotal iterations: {len(timeline)}")
    print(f"Batch slot utilization: {utilization:.2f}%")
    print(f"Average completion time: {avg_completion:.2f}")

    print("Completion times:", completion_times)


static_results = static_batching(REQUESTS)
continuous_results = continuous_batching(REQUESTS)

print_results("STATIC BATCHING", *static_results)
print_results("CONTINUOUS BATCHING", *continuous_results)

