"""Stable Countdown group assignments, independent of generation order and size."""

import hashlib


def number_group(numbers: list[int] | tuple[int, ...]) -> tuple[int, ...]:
    """Ignore position but preserve the multiplicity of each input."""
    return tuple(sorted(numbers))


def countdown_split(numbers: list[int] | tuple[int, ...], seed: int) -> str:
    group = ",".join(map(str, number_group(numbers)))
    digest = hashlib.sha256(f"countdown:{seed}:{group}".encode("ascii")).digest()
    # Match the 5000:500:1000 allocation in expectation. Exact quotas are filled
    # from a reproducible stream, never by moving a group between splits.
    bucket = int.from_bytes(digest, "big") % 13
    if bucket < 10:
        return "train"
    return "val" if bucket == 10 else "test"


def countdown_id(numbers: list[int] | tuple[int, ...], target: int) -> str:
    group = "-".join(map(str, number_group(numbers)))
    return f"countdown-{group}-t{target}"
