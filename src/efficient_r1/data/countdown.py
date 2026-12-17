"""Construct solvable Countdown questions and independently count their solutions."""

from collections import Counter
from fractions import Fraction
from functools import lru_cache
import hashlib
from itertools import combinations
import json
import operator
from pathlib import Path
from random import Random
import tempfile

from .split import countdown_id, countdown_split, number_group


REVISION = "countdown-v1"
OPS = {"+": operator.add, "-": operator.sub, "*": operator.mul, "/": operator.truediv}
SPLITS = ("train", "val", "test", "ood")


def make_prompt(numbers: list[int], target: int) -> str:
    return (
        f"Use the numbers {numbers} to obtain {target}. Use each number exactly once, "
        "including repeated numbers. Only binary +, -, *, / and parentheses are allowed. "
        "Fractions are allowed in intermediate steps. End with exactly one line "
        "in the format Answer: <expression> without an equals sign."
    )


def _draw_expression(numbers: list[int], rng: Random) -> tuple[Fraction, str] | None:
    # Each merge consumes two disjoint subtrees, so every leaf is used once.
    nodes = [(Fraction(n), str(n)) for n in numbers]
    while len(nodes) > 1:
        x, left = nodes.pop(rng.randrange(len(nodes)))
        y, right = nodes.pop(rng.randrange(len(nodes)))
        op = rng.choice(tuple(OPS))
        if op == "/" and not y:
            return None
        nodes.append((OPS[op](x, y), f"({left}{op}{right})"))
    return nodes[0]


def _partitions(group: tuple[int, ...]):
    """Distinct ordered root partitions, even when input numbers repeat."""
    for size in range(1, len(group)):
        for left in sorted(set(combinations(group, size))):
            rest = list(group)
            for number in left:
                rest.remove(number)
            yield left, tuple(rest)


@lru_cache(maxsize=2048)
def _subtrees(group: tuple[int, ...]) -> Counter:
    """Count fully parenthesized trees by exact result for at most three leaves."""
    if len(group) == 1:
        return Counter({Fraction(group[0]): 1})
    counts = Counter()
    for left, right in _partitions(group):
        for a, m in _subtrees(left).items():
            for b, n in _subtrees(right).items():
                for op, apply in OPS.items():
                    if op != "/" or b:
                        counts[apply(a, b)] += m * n
    return counts


def count_solutions(numbers: list[int], target: int) -> int:
    """Count ordered expression trees, not algebraic equivalence classes."""
    if len(numbers) not in (3, 4) or any(type(n) is not int or n <= 0 for n in numbers):
        raise ValueError("Expected three or four positive integers")
    if type(target) is not int or target <= 0:
        raise ValueError("Expected a positive integer target")
    # For x + y, x - y, x * y, x / y, solve for the other child at the root.
    # A positive target excludes multiplication/division solutions with x or y zero.
    total = 0
    for left, right in _partitions(number_group(numbers)):
        if len(left) <= len(right):
            other = _subtrees(right)
            for x, count in _subtrees(left).items():
                ways = other[target - x] + other[x - target]
                if x:
                    ways += other[target / x] + other[x / target]
                total += count * ways
        else:
            other = _subtrees(left)
            for y, count in _subtrees(right).items():
                ways = other[target - y] + other[target + y]
                if y:
                    ways += other[target / y] + other[target * y]
                total += count * ways
    return total


def _record(numbers: list[int], target: int, solution: str, split: str) -> dict:
    ways = count_solutions(numbers, target)
    if not ways:
        raise ValueError("Generated target is unreachable by independent enumeration")
    operators = "".join(op for op in OPS if op in solution)
    # Construction features are descriptive proxies, not measured model difficulty.
    scale = "small" if target < 100 else "large"
    kinds = "single" if len(operators) == 1 else "mixed"
    density = "few" if ways <= 4 else "many"
    return {
        "id": countdown_id(numbers, target), "task": "countdown", "split": split,
        "numbers": numbers, "target": target, "prompt": make_prompt(numbers, target),
        "answer": str(target), "solution": solution, "source_revision": REVISION,
        "difficulty_bin": f"n{len(numbers)}-{scale}-{kinds}-{density}",
        "metadata": {"operators": operators, "solution_count": ways},
    }


def _bounds(config: dict, name: str) -> tuple[int, int]:
    pair = config[name]
    if (not isinstance(pair, list) or len(pair) != 2 or
            any(type(n) is not int for n in pair) or not 1 <= pair[0] <= pair[1]):
        raise ValueError(f"{name} must be an inclusive range of positive integers")
    return tuple(pair)


def generate_countdown(config: dict, profile: str) -> dict[str, list[dict]]:
    """Produce deterministic per-split prefixes for pilot and main datasets."""
    seed = config["seed"]
    if type(seed) is not int or seed < 0:
        raise ValueError("Expected a nonnegative split seed")
    regular = _bounds(config, "numbers")
    ood = _bounds(config, "ood_numbers")
    low, high = _bounds(config, "targets")
    if max(regular[0], ood[0]) <= min(regular[1], ood[1]):
        raise ValueError("Regular and OOD number ranges must be disjoint")
    if not isinstance(config["profiles"], dict) or profile not in config["profiles"]:
        raise ValueError(f"Missing Countdown profile: {profile}")
    sizes = config["profiles"][profile]
    if (not isinstance(sizes, dict) or set(sizes) != set(SPLITS)
            or any(type(n) is not int or n < 1 for n in sizes.values())):
        raise ValueError("Expected positive train, val, test and ood sizes")

    rows = {name: [] for name in SPLITS}
    seen = set()
    for is_ood, bounds in ((False, regular), (True, ood)):
        rng = Random(2 * seed + int(is_ood))
        names = ("ood",) if is_ood else ("train", "val", "test")
        remaining = sum(sizes[name] for name in names)
        for _ in range(max(10000, 100 * remaining)):
            numbers = [rng.randint(*bounds) for _ in range(rng.choice((3, 4)))]
            # Always draw the whole candidate before checking quotas. Increasing
            # one split's quota must not change the random stream for the others.
            result = _draw_expression(numbers, rng)
            if result is None:
                continue
            value, solution = result
            if value.denominator != 1 or not low <= value <= high:
                continue
            target = int(value)
            split = "ood" if is_ood else countdown_split(numbers, seed)
            key = (number_group(numbers), target)
            if len(rows[split]) == sizes[split] or key in seen:
                continue
            seen.add(key)
            rows[split].append(_record(numbers, target, solution, split))
            remaining -= 1
            if remaining == 0:
                break
        if remaining:
            missing = {name: sizes[name] - len(rows[name]) for name in names}
            raise ValueError(f"Candidate limit reached. Check ranges or split sizes, missing {missing}")
    return rows


def _json_line(value: dict) -> bytes:
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n").encode("utf-8")


def build_countdown(config: dict, profile: str, destination: Path) -> dict:
    """Publish a complete local dataset, or verify a previous build byte for byte."""
    rows = generate_countdown(config, profile)
    manifest = {
        "task": "countdown", "source_revision": REVISION, "profile": profile,
        "config": config, "config_sha256": hashlib.sha256(_json_line(config)).hexdigest(),
        "source_sha256": {
            name: hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
            for name in ("countdown.py", "split.py")
        },
        "splits": {},
    }
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as scratch:
        staging = Path(scratch) / "dataset"
        staging.mkdir()

        def write_rows(filename: str, items: list[dict]) -> dict:
            content = b"".join(_json_line(row) for row in items)
            (staging / filename).write_bytes(content)
            return {"file": filename, "count": len(items), "sha256": hashlib.sha256(content).hexdigest()}

        for split, items in rows.items():
            manifest["splits"][split] = {
                **write_rows(f"{split}.jsonl", items),
                "ids": [row["id"] for row in items],
                "groups": len({number_group(row["numbers"]) for row in items}),
                "bins": dict(Counter(row["difficulty_bin"] for row in items)),
            }
        # Only the explicit allowlist is visible to the training prompt reader.
        prompts = [{"id": row["id"], "prompt": row["prompt"]} for row in rows["train"]]
        manifest["rl_prompts"] = write_rows("train_prompts.jsonl", prompts)
        (staging / "manifest.json").write_bytes(_json_line(manifest))
        if destination.exists():
            for path in staging.iterdir():
                existing = destination / path.name
                if not existing.is_file() or existing.read_bytes() != path.read_bytes():
                    raise ValueError(f"Existing dataset differs at {existing}. Choose a new --output-dir")
        else:
            staging.rename(destination)
    return manifest
