"""Replay synthetic cases and build a self-contained local review page."""

import argparse
from collections import Counter
from dataclasses import asdict
import hashlib
import json
from pathlib import Path

from efficient_r1.rewards import verifier


ROOT = Path(__file__).resolve().parents[1]


def check_review(summary: dict, report: dict) -> tuple[list[str], dict[str, str]]:
    """Recompute missing decisions and disagreements from the exported per-case labels."""
    if not isinstance(report, dict) or any(report.get(k) != v for k, v in summary.items()):
        raise ValueError("Review does not match the current verifier, cases or predictions")
    reviews = report.get("reviews")
    if not isinstance(reviews, dict) or set(reviews) - {row["id"] for row in summary["rows"]}:
        raise ValueError("Expected review entries keyed by known case IDs")
    pending, differences = [], {}
    for row in summary["rows"]:
        key, result = row["id"], row["machine"]
        entry = reviews.get(key, {})
        if not isinstance(entry, dict) or not isinstance(entry.get("note", ""), str):
            raise ValueError(f"Malformed review entry: {key}")
        choice = entry.get("choice")
        if choice is None:
            pending.append(key)
            continue
        if choice not in ("correct", "wrong_value", "invalid"):
            raise ValueError(f"Unknown review choice: {key}")
        predicted = result["reason"] if result["validity"] else "invalid"
        if choice != predicted:
            differences[key] = f"human={choice}, machine={predicted}"
            if not entry.get("note", "").strip():
                pending.append(key)
    return pending, differences


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "artifacts/verifier-audit")
    parser.add_argument("--review", type=Path, help="Check an exported review JSON against fresh predictions")
    args = parser.parse_args()
    path = ROOT / "tests/regression/verifier_cases.jsonl"
    rows = []
    for line in path.read_bytes().splitlines():
        case = json.loads(line)
        result = verifier.verify(case, case["completion"], finish_reason=case["finish_reason"])
        rows.append({**case, "machine": asdict(result)})
    if len(rows) < 100 or len({r["id"] for r in rows}) != len(rows):
        raise ValueError("Expected at least 100 cases with distinct IDs")
    summary = {
        "version": verifier.VERSION,
        "cases_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "verifier_sha256": hashlib.sha256(Path(verifier.__file__).read_bytes()).hexdigest(),
        "rows": rows,
    }
    mismatches = [r["id"] for r in rows if r["machine"]["reason"] != r["expected"]]
    print(f"automatic_mismatches={mismatches}")
    if args.review:
        try:
            pending, differences = check_review(summary, json.loads(args.review.read_bytes()))
        except (OSError, ValueError) as error:
            parser.error(str(error))
        print(f"cases={len(rows)} pending={pending}")
        print(f"disagreements={differences}")
        status = "INCOMPLETE" if pending else "NEEDS_REVIEW" if differences or mismatches else "MATCH"
        print(f"review_check={status}")
        return int(status != "MATCH")
    payload = json.dumps(summary, ensure_ascii=True, sort_keys=True).replace("<", "\\u003c")
    template = Path(__file__).with_name("verifier_review.html").read_text(encoding="utf-8")
    html = template.replace("/*AUDIT_DATA*/", payload).encode("utf-8")
    digest = hashlib.sha256(html).hexdigest()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    output = args.output_dir / f"review-{digest[:12]}.html"
    if not output.exists():
        output.write_bytes(html)
    elif output.read_bytes() != html:
        raise ValueError(f"Existing review file differs: {output}")
    counts = Counter(r["machine"]["reason"] for r in rows)
    print(f"review={output}")
    print(f"cases={len(rows)} reasons={dict(counts)}")
    print("human_review=REQUIRED")
    return int(bool(mismatches))


if __name__ == "__main__":
    raise SystemExit(main())
