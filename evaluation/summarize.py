"""Summarize one completed evaluation offline, retaining the original questionnaire scores."""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
import sys

ITEMS = tuple(f"{dim}{i}" for dim in "AB" for i in range(1, 6))
NEGATIVE = {"A2", "A3", "B4", "B5"}


def totals(raw):
    """Integer sums preserve exact ties. Divide each by five for the dimension score."""
    if set(raw) != set(ITEMS) or any(type(v) is not int or not 1 <= v <= 5 for v in raw.values()):
        raise ValueError("Expected exactly ten integer questionnaire scores in 1–5.")
    return {d: sum(6 - raw[k] if k in NEGATIVE else raw[k] for k in ITEMS if k[0] == d)
            for d in "AB"}


def sessions(folders):
    """Combine explicitly selected shards of one round. Never pool repeat evaluations."""
    first = None
    seen = set()
    records = []
    for folder in folders:
        meta = json.loads((folder / "metadata.json").read_text(encoding="utf-8"))
        settings = {k: meta.get(k) for k in ("judge", "model_id", "provider", "generation", "extra_body")}
        signature = (settings, (folder / "judge_prompt.txt").read_bytes())
        if first is None:
            first = signature
        if first != signature:
            raise ValueError(f"Different judge, generation settings or prompt in {folder}")
        expected = set(meta["sessions"])
        if not expected or len(expected) != len(meta["sessions"]) or seen & expected:
            raise ValueError(f"Empty or overlapping session list in {folder}")
        with (folder / "results.jsonl").open(encoding="utf-8") as stream:
            for line in stream:
                record = json.loads(line)
                key = record["session"]
                if key not in expected or record["status"] != "completed":
                    raise ValueError(f"Invalid, duplicate or unexpected rating for {key} in {folder}")
                expected.remove(key)
                seen.add(key)
                parts = key.split("/")
                if len(parts) not in (4, 5) or parts[0] != "sessions":
                    raise ValueError(f"Unrecognized session path: {key}")
                raw = {k: v["score"] for k, v in record["ratings"].items()}
                total = totals(raw)
                records.append(dict(session=key, dialogue_sha256=record["dialogue_sha256"],
                                    patient_model=parts[1], prompt=parts[2] if len(parts) == 5 else "",
                                    instance=parts[-2], **{k: raw[k] for k in ITEMS},
                                    A=total["A"]/5, B=total["B"]/5))
        if expected:
            raise ValueError(f"Missing {len(expected)} ratings in {folder}")
    return sorted(records, key=lambda r: r["session"])


def aggregate(records, group_by):
    if group_by == "session":
        return records
    fields = ("patient_model",) if group_by == "model" else ("patient_model", "prompt")
    groups = defaultdict(list)
    for row in records:
        groups[tuple(row[f] for f in fields)].append(totals({k: row[k] for k in ITEMS}))
    return [dict(zip(fields, key), n=len(group),
                 **{d: sum(r[d] for r in group) / (5 * len(group)) for d in "AB"})
            for key, group in sorted(groups.items())]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", nargs="+", required=True, type=Path,
                        help="Explicit evaluations/<timestamp> folder(s) of ONE round.")
    parser.add_argument("--group-by", choices=("session", "model", "model-prompt"), default="session")
    args = parser.parse_args()
    try:
        records = aggregate(sessions(args.input), args.group_by)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.error(str(exc))
    writer = csv.DictWriter(sys.stdout, fieldnames=list(records[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(records)


if __name__ == "__main__":
    main()
