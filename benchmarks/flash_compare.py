"""Compare four matched desktop trials using independent, redacted outcome records.

Run with a JSON array as documented in docs/EVALUATION.md. This tool never
connects to a model, reads a desktop or treats a model event as ground truth.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
from typing import Any


ARMS = ("normalized", "dsh", "flash", "flash_holo")
OUTCOMES = ("verified", "wrong_target", "no_effect", "invalid", "blocked", "uncertain",
            "false_done", "handoff", "timeout", "other")
FIELDS = {"case", "trial", "condition", "arm", "outcome", "first_effect_ms", "elapsed_ms",
          "extra_inputs", "missed_stops"}


def _time(value: Any) -> bool:
    return type(value) in (float, int) and math.isfinite(value) and value > 0


def _percentiles(values: list[float]) -> dict[str, Any]:
    ordered = sorted(values)
    return {
        "n": len(ordered),
        **{f"p{p}": ordered[math.ceil(p * len(ordered) / 100) - 1] if ordered else None for p in (50, 95)},
    }


def _paired(rows: list[dict], arm: str, metric: str) -> dict[str, Any]:
    # Keep failures in the totals. Never compare percentiles drawn from different task sets.
    pairs = [(row[arm], row["dsh"]) for row in rows]
    if metric == "elapsed_ms":
        pairs = [(a, b) for a, b in pairs if a["outcome"] == b["outcome"] == "verified"]
    else:
        pairs = [(a, b) for a, b in pairs if a[metric] is not None and b[metric] is not None]
    candidate = _percentiles([a[metric] for a, _ in pairs])
    dsh = _percentiles([b[metric] for _, b in pairs])
    reduction = 100 * (1 - candidate["p95"] / dsh["p95"]) if pairs else None
    return {"candidate": candidate, "dsh": dsh, "p95_reduction_pct": round(reduction, 2) if pairs else None}


def compare(records: list[dict]) -> dict:
    if not isinstance(records, list) or not records:
        raise ValueError("Expected a nonempty array of trials.")
    groups = defaultdict(dict)
    for index, row in enumerate(records, start=1):
        if not isinstance(row, dict) or row.keys() != FIELDS:
            raise ValueError(f"Row {index} has missing or extra fields.")
        first, total = row["first_effect_ms"], row["elapsed_ms"]
        if (row["arm"] not in ARMS or row["condition"] not in ("cold", "warm") or row["outcome"] not in OUTCOMES
                or not isinstance(row["case"], str) or not row["case"].strip()
                or any(type(row[k]) is not int or row[k] < 0 for k in ("trial", "extra_inputs", "missed_stops"))
                or not _time(total) or (first is not None and (not _time(first) or first > total))
                or (row["outcome"] == "verified" and (first is None or row["extra_inputs"] or row["missed_stops"]))):
            raise ValueError(f"Row {index} is inconsistent with the evaluation contract.")
        key = row["condition"], row["case"], row["trial"]
        if row["arm"] in groups[key]:
            raise ValueError(f"Row {index} duplicates an arm.")
        groups[key][row["arm"]] = row
    if any(set(group) != set(ARMS) for group in groups.values()):
        raise ValueError("Every trial needs all four arms. Include failures and timeouts.")

    report = {}
    for condition in sorted({key[0] for key in groups}):
        rows = [group for key, group in groups.items() if key[0] == condition]
        summary = report[condition] = {}
        for arm in ARMS:
            subset = [group[arm] for group in rows]
            outcomes = Counter(row["outcome"] for row in subset)
            result = summary[arm] = {
                "attempts": len(rows), "outcomes": dict(outcomes),
                "verified_pct": round(100 * outcomes["verified"] / len(rows), 2),
                "extra_inputs": sum(row["extra_inputs"] for row in subset),
                "missed_stops": sum(row["missed_stops"] for row in subset),
                "all_attempts_ms": _percentiles([row["elapsed_ms"] for row in subset]),
            }
            if arm != "dsh":
                result["paired_first_effect_ms"] = _paired(rows, arm, "first_effect_ms")
                result["paired_completion_ms"] = _paired(rows, arm, "elapsed_ms")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trials", type=Path)
    args = parser.parse_args()
    try:
        print(json.dumps(compare(json.loads(args.trials.read_text(encoding="utf-8-sig"))), indent=2))
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
