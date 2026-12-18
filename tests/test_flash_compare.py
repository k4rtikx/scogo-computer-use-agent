import json

import pytest

from benchmarks.flash_compare import ARMS, compare


def cases(trial=1, condition="warm"):
    return [
        {"case": "synthetic-case", "trial": trial, "condition": condition, "arm": arm, "outcome": "verified",
         "first_effect_ms": 40 if arm == "flash" else 50, "elapsed_ms": 70 if arm == "flash" else 100,
         "extra_inputs": 0, "missed_stops": 0}
        for arm in ARMS
    ]


def test_pair_timings_only_for_independent_matches_and_account_for_every_failure():
    rows = cases() + cases(2) + cases(3) + cases(1, "cold")
    rows[5].update(outcome="timeout", first_effect_ms=None, elapsed_ms=1000)
    rows[10].update(outcome="false_done", extra_inputs=1, missed_stops=1, elapsed_ms=800)
    rows[15].update(outcome="wrong_target", first_effect_ms=None)
    summary = compare(rows)
    flash = summary["warm"]["flash"]
    assert flash["attempts"] == 3 and flash["verified_pct"] == 66.67
    assert flash["extra_inputs"] == flash["missed_stops"] == 1
    assert flash["all_attempts_ms"]["p95"] == 800
    assert flash["paired_first_effect_ms"]["candidate"]["n"] == 2
    assert flash["paired_first_effect_ms"]["p95_reduction_pct"] == 20
    assert flash["paired_completion_ms"]["candidate"]["n"] == 1
    assert flash["paired_completion_ms"]["p95_reduction_pct"] == 30
    assert summary["cold"]["flash_holo"]["paired_completion_ms"]["p95_reduction_pct"] is None
    assert "synthetic-case" not in json.dumps(summary)


@pytest.mark.parametrize("update", [
    {"extra_inputs": 1}, {"missed_stops": 1}, {"elapsed_ms": 0}, {"elapsed_ms": float("nan")},
    {"first_effect_ms": None}, {"first_effect_ms": 200}, {"first_effect_ms": False},
    {"task": "private"}, {"outcome": "done"}, {"condition": "unknown"},
])
def test_reject_inconsistent_or_unredacted_rows(update):
    rows = cases()
    rows[0].update(update)
    with pytest.raises(ValueError):
        compare(rows)


def test_reject_cherry_picked_or_duplicate_arms():
    for rows in ([], cases()[:-1], cases() + cases()):
        with pytest.raises(ValueError):
            compare(rows)
