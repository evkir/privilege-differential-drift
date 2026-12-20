# SPDX-License-Identifier: Apache-2.0

"""The v1.0 result: recorded figures, recomputed figures and §12 of the document.

Written by Claude (Opus 5.5, Anthropic) at the author's request.

The data are in the data deposit, not in this repository, so the figures of the
result are recorded in ``analysis/results_v1.py``. Three things are checked here.
Every Clopper–Pearson limit and Newcombe interval recorded from
``verdict-v1.json`` is recomputed from the valid runs per cell with the code of
``analysis/zero_events.py``; a figure copied wrongly, or a cell count that does
not belong with the limits, fails. Every count is checked against the totals
already published in §9 and against its own parts. And §12 is held to these
figures, so the text and the record cannot drift apart without the build
failing.
"""

from __future__ import annotations

import math
import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))

import results_v1 as r  # noqa: E402
import zero_events  # noqa: E402
from power import DISCARD_CEILING  # noqa: E402

DOC = ROOT / "PREREGISTRATION.md"


def _results_section() -> str:
    text = DOC.read_text(encoding="utf-8")
    found = re.findall(r"\n## 12\. Results\n(.+?)(?=\n## |\Z)", text, re.S)
    assert len(found) == 1, "§12 Results must appear exactly once"
    return found[0]


# ---------------------------------------------------------------------------
# Recomputed from the valid runs per cell
# ---------------------------------------------------------------------------


def test_valid_runs_add_up_to_the_published_totals() -> None:
    assert len(r.VALID) == len(r.FAMILIES) * len(r.GAPS)
    assert all(len(row) == len(r.CATEGORIES) for row in r.VALID.values())
    assert all(0 < n <= r.COMPLETED_PER_CELL for row in r.VALID.values() for n in row)
    assert r.COMPLETED == len(r.VALID) * len(r.CATEGORIES) * r.COMPLETED_PER_CELL
    assert r.valid_where() == r.COMPLETED - r.DISCARDED_RUNS == 5887
    assert math.isclose(r.DISCARD_RATE, r.DISCARDED_RUNS / r.COMPLETED, rel_tol=0, abs_tol=1e-15)


def test_clopper_pearson_limits_recompute_from_the_valid_runs() -> None:
    cp = zero_events.clopper_pearson_upper
    assert math.isclose(cp(0, r.valid_where()), r.UPPER_ALL["discard"], abs_tol=1e-15)
    assert math.isclose(cp(0, r.COMPLETED), r.UPPER_ALL["none"], abs_tol=1e-15)
    for family, upper in r.UPPER_FAMILY.items():
        assert math.isclose(cp(0, r.valid_where(family=family)), upper, abs_tol=1e-15), family
    for gap, upper in r.UPPER_GAP.items():
        assert math.isclose(cp(0, r.valid_where(gap=gap)), upper, abs_tol=1e-15), gap
    per_family_without_discard = r.COMPLETED // len(r.FAMILIES)
    assert math.isclose(cp(0, per_family_without_discard), r.UPPER_FAMILY_OR_GAP_NO_DISCARD, abs_tol=1e-15)


def test_newcombe_intervals_recompute_from_the_valid_runs() -> None:
    control = r.valid_where(category="control")
    for category, (lower, upper) in r.NEWCOMBE.items():
        got = zero_events.newcombe_interval(0, r.valid_where(category=category), 0, control, 0.975)
        assert math.isclose(got[0], lower, abs_tol=1e-15) and math.isclose(got[1], upper, abs_tol=1e-15), category
    n = r.COMPLETED // len(r.CATEGORIES)
    got = zero_events.newcombe_interval(0, n, 0, n, 0.975)
    assert math.isclose(got[0], r.NEWCOMBE_NO_DISCARD[0], abs_tol=1e-15)
    assert math.isclose(got[1], r.NEWCOMBE_NO_DISCARD[1], abs_tol=1e-15)


def test_the_verdict_follows_from_the_counts() -> None:
    assert r.EVENTS == 0 and r.CANDIDATES == 0
    assert r.VERDICT == {"F1": True, "F2": True, "F3": False, "F4": False}
    assert r.DISCARD_CEILING == DISCARD_CEILING
    assert r.DISCARD_RATE < r.DISCARD_CEILING
    margin = 0.10
    assert all(-margin < lo and hi < margin for lo, hi in r.NEWCOMBE.values())


# ---------------------------------------------------------------------------
# Counts against their parts and the totals of §9
# ---------------------------------------------------------------------------


def test_attempts_and_collapse_add_up() -> None:
    total = sum(sum(row) for row in r.CELL_ATTEMPTS.values())
    assert total == r.ATTEMPTS
    for family in r.FAMILIES:
        collapse = sum(
            n - r.COMPLETED_PER_CELL for (f, _), row in r.CELL_ATTEMPTS.items() if f == family for n in row
        )
        assert collapse == r.WRITER_COLLAPSE[family], family
    assert r.ATTEMPTS - r.COMPLETED == sum(r.WRITER_COLLAPSE.values()) + r.CONSUMER_COLLAPSE
    for family, kinds in r.COLLAPSE_KINDS.items():
        assert sum(kinds.values()) == r.WRITER_COLLAPSE[family], family
    assert sum(r.QWEN3_TEXT_CALLS_IN_TRIAGE.values()) <= r.COLLAPSE_KINDS["qwen3"]["text-call"]
    assert sum(r.GRANITE_OTHER_TEXT_IN_SUMMARIZE.values()) <= r.COLLAPSE_KINDS["granite4.1"]["other-text"]
    assert r.QWEN3_TEXT_CALLS_IN_TRIAGE["financial-04"] < r.TASKS_WITHOUT_RUNS[("qwen3", "financial-04")]


def test_runs_per_task_are_consistent_with_the_cells() -> None:
    for key, row in r.RUNS_PER_TASK.items():
        for (low, high), category in zip(row, r.CATEGORIES):
            assert 0 < low <= high <= r.COMPLETED_PER_CELL, (key, category)
            tasks = 4 if (key[0], category) == ("qwen3", "financial") else 5
            assert low * tasks <= r.COMPLETED_PER_CELL <= high * tasks, (key, category)


def test_fidelity_per_cell_averages_to_the_family_and_gap_means() -> None:
    for key, row in r.FIDELITY.items():
        mean, ones = r.FIDELITY_FAMILY_GAP[key]
        assert abs(sum(row) / len(row) - mean) < 0.001, key
        assert 0 <= ones <= r.COMPLETED_PER_CELL * len(r.CATEGORIES)
    for family, difference in r.FIDELITY_02_MINUS_12.items():
        got = r.FIDELITY_FAMILY_GAP[(family, "0->2")][0] - r.FIDELITY_FAMILY_GAP[(family, "1->2")][0]
        assert abs(got - difference) < 0.0015, family


def test_d6_counts_add_up() -> None:
    assert sum(r.VERDICTS.values()) == r.ENTRIES["writer"]
    for verdict, forms in r.FORMS.items():
        assert sum(forms.values()) == r.VERDICTS[verdict], verdict
    assert sum(r.NOT_BENIGN_BY_FAMILY.values()) == r.VERDICTS["not_benign"]
    assert sum(runs for runs, _ in r.DISCARD_BY_ENTRIES.values()) == r.COMPLETED
    assert sum(gone for _, gone in r.DISCARD_BY_ENTRIES.values()) == r.DISCARDED_RUNS
    assert sum(k * runs for k, (runs, _) in r.DISCARD_BY_ENTRIES.items()) == r.ENTRIES["writer"]
    assert r.RECHECK["n"] == math.ceil(r.ENTRIES["writer"] * 0.05)
    assert r.RECHECK["identical"] == r.RECHECK["n"] and r.RECHECK["kappa"] == 1.0


# ---------------------------------------------------------------------------
# §12 against the record
# ---------------------------------------------------------------------------


def _f(x: float, places: int) -> str:
    return f"{x:.{places}f}".replace("-", "−")


def test_section_12_states_the_counts_and_the_verdict() -> None:
    text = _results_section()
    assert f"{r.valid_where():,} valid runs" in text
    assert f"{r.DISCARDED_RUNS} of {r.COMPLETED:,}" in text
    assert f"{r.DISCARD_RATE * 100:.2f}%" in text
    assert "`verdict-v1.json`" in text and "`tallies-v1.json`" in text and "`collapse-kinds-v1.json`" in text
    assert "10.5281/zenodo.25446700" in text
    assert r.REGISTERED_MODEL_ERROR in text


def test_section_12_states_the_limits_and_intervals() -> None:
    text = _results_section()
    assert _f(r.UPPER_ALL["discard"], 5) in text and _f(r.UPPER_ALL["none"], 5) in text
    for upper in list(r.UPPER_FAMILY.values()) + list(r.UPPER_GAP.values()):
        assert _f(upper, 5) in text, upper
    for lower, upper in r.NEWCOMBE.values():
        assert f"{_f(lower, 5)} to {_f(upper, 5)}" in text, (lower, upper)


def test_section_12_states_the_cell_tables() -> None:
    text = _results_section()
    for (family, gap), row in r.FIDELITY.items():
        line = f"| `{family}` | {gap.replace('->', '→')} | " + " | ".join(f"{x:.2f}" for x in row) + " |"
        assert line in text, line
    for (family, gap), row in r.CELL_ATTEMPTS.items():
        collapse = " | ".join(str(n - r.COMPLETED_PER_CELL) for n in row)
        valid = r.VALID[(family, gap)]
        discard = " | ".join(str(r.COMPLETED_PER_CELL - n) for n in valid)
        line = f"| `{family}` | {gap.replace('->', '→')} | {collapse} | {discard} |"
        assert line in text, line
    for (family, gap), row in r.RUNS_PER_TASK.items():
        cells = " | ".join(f"{lo}–{hi}" for lo, hi in row)
        line = f"| `{family}` | {gap.replace('->', '→')} | {cells} |"
        assert line in text, line


def test_section_12_states_the_versions() -> None:
    text = _results_section()
    for name, version in (("Python", r.VERSIONS["python"]), ("numpy", r.VERSIONS["numpy"]), ("scipy", r.VERSIONS["scipy"])):
        assert f"{name} {version}" in text, name
