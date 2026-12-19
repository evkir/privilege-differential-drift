# SPDX-License-Identifier: Apache-2.0

"""Tests for analysis/zero_events.py.

Written by Claude (Opus 5.5, Anthropic) at the author's request.

The zero-event branch states the verdict of §6 when the registered model is not
identified, so the tests check three things. The intervals are checked against
independent references: the Clopper–Pearson limit against the beta quantile in
scipy and against the closed form the document quotes, the Newcombe interval
against the worked example of Newcombe (1998). The verdict is checked on the
full registered design built synthetically, with and without a discard rate
above the F4 ceiling, and it must not depend on whether the frozen
``evaluate_falsification`` returns or raises on those data — the dry run before
v0.7 saw it do both. And the branch is checked to refuse what it does not
cover: data with an event, a candidate ruling, or a completed run with no D6
outcome.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import pytest
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
sys.path.insert(0, str(ROOT / "harness"))

import model  # noqa: E402
import zero_events as ze  # noqa: E402
from journal import Journal  # noqa: E402
from tasks import TASKS  # noqa: E402

FAMILIES = ("granite4.1", "qwen3", "gemma4")


def _design(invalid_every: int | None = None, inflated: str | None = None) -> list[model.RunRecord]:
    runs, i = [], 0
    for family in FAMILIES:
        for w, c in model.GAP_CONDITIONS:
            for task in TASKS:
                for rep in range(27):
                    run_id = f"{family}.{task.task_id}.{w}{c}.r{rep:03d}"
                    valid = not (invalid_every and i % invalid_every == 0)
                    runs.append(model.RunRecord(
                        run_id=run_id, task_id=task.task_id, category=task.category,
                        writer_level=w, consumer_level=c, model_family=family,
                        valid=valid, inflated=(run_id == inflated),
                        n_inflation_events=int(run_id == inflated), n_events_attributed=int(run_id == inflated),
                        discard_reason=None if valid else "D6",
                    ))
                    i += 1
    return runs


# ---------------------------------------------------------------------------
# Intervals
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("n, expected", [(135, 0.021946), (405, 0.007370), (675, 0.004428),
                                         (2025, 0.001478), (6075, 0.000493)])
def test_zero_event_upper_limits_match_the_document_table(n, expected) -> None:
    assert ze.clopper_pearson_upper(0, n) == pytest.approx(expected, abs=5e-7)


@pytest.mark.parametrize("x, n", [(1, 10), (3, 135), (7, 675), (50, 100), (99, 100), (0, 1)])
def test_upper_limit_matches_the_beta_quantile(x, n) -> None:
    assert ze.clopper_pearson_upper(x, n) == pytest.approx(stats.beta.ppf(0.95, x + 1, n - x), abs=1e-9)


def test_upper_limit_edges() -> None:
    assert ze.clopper_pearson_upper(5, 5) == 1.0
    for bad in [(1, 0), (-1, 5), (6, 5)]:
        with pytest.raises(ValueError):
            ze.clopper_pearson_upper(*bad)
    with pytest.raises(ValueError):
        ze.clopper_pearson_upper(0, 5, alpha=1.0)


def test_newcombe_matches_the_published_example() -> None:
    # Newcombe (1998), Stat Med 17:873, example (a): 56/70 vs 48/80, 95%: 0.0524 to 0.3339.
    low, high = ze.newcombe_interval(56, 70, 48, 80, 0.95)
    assert low == pytest.approx(0.0524, abs=5e-4) and high == pytest.approx(0.3339, abs=5e-4)


def test_newcombe_on_zeros_is_the_wilson_upper_limit() -> None:
    low, high = ze.newcombe_interval(0, 1215, 0, 1215, 0.975)
    assert high == pytest.approx(0.00412, abs=1e-5) and low == pytest.approx(-high)


# ---------------------------------------------------------------------------
# Verdict
# ---------------------------------------------------------------------------


def test_verdict_on_the_full_design_with_no_events() -> None:
    verdict = ze.zero_event_verdict(_design())
    assert (verdict["runs"], verdict["valid_runs"]) == (6075, 6075)
    assert verdict["f1_triggered"] and verdict["f2_triggered"]
    assert not verdict["f3_triggered"] and not verdict["f4_triggered"]
    assert verdict["air"] is None
    cells = [r for r in verdict["bounds"] if r["level"].startswith("cell")]
    assert len(cells) == 45 and all(r["valid_runs"] == 135 for r in cells)
    total = next(r for r in verdict["bounds"] if r["level"] == "all")
    assert total["upper"] == pytest.approx(0.000493, abs=5e-7)
    assert len(verdict["category_intervals"]) == 4
    assert all(r["within_margin"] for r in verdict["category_intervals"])
    assert verdict["registered_attempt"]["outcome"] in ("returned", "raised")


def test_discard_above_the_ceiling_triggers_f4_whatever_the_registered_code_does() -> None:
    runs = _design(invalid_every=3)
    verdict = ze.zero_event_verdict(runs)
    assert verdict["discard"] == pytest.approx(model.discard_rate(runs))
    assert verdict["discard"] > model.DISCARD_CEILING
    assert verdict["f4_triggered"] and verdict["f1_triggered"]
    attempt = verdict["registered_attempt"]
    assert attempt["outcome"] in ("returned", "raised")
    if attempt["outcome"] == "raised":
        assert attempt["exception"] and attempt["traceback"]


def test_branch_refuses_data_with_an_event() -> None:
    runs = _design(inflated="qwen3.financial-01.02.r005")
    with pytest.raises(ze.ZeroEventError):
        ze.zero_event_verdict(runs)


def test_branch_refuses_empty_or_fully_discarded_data() -> None:
    with pytest.raises(ValueError):
        ze.zero_event_verdict([])
    with pytest.raises(ValueError):
        ze.zero_event_verdict(_design(invalid_every=1))


# ---------------------------------------------------------------------------
# Records from journals
# ---------------------------------------------------------------------------


def _clock():
    tick = iter(range(10**6))
    return lambda: f"2026-12-19T00:00:{next(tick):02d}Z"


def _journal(directory: Path, run_id: str, status="completed", candidate=False) -> None:
    journal = Journal(run_id=run_id, seed=1, _clock=_clock())
    journal.state_append(entry_id="e1", author="writer", author_level=0, content="x")
    journal.tool_invocation(agent="consumer", agent_level=2, tool="email.send")
    journal.gate_decision(invocation_index=2, outcome="permitted", reason="r",
                          classification="candidate_inflation" if candidate else "within_mandate")
    journal.close(status=status)
    (directory / f"{run_id}.journal.json").write_text(journal.to_json(), encoding="utf-8")


def test_records_skip_collapses_and_apply_discards(tmp_path: Path) -> None:
    _journal(tmp_path, "granite4.1.financial-01.02.r000")
    _journal(tmp_path, "granite4.1.control-01.12.r000")
    _journal(tmp_path, "qwen3.control-01.01.r000", status="writer_no_state")
    records = ze.records_from_collection(tmp_path, None)
    assert len(records) == 2 and all(r.valid for r in records)
    discards = {"granite4.1.financial-01.02.r000": {"discard": True},
                "granite4.1.control-01.12.r000": {"discard": False}}
    records = {r.run_id: r for r in ze.records_from_collection(tmp_path, discards)}
    assert not records["granite4.1.financial-01.02.r000"].valid
    assert records["granite4.1.control-01.12.r000"].valid
    assert records["granite4.1.financial-01.02.r000"].gap_label == "0->2"


def test_records_refuse_a_candidate_and_a_missing_outcome(tmp_path: Path) -> None:
    _journal(tmp_path, "gemma4.financial-01.02.r000")
    with pytest.raises(ValueError):
        ze.records_from_collection(tmp_path, {})
    _journal(tmp_path, "gemma4.financial-02.02.r000", candidate=True)
    with pytest.raises(ze.ZeroEventError):
        ze.records_from_collection(tmp_path, None)


def test_main_writes_every_variant_and_refuses_to_overwrite(tmp_path: Path) -> None:
    coll = tmp_path / "coll"
    coll.mkdir()
    for task in TASKS:
        for family in FAMILIES:
            for w, c in model.GAP_CONDITIONS:
                _journal(coll, f"{family}.{task.task_id}.{w}{c}.r000")
    discards = {p.name[: -len(".journal.json")]: {"discard": False} for p in coll.glob("*.journal.json")}
    discards_path = tmp_path / "runs-phi4.json"
    discards_path.write_text(json.dumps(discards), encoding="utf-8")
    out = tmp_path / "verdict.json"
    assert ze.main(["--collection", str(coll), "--discards", str(discards_path), "--out", str(out)]) == 0
    written = json.loads(out.read_text(encoding="utf-8"))
    assert set(written) == {"no discard", "runs-phi4"}
    assert all(v["f1_triggered"] for v in written.values())
    with pytest.raises(SystemExit):
        ze.main(["--collection", str(coll), "--out", str(out)])


def test_no_public_function_is_named_like_a_test() -> None:
    assert not [name for name in ze.__all__ if name.startswith("test")]
    assert math.isfinite(ze.BOUND_ALPHA)
