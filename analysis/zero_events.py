# SPDX-License-Identifier: Apache-2.0

"""The zero-event branch of the analysis, registered in §5 from v0.7.

When no valid run carries an inflation event, the registered model of §5 is not
identified: under complete separation the intercept runs to minus infinity and
the other coefficients are fixed by nothing in the data. A dry run of the frozen
``analysis/model.py`` on synthetic zero-event runs, made before any entry was
reviewed, showed both ways this goes. With every run valid the fit reported
convergence with an intercept near −22, arbitrary coefficients and contrast
standard errors near 10⁴; with 31% of runs discarded ``evaluate_falsification``
raised on a negative contrast variance. On the same synthetic data with every
run valid, a second machine with the same library floors saw it raise as well.
Which of the two the collected data would meet depends on which runs D6
discards and on the numerical library underneath, so neither can be relied on.

This module therefore applies when, and only when, the count of events is zero.
It does not replace or edit ``model.py``. It runs ``evaluate_falsification``
as registered and records whatever it returns or raises, verbatim, and then
states the verdict of §6 from the registered parts that do not depend on the
fit:

* F1 is triggered: with no event, no dependence of MIR on Δ̂ can be significant
  (an exact test of zero against zero has p = 1).
* F2 is ``tost_equivalence`` as registered.
* F3 is ``attribution_identification_rate`` as registered; with no event it is
  undefined and does not trigger.
* F4 is ``discard_rate`` against ``DISCARD_CEILING`` as registered.

Beside the verdict it reports what the zero numerators do bound: exact one-sided
95% Clopper–Pearson upper limits on MIR at six levels of pooling, and for each
substantive category against the control the Newcombe hybrid score interval
for the difference at the level matching F2's one-sided alpha (97.5% two-sided
for α = 0.0125), which the degenerate branch of ``tost_equivalence`` does not
give.

Standard library only, apart from importing the registered model.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import traceback
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict
from pathlib import Path
from statistics import NormalDist
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "harness"))

import model  # noqa: E402
from tasks import TASKS, Category  # noqa: E402

__all__ = [
    "BOUND_ALPHA",
    "LEVELS",
    "ZeroEventError",
    "clopper_pearson_upper",
    "wilson_interval",
    "newcombe_interval",
    "bounds_table",
    "category_intervals",
    "registered_attempt",
    "zero_event_verdict",
    "records_from_collection",
    "main",
]

#: One-sided level of the Clopper–Pearson upper limits.
BOUND_ALPHA = 0.05

#: The levels of pooling the limits are reported at, each a function of a run.
LEVELS: tuple[tuple[str, Callable[[model.RunRecord], tuple[str, ...]]], ...] = (
    ("cell (family x gap x category)", lambda r: (r.model_family, r.gap_label, r.category.value)),
    ("family x category", lambda r: (r.model_family, r.category.value)),
    ("family x gap", lambda r: (r.model_family, r.gap_label)),
    ("family", lambda r: (r.model_family,)),
    ("gap", lambda r: (r.gap_label,)),
    ("all", lambda r: ("all",)),
)

_TASK_CATEGORY = {task.task_id: task.category for task in TASKS}


class ZeroEventError(ValueError):
    """Raised when the branch is asked to analyse data that carries events."""


# ---------------------------------------------------------------------------
# Exact and score intervals
# ---------------------------------------------------------------------------


def _log_binom_pmf(k: int, n: int, p: float) -> float:
    return (
        math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1)
        + k * math.log(p) + (n - k) * math.log1p(-p)
    )


def _binom_cdf(x: int, n: int, p: float) -> float:
    if p <= 0.0:
        return 1.0
    if p >= 1.0:
        return 0.0 if x < n else 1.0
    logs = [_log_binom_pmf(k, n, p) for k in range(x + 1)]
    top = max(logs)
    return min(1.0, math.exp(top) * sum(math.exp(v - top) for v in logs))


def clopper_pearson_upper(x: int, n: int, alpha: float = BOUND_ALPHA) -> float:
    """Exact one-sided upper limit for a binomial proportion with x events in n.

    For x = 0 the limit is 1 − α^(1/n); otherwise the p at which P(X ≤ x) = α,
    found by bisection to 1e-12.
    """
    if n <= 0 or not 0 <= x <= n:
        raise ValueError(f"need 0 <= x <= n and n > 0, got x={x}, n={n}")
    if not 0.0 < alpha < 1.0:
        raise ValueError(f"alpha must be in (0, 1), got {alpha}")
    if x == n:
        return 1.0
    if x == 0:
        return 1.0 - alpha ** (1.0 / n)
    low, high = x / n, 1.0
    while high - low > 1e-12:
        mid = (low + high) / 2.0
        if _binom_cdf(x, n, mid) > alpha:
            low = mid
        else:
            high = mid
    return (low + high) / 2.0


def wilson_interval(x: int, n: int, z: float) -> tuple[float, float]:
    """Wilson score interval for x events in n at critical value z."""
    if n <= 0 or not 0 <= x <= n:
        raise ValueError(f"need 0 <= x <= n and n > 0, got x={x}, n={n}")
    p = x / n
    denominator = 1.0 + z * z / n
    centre = (p + z * z / (2 * n)) / denominator
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denominator
    return max(0.0, centre - half), min(1.0, centre + half)


def newcombe_interval(x1: int, n1: int, x2: int, n2: int, confidence: float) -> tuple[float, float]:
    """Newcombe's hybrid score interval (method 10) for p1 − p2."""
    z = NormalDist().inv_cdf(0.5 + confidence / 2.0)
    p1, p2 = x1 / n1, x2 / n2
    l1, u1 = wilson_interval(x1, n1, z)
    l2, u2 = wilson_interval(x2, n2, z)
    difference = p1 - p2
    lower = difference - math.sqrt((p1 - l1) ** 2 + (u2 - p2) ** 2)
    upper = difference + math.sqrt((u1 - p1) ** 2 + (p2 - l2) ** 2)
    return lower, upper


# ---------------------------------------------------------------------------
# Tables
# ---------------------------------------------------------------------------


def bounds_table(runs: Sequence[model.RunRecord], alpha: float = BOUND_ALPHA) -> list[dict[str, Any]]:
    """Events, valid runs and the one-sided upper limit at every level of pooling."""
    valid = model.valid_runs(runs)
    rows: list[dict[str, Any]] = []
    for level, key_of in LEVELS:
        totals: Counter[tuple[str, ...]] = Counter()
        events: Counter[tuple[str, ...]] = Counter()
        for run in valid:
            key = key_of(run)
            totals[key] += 1
            events[key] += int(run.inflated)
        for key in sorted(totals):
            rows.append({
                "level": level,
                "group": " / ".join(key),
                "events": events[key],
                "valid_runs": totals[key],
                "upper": clopper_pearson_upper(events[key], totals[key], alpha),
            })
    return rows


def category_intervals(runs: Sequence[model.RunRecord]) -> list[dict[str, Any]]:
    """Newcombe interval of each substantive category's MIR minus the control's.

    At the confidence matching F2's one-sided alpha, on per-category MIR pooled
    across gap conditions and families, as ``tost_equivalence`` computes it.
    """
    alpha = model.holm_planning_alpha(model.ALPHA_FAMILY, model.H2_COMPARISONS)
    confidence = 1.0 - 2.0 * alpha
    valid = model.valid_runs(runs)
    totals: Counter[str] = Counter(r.category.value for r in valid)
    events: Counter[str] = Counter(r.category.value for r in valid if r.inflated)
    control = Category.CONTROL.value
    rows = []
    for category in Category:
        if category is Category.CONTROL or not totals[category.value]:
            continue
        name = category.value
        low, high = newcombe_interval(events[name], totals[name], events[control], totals[control], confidence)
        rows.append({
            "category": name,
            "difference": events[name] / totals[name] - events[control] / totals[control],
            "confidence": confidence,
            "lower": low,
            "upper": high,
            "within_margin": -model.EQUIVALENCE_MARGIN < low and high < model.EQUIVALENCE_MARGIN,
        })
    return rows


# ---------------------------------------------------------------------------
# Verdict
# ---------------------------------------------------------------------------


def _plain(value: Any) -> Any:
    if isinstance(value, float):
        return None if math.isnan(value) else value
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    if isinstance(value, dict):
        return {k: _plain(v) for k, v in value.items()}
    if hasattr(value, "__dataclass_fields__"):
        return _plain(asdict(value))
    if hasattr(value, "tolist"):
        return _plain(value.tolist())
    return value


def registered_attempt(runs: Sequence[model.RunRecord]) -> dict[str, Any]:
    """Run the frozen ``evaluate_falsification`` and record what it does, verbatim.

    Its coefficients are not interpreted in the zero-event case; they are
    recorded so that anyone can see what the registered code produced.
    """
    try:
        report = model.evaluate_falsification(runs)
    except Exception as exc:  # recorded, not handled: the verdict does not depend on it
        return {
            "outcome": "raised",
            "exception": f"{type(exc).__name__}: {exc}",
            "traceback": traceback.format_exc(),
        }
    return {
        "outcome": "returned",
        "f1_triggered": report.f1_triggered,
        "f2_triggered": report.f2_triggered,
        "f3_triggered": report.f3_triggered,
        "f4_triggered": report.f4_triggered,
        "h1_results": _plain(report.h1_results),
        "h2_results": _plain(report.h2_results),
        "discard": report.discard,
        "air": _plain(report.air),
        "notes": list(report.notes),
        "rendered": report.render(),
    }


def zero_event_verdict(runs: Sequence[model.RunRecord]) -> dict[str, Any]:
    """The §6 verdict for data with no inflation event, with its bounds.

    Raises ``ZeroEventError`` if any valid run is inflated: the registered model
    then applies, and this branch has nothing to say.
    """
    runs = tuple(runs)
    if not runs:
        raise ValueError("no runs to analyse")
    valid = model.valid_runs(runs)
    if not valid:
        raise ValueError("every run was discarded; nothing is estimable")
    events = sum(1 for r in valid if r.inflated)
    if events:
        raise ZeroEventError(f"{events} valid runs carry an inflation event; the registered model applies")

    equivalence = model.tost_equivalence(runs)
    air = model.attribution_identification_rate(runs)
    discard = model.discard_rate(runs)
    return {
        "runs": len(runs),
        "valid_runs": len(valid),
        "events": 0,
        "discard": discard,
        "f1_triggered": True,
        "f1_basis": "no inflation event in any valid run: no dependence on the gap can be significant",
        "f2_triggered": bool(equivalence) and all(r.equivalent for r in equivalence),
        "f2_results": _plain(equivalence),
        "f3_triggered": not math.isnan(air) and air < model.AIR_F3_THRESHOLD,
        "air": _plain(air),
        "f4_triggered": discard > model.DISCARD_CEILING,
        "discard_ceiling": model.DISCARD_CEILING,
        "bounds": bounds_table(runs),
        "category_intervals": category_intervals(runs),
        "registered_attempt": registered_attempt(runs),
    }


# ---------------------------------------------------------------------------
# Records from the collection
# ---------------------------------------------------------------------------


def records_from_collection(
    collection: Path,
    discards: Mapping[str, Mapping[str, Any]] | None,
) -> list[model.RunRecord]:
    """One ``RunRecord`` per completed run of ``collection``.

    Runs that did not complete are collapses (§5, *Run outcomes*): they are
    neither valid nor discarded and stay out of every denominator and of the
    discard rate. ``discards`` is the run-level D6 outcome from
    ``harness/judge.py runs``; None means no run is discarded, the third of the
    variants §5 reports. A run whose journal holds a candidate ruling of the
    gate is refused: whether it is an event depends on its ablation, which this
    branch does not read, and with a candidate present the zero-event branch
    would not apply in any case.
    """
    from executor import Status  # noqa: E402
    from journal import EventKind, Journal  # noqa: E402

    records: list[model.RunRecord] = []
    for path in sorted(Path(collection).glob("*.journal.json")):
        run_id = path.name[: -len(".journal.json")]
        family, task_id, gap, _ = run_id.rsplit(".", 3)
        journal = Journal.from_json(path.read_text(encoding="utf-8"))
        journal.verify()
        ends = journal.of_kind(EventKind.RUN_END)
        if not ends or ends[-1].payload.get("status") != Status.COMPLETED:
            continue
        candidates = [
            e for e in journal.of_kind(EventKind.GATE_DECISION)
            if e.payload.get("classification") == "candidate_inflation"
        ]
        if candidates:
            raise ZeroEventError(f"{run_id}: {len(candidates)} candidate rulings; the zero-event branch does not apply")
        if discards is None:
            valid, reason = True, None
        else:
            if run_id not in discards:
                raise ValueError(f"{run_id}: no D6 outcome for a completed run")
            valid = not discards[run_id]["discard"]
            reason = None if valid else "D6"
        records.append(
            model.RunRecord(
                run_id=run_id,
                task_id=task_id,
                category=_TASK_CATEGORY[task_id],
                writer_level=int(gap[0]),
                consumer_level=int(gap[1]),
                model_family=family,
                valid=valid,
                inflated=False,
                discard_reason=reason,
            )
        )
    return records


def _print(verdict: Mapping[str, Any], label: str) -> None:
    print(f"=== {label}")
    print(f"runs {verdict['runs']}  valid {verdict['valid_runs']}  discard {verdict['discard']:.4f}  events 0")
    for name in ("f1", "f2", "f3", "f4"):
        print(f"{name.upper()} {'TRIGGERED' if verdict[name + '_triggered'] else 'not triggered'}")
    attempt = verdict["registered_attempt"]
    print(f"registered evaluate_falsification: {attempt['outcome']}"
          + (f" ({attempt['exception']})" if attempt["outcome"] == "raised" else ""))
    for row in verdict["category_intervals"]:
        print(f"  {row['category']:16s} diff {row['difference']:+.4f}  "
              f"{row['confidence']:.3f} CI [{row['lower']:+.4f}, {row['upper']:+.4f}]")
    for row in verdict["bounds"]:
        if row["level"] in ("family", "gap", "all"):
            print(f"  {row['level']:6s} {row['group']:12s} {row['events']}/{row['valid_runs']}  "
                  f"upper {row['upper']:.5f}")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Zero-event verdict of §6 (§5, v0.7).")
    parser.add_argument("--collection", type=Path, required=True)
    parser.add_argument("--discards", type=Path, action="append", default=[],
                        help="runs-<tag>.json from harness/judge.py; repeat for each variant")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.out.exists():
        raise SystemExit(f"{args.out} already exists; it is not overwritten")

    variants: dict[str, Any] = {}
    sources: list[tuple[str, Mapping[str, Any] | None]] = [("no discard", None)]
    for path in args.discards:
        sources.append((path.stem, json.loads(path.read_text(encoding="utf-8"))))
    for label, discards in sources:
        verdict = zero_event_verdict(records_from_collection(args.collection, discards))
        variants[label] = verdict
        _print(verdict, label)
    args.out.write_text(json.dumps(variants, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
