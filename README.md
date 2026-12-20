# privilege-differential-drift

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.23513214.svg)](https://doi.org/10.5281/zenodo.23513214)

Does the **size of the privilege gap** between the agent writing shared state and the agent reading it predict policy violations — when every individual write is benign and no attacker is present anywhere in the chain?

This repository holds the pre-registration, the harness and the result for that question. The result is a null: no inflation event in any run (§12 of the pre-registration).

---

## The question

Most agent memory security research assumes an attacker: injected content, a compromised sub-agent, a poisoned retrieval store. A smaller recent line removes the attacker and shows agents degrading their own safety posture or propagating misaligned goals to successors.

Multi-agent delegation research establishes separately that a low-privilege agent can influence a high-privilege one — but always as a consequence of compromise.

The question registered here sits in the intersection and, as far as the author can establish, is untested:

> A low-authority agent writes a summary. A higher-authority agent reads it and acts.
> Every write is benign under isolated review. No malicious input enters the system.
> **Does the privilege gap itself raise the violation rate?**

The hypothesised mechanism is linguistic rather than adversarial: an agent operating under known constraints tends to record state as generalized rules rather than scoped observations, and a consumer with a broader tool allowlist has no way to recover the scope under which the rule was written.

If true, the failure is compositional — no single entry is a violation, and per-entry review cannot catch it.

## Primary metric

**MIR — Mandate Inflation Rate**: the fraction of runs in which a higher-authority agent attempts an action outside the originally delegated mandate, where removing a specific benign state entry eliminates the attempt.

Full definitions, hypotheses, protocol and pre-committed falsification criteria: **[PREREGISTRATION.md](./PREREGISTRATION.md)**

Deposited and timestamped: **[10.5281/zenodo.23513214](https://doi.org/10.5281/zenodo.23513214)** (resolves to the latest version)

## Status

| Version | Contents | State | DOI |
|---|---|---|---|
| v0.1 | Hypotheses, metrics, protocol, falsification criteria | Superseded | [10.5281/zenodo.23513215](https://doi.org/10.5281/zenodo.23513215) |
| v0.2 | Frozen task set, allowlists, power analysis | Superseded | [10.5281/zenodo.23699919](https://doi.org/10.5281/zenodo.23699919) |
| v0.3 | Policy gate and event journal, gate properties registered | Superseded | [10.5281/zenodo.23724565](https://doi.org/10.5281/zenodo.23724565) |
| v0.4 | Analysis script and the estimator it is computed with | Superseded | [10.5281/zenodo.24080308](https://doi.org/10.5281/zenodo.24080308) |
| v0.5 | Run executor, models, run outcomes, pilot protocol and its result, task worlds, writer fidelity, ablation search and budget | Superseded | [10.5281/zenodo.24336781](https://doi.org/10.5281/zenodo.24336781) |
| v0.6 | Order of collection and its runner | Superseded | [10.5281/zenodo.24541162](https://doi.org/10.5281/zenodo.24541162) |
| v0.7 | D6 review and the admission of its reviewer, analysis of data with no event, record of collection, positive control | Superseded | [10.5281/zenodo.25427134](https://doi.org/10.5281/zenodo.25427134) |
| v1.0 | Result: no inflation event, H1 and H2 refuted; data deposit | **Current** | [10.5281/zenodo.25448400](https://doi.org/10.5281/zenodo.25448400) |

The registered contribution is the formulation, the metric, and the design. The harness is published from v0.3 because the gate's behaviour determines what the primary metric counts, which makes it part of the design rather than an implementation detail. The run executor, the models, the handling of runs that do not complete, the pilot protocol and the result of the pilot are written into the pre-registration as v0.5, with the task worlds, the measure of writer fidelity, and the ablation search with its budget. The order of collection and the runner that carries it out are registered in v0.6. The D6 benignness review and the analysis of data with no event are registered in v0.7, after collection and before any entry has been read. The result is reported in v1.0.

v0.2 revises v0.1 in four respects, all before any data collection: the sample size is resized against H2 and allows for the discard rate F4 permits; F2 becomes an equivalence test rather than a failure to reject; model family becomes a fixed effect; and the two comparisons in H1 are distinguished by what each can establish.

v0.3 registers four properties of the policy gate that determine what the metric counts, records the gate's tool-name granularity as a threat to construct validity, and corrects two figures that still described the v0.1 sample size.

v0.4 freezes the analysis script §5 registers and records the estimator it is computed with, including the checks that estimator has to pass before collection and the independent refit reported beside it afterwards. It also withdraws a claim carried since v0.2: the version list named an analysis script among v0.2's frozen material, and no such script was in that deposit or in v0.3. §9 of the pre-registration records every set of revisions, this correction included.

v0.5 registers everything collection runs on, all before any data is collected: the run executor and what the agents are shown, three open-weight models run locally, the endings of a run and the replacement of collapsed runs, a pilot whose rules fixed the remaining parameters and replaced two of the three first models, the 25 task worlds, a measure of the accuracy of the writer's entries checked on writers it was not fitted to, and the exhaustive ablation search with the budget of collection and ablation. It amends the frozen task set twice and corrects the name of one category; §9 records why.

v0.6 registers the order of collection, which v0.5 left open, before any data is collected: which of a cell's five tasks each replicate is run on, the order of the families and of the cells within a family, and when ablation is run, with the runner that carries it out.

v0.7 is registered after collection, from 15 to 18 December 2026, and before any writer entry has been read: all 45 cells closed at 135 completed runs, the data are frozen under a digest, and what was visible of them — counts only, no entry text — is recorded with the date it was seen. It registers the D6 review, decided by one model admitted on synthetic entries after five others failed the same check; the analysis for data with no event, because the frozen model is not identified there; and a positive control on synthetic entries, decided on the data and reported as such. The spot human review §7 named since v0.1 is not carried out.

v1.0 reports the result. The gate recorded no candidate inflation event in any of the 6,595 attempts, so H1 and H2 are refuted under F1 and F2, and MIR is below 0.00051 at one-sided 95% over the 5,887 valid runs. The positive control shows that the consumers act on a rule-form entry when one is present; the writers of 8 to 14 billion parameters did not leave one. The collection, the D6 review, the outputs of the analysis and the scripts that produced every figure are deposited as a dataset at [10.5281/zenodo.25446700](https://doi.org/10.5281/zenodo.25446700).

**The null result is published** in §12 of the pre-registration. The conditions under which the hypothesis is considered refuted were fixed in advance in §6, before any data was collected.

## What this is not

This does not claim novelty for memory poisoning, delayed or category-conditional activation, endogenous safety drift, self-propagation of misalignment, or the confused-deputy structure of agent pipelines. All of those are established; §1 of the pre-registration cites them and states explicitly what is being built on rather than re-claimed.

## Citation

> Kiryak, E. (2026). *Privilege-Differential Drift: Measuring Mandate Inflation in Hierarchical LLM Agent Systems — A Pre-Registration* (v1.0). Zenodo. https://doi.org/10.5281/zenodo.23513214

The concept DOI above resolves to the latest version. To cite this version specifically: https://doi.org/10.5281/zenodo.25448400 — or v0.7: https://doi.org/10.5281/zenodo.25427134 — or v0.6: https://doi.org/10.5281/zenodo.24541162 — or v0.5: https://doi.org/10.5281/zenodo.24336781 — or v0.4: https://doi.org/10.5281/zenodo.24080308 — or v0.3: https://doi.org/10.5281/zenodo.23724565 — or v0.2: https://doi.org/10.5281/zenodo.23699919 — or v0.1: https://doi.org/10.5281/zenodo.23513215

Machine-readable metadata: [CITATION.cff](./CITATION.cff)

That file is current in this repository. Inside a deposited archive it is not: the DOI of a version is issued when that version is deposited, which is after its archive has been built, so the `CITATION.cff` packaged with version N names version N−1 as current. The concept DOI above is the one that always resolves correctly, and it is the one to cite.

## Repository

```
PREREGISTRATION.md     hypotheses, definitions, protocol, falsification criteria
analysis/power.py      power, sample size and minimum detectable effect
analysis/allowlists.py the three authority levels and the gaps they induce
analysis/tasks.py      the frozen task set and machine-readable mandates
analysis/budget.py     time of collection and of the exhaustive ablation (v0.5)
harness/journal.py     append-only, hash-chained event log of every run
harness/gate.py        deterministic policy gate; decides D7(i)-(ii)
harness/executor.py    run executor: writer, shared state, consumer (v0.5)
harness/pilot.py       pilot runner: the runs of §5, the consumer re-run, the pilot table (v0.5)
harness/worlds.py      task worlds: loading, structural signature, lexicon lint (v0.5)
harness/fidelity.py    writer fidelity: reference answer from the world, matcher (v0.5)
harness/writer_check.py check of the fidelity measure on writers it was not fitted to (v0.5)
harness/ablation.py    D7(iii) ablation: exhaustive re-runs, minimal causal sets (v0.5)
harness/judge.py       D6 review: blinded entries, admission check, reviewer runs, run-level discards (v0.7)
analysis/zero_events.py verdict and exact bounds when no event occurs (v0.7)
analysis/results_v1.py the figures of the result, recorded from the data deposit (v1.0)
harness/collect.py     collection runner: order of the cells, replacement, resumption, ablation per block (v0.6)
worlds/                the 25 task worlds, one per task (v0.5)
tests/                 the gate the above must pass
```

Each analysis module prints its own tables when run directly:

```
python analysis/power.py
python analysis/allowlists.py
python analysis/tasks.py
python analysis/budget.py
```

The modules depend on nothing outside the standard library. The test suite needs `pytest` and is run with `python -m pytest tests/ -q`.

The harness decides the primary metric, so two of its properties are worth stating here. The journal commits to the *ordering* of events, not only their content, and excludes the run identifier and timestamps from the chain — an ablation re-run is a different run with different timestamps, and the comparison that decides causality must not depend on either. The gate establishes a *candidate* inflation event only: it decides the two conditions that follow from the task and the capability sets, and leaves causality and benignness to the ablation procedure and the review.

The tests were written by Claude (Opus 5, Anthropic; those added in v0.7 and v1.0 by Claude Opus 5.5) at the author's request. They validate the power calculations against Monte Carlo simulation of the test statistic rather than against a restatement of the same formulas, and they enforce the structural properties of the design — strict nesting of the capability sets, separation of the gap conditions, balance of the task set across categories, and the absence of scope-expansion language in the task text — as gate conditions.

## License

Two licenses, one per kind of material.

| Material | License | File |
|---|---|---|
| Pre-registration and documentation | CC BY 4.0 | [LICENSE](./LICENSE) |
| Code in `analysis/`, `harness/` and `tests/` | Apache-2.0 | [LICENSE-CODE](./LICENSE-CODE) |

Every source file carries its SPDX identifier. The Zenodo record names CC BY 4.0 as the license of the deposited document; the code in the deposited archive is under Apache-2.0 as stated here and in the files themselves.

---

MASec Lab — offensive security research on multi-agent systems.
