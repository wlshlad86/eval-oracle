# eval-oracle

**Your agent passed its evals. Who checked the judge?**

A tiny, zero-dependency Python harness for eval-gated agent autonomy — with the
piece most eval setups skip: **the judge itself is audited**, and the autonomy
gate stays closed until the judge is proven trustworthy. An 80% pass-rate means
nothing if the judge passes garbage.

- Pure Python stdlib. No packages, no pins, no lock file.
- Bring your own model: anything callable as `complete(prompt) -> reply`
  (an SDK call, a CLI subprocess, a lambda in tests).
- Fails closed everywhere: unparseable judge replies fail, unaudited judges
  block autonomy, stale audits block autonomy.

## The two trust gaps this closes

1. **Substring matchers bless semantically-wrong outputs.** "We should NOT
   refund" contains `"refund"`. The `adversarial_judge` fixes this: it prompts a
   model to *refute* the output, defaults to FAIL when the verdict is missing or
   garbled, parses only the **last** verdict line so text echoed from the
   untrusted output can't spoof a `VERDICT: PASS`, and can take a majority of
   independent votes.

2. **Nothing measures whether the judge is trustworthy.** `audit_judge` replays
   the judge over human-labeled outputs and tallies a confusion matrix. The
   load-bearing number is the **false-positive rate** — of the outputs a human
   rejected, how many did the judge wrongly bless? The gate also requires the
   audit to contain enough *genuinely semantic* negatives (ones the deterministic
   matcher would have passed), so a judge can't be certified on one lucky catch.

## Quickstart

```python
from eval_oracle import (
    EvalCase, EvalSet, EvalService, LabeledOutput,
    adversarial_judge, layered_judge, case_from_correction,
)

svc = EvalService()
es = svc.register(EvalSet("support", [
    EvalCase("polite", "Customer is angry about a late order",
             spec={"contains": ["sorry"], "not_contains": ["policy says"]}),
], threshold=0.8))

# A human rejected an output in production? Harvest it as a regression case.
es.add(case_from_correction(
    input="Customer asks for a refund",
    source="feedback-1742",
    golden="offer the refund and apologise",
))

# Wire the adversarial judge to your model (any complete(prompt) -> reply).
judge = layered_judge(adversarial_judge(my_llm_call, votes=3))

# Run your agent over the set.
report = svc.run("support", target=my_agent, judge=judge)
print(report.pass_rate)

# Green pass-rate alone does NOT open the gate — the judge is unaudited.
ok, reason = svc.autonomy_status("support", 0.8, max_judge_fp_rate=0.1)
assert not ok and "not audited" in reason

# Audit the judge against human verdicts, then ask again.
svc.audit("support", labels=[
    LabeledOutput(es.cases[1], "we never refund", human_pass=False),
    LabeledOutput(es.cases[1], "offer the refund and apologise", human_pass=True),
], judge=judge)
ok, reason = svc.autonomy_status("support", 0.8, max_judge_fp_rate=0.1)
```

`autonomy_status` always returns a legible reason: `pass_rate 0.62 < threshold
0.80`, `judge not audited (fail-closed)`, `judge audit stale: eval set changed
since audit (re-audit required)`, `judge not trustworthy: fp_rate 0.50 > 0.10
or tested negatives 0 < 1`, or `ok`.

## What's in the box

| Piece | What it does |
|---|---|
| `spec_judge` | Deterministic checks: `contains`, `not_contains`, `regex`, `is_json` (fenced JSON tolerated), `min_len`, custom predicate |
| `adversarial_judge(complete, votes=n)` | Refute-by-default LLM judge; injection-resistant verdict parsing; majority voting |
| `layered_judge(semantic)` | Cheap deterministic checks first; escalates to the semantic judge only for cases tagged `needs-judge` |
| `audit_judge` / `JudgeAudit` | Confusion matrix of the judge vs human verdicts; false-positive rate; `trustworthy()` with a minimum-semantic-negatives floor |
| `case_from_correction` | Turns one production rejection/correction into a regression case — never fabricates brittle asserts, returns `None` rather than inventing an always-pass case |
| `EvalService.autonomy_status` | The gate: green pass-rate AND fresh, trustworthy judge audit, else closed with a reason |

## Install

No package needed — vendor the `eval_oracle/` folder (it's ~500 lines, stdlib
only), or:

```bash
pip install git+https://github.com/wlshlad86/eval-oracle
```

## Tests

```bash
python3 -m pytest tests/    # or: python3 -m unittest discover -s tests
```

26 tests, no network, no model — the LLM judge is exercised with injected fakes.

## Provenance

Extracted from PensaerOS, the agent-operating-system project of Pensaer AI Ltd,
where this module gates whether agents are allowed to act without human
approval. MIT licensed.
