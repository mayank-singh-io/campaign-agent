# Design decisions

This records why the agent is built the way it is: what was decided, what it costs, and what was rejected. It is written from the notes I kept while building it for the hackathon (the original plan changed once, in section 1). Where something was an assumption rather than a finding, it says so.

The task, in one line: for each scored request, decide which ads to fund, where and for how many whole dollars, from evidence visible at a cutoff date, and explain it with cited numbers.

## 1. Who decides: the model, with Python as the rule-keeper

**Decision.** The model drives the case (it chooses which tools to call, reads the question, the limit notes and the creative, and proposes a plan). Python computes every number and decides whether a plan is allowed.

| The model decides | Python decides |
|---|---|
| which tools to call and when it has enough evidence | what each tool returns: `as_of` filtering, which limit note counts, metrics, statuses |
| how to read the question, the notes and the creative | every number in the output: spend, rates, caps, test cost, dates |
| which (ad, scope) pairs to fund and how many whole dollars | whether the plan is allowed (guardrails) and the final CSV text |
| creative recommendations, comparison design, wording | that every cited id exists and was visible at `as_of` |

**What was rejected: a deterministic planner that calls the model only for odd strings.** The first plan was exactly that: one handler per question template, with the model as a helper. It would have been cheaper and more predictable. I moved away from it for two reasons. The task asks for an agent whose retrieval and reasoning can be inspected, and a template planner shows only that I wrote regexes. And question wording varies; a planner is only as good as its templates.

**What I kept from it.** The deterministic handler is still there as the reference and the fallback (`handlers/fallback.py`, `handlers/question_rules.py`). That gave three things: a plan to compare the model's plan against, a guaranteed valid row when the model cannot finish, and a baseline the model can read through `get_baseline_plan`.

**Cost.** The model sometimes ignores an instruction in the question that the baseline does not read (a shared cap, a contribution number). In the hackathon run a check on pairs of requests that differ by one number showed this in roughly half of the rule-number pairs of the first batch. The fix was not a prompt change but to teach the baseline to read those numbers and to make deviations from it need a quoted rule (G9, G11 below).

## 2. Trust: the model proposes, it never writes numbers

`submit_plan` takes ids and whole dollars. The renderer (`render.py`) writes every metric value and evidence sentence from the computed facts. So a model cannot invent a spend or a rate that ends up in the file; the worst it can do is choose badly, and the guardrails look at choices.

**Alternative not taken: letting the model write the metrics block.** It is the more obvious design (one JSON for the model to fill in). I did not build or measure it, so this is reasoning, not a result: a guardrail that re-checks every number the model typed would be about as much code as computing them, and computing them once is simpler to test.

**First message carries only `get_case`.** An early version prefetched the brief, scopes and performance into the first message. That is cheaper (fewer turns) but it hides whether the model knows what to ask for. I changed it so the model must fetch the facts itself, and added G0, which refuses a plan until the model has actually retrieved scopes and performance. The cost is more model turns per case on a tight quota (see section 6); the gain is that the trace shows the model choosing its own tools.

## 3. Guardrails: hard, soft, and what happens when they fail

Guardrails run inside `submit_plan` and return plain-language errors to the model, which gets at most 3 submits and 8 turns per case.

- **Hard rules** protect correctness: eligibility, caps, whole dollars, budget identity, a confirmed success event and a confirmed secondary metric within its limit, citations visible at `as_of`, numbers that come from tool results, test cost, and the quoted-rule requirements for deviating from the baseline. A plan that breaks one is never accepted, and the same hard error twice sends the case to the deterministic fallback.
- **Soft rules** are style: rationale length, the wording of a decision rule, "use ad_X" sentences. They never cause a fallback by themselves; a missing change clause gets one retry, and after that the last plan is salvaged if the hard rules pass.

**Why split them.** The split was made against the official task text: the rationale is only required to be "a brief explanation"; the 127 to 256 character range and the sentence patterns came from the sample answers, so they are guesses about style, not requirements. Treating them as hard failures would send plans that are correct but worded differently to the fallback and lower the agent share for reasons unrelated to the decision. The split means a plan is rejected for being wrong, not for being unlike the samples.

**Salvage may only change names.** When a plan is accepted after salvage, Python may replace scope ids in the text with region labels and invented arm ids with plain names, then the hard rules run again. It never changes allocations, numbers or findings. The trace records every repair and the route label says so (`agent_repaired`).

The optional LLM judge in `evaluation/` runs after the fact, on a subset, and depends on a free-tier model that sometimes answers "service busy"; it is not part of the decision loop.

## 4. Free text: rules first, and general ones

Limit notes and report definitions carry validity ("signed", "provisional", "superseded", "next cycle", "not approved") in prose. The classifier is a table of ordered regular expressions (`freetext/`), with a coverage command that lists every string no rule recognises. A string with no cue is `UNKNOWN`, and `UNKNOWN` is never usable: failing closed is the safe direction for money.

**Why regexes and not a model.** The notes are short and the lifecycle vocabulary is small; the date rule (`effective_on` and `reported_on` at or before the cutoff) already resolves most conflicts, and the text rule only has to separate "usable" from "not usable" among rows that are already visible. A regex is free, deterministic and testable. The model still reads the raw note itself, and any disagreement with the rule reading is written to the trace.

**What changed for the public repo.** The original rules contained phrase fragments lifted from the dataset's own notes (market names, product phrases). For this repo they were replaced by general lifecycle and keyword patterns. On the dataset's distinct limit strings the validity class, the extracted numbers and the cross-check flag are identical before and after; 1 definition class changed (final to a plain definition, both usable); the informational `kinds` hint shown to the model changed on about one in six strings, most of them notes that are not usable anyway. The trade-off: general patterns are more likely to match something they should not (a note that merely says "must" or "uses" is read as a current note) and I have only measured them on one dataset.

**Rejected for now: a cached model fallback for `UNKNOWN` strings.** It was in the first plan. The rules covered every string in the supplied data, so it was never built, and I do not claim it exists.

## 5. Evidence rules worth writing down

- **Which limit counts.** Keep rows visible by both dates, drop unusable text, take the latest by `(effective_on, reported_on, id)`. On the dataset the date rule and the text rule picked the same row in every group, so text confirms what dates say.
- **A scope with no cap anywhere is uncapped** (the request budget is its only bound). This is an assumption: no worked example covered it. It is listed as a limitation.
- **`remaining_capacity` is a number of outcome units**, so it bounds spend only when units times cost per outcome is lower than the dollar cap. Supported by one worked example, not more.
- **Rounding follows Python `round`, not half-up.** All the exact ties in the samples agreed with Python's rule; for ties that are not exactly representable there was no evidence, and the worst case is one cent.
- **Pending is not zero.** A blank count whose settle date is after the cutoff is pending and is never funded and never shown as 0.

## 6. Quota and caching

The model runs on free tiers only, so quota is a design constraint, not a detail.

- **Every model turn is cached by the hash of its full input** (system prompt version, tool declarations, the conversation so far). Re-running, resuming after a crash and replaying offline cost zero calls, and a replay needs no key.
- **The cache key does not include the model name.** An answer recorded from any model is replayed for the same input. That is what makes a pool of models cheap, and it is also a risk: a weaker model's answer can be served where a stronger one would have been asked. The usage ledger records which model answered, and the evaluator reports results per answering model.
- **A model pool with per-model counters.** Free-tier daily limits are per model, so the loop moves to the next model when one is out (rate ceilings are built in and can be lowered, never raised, from the environment). Quota days reset at a fixed UTC hour and the counters are rebuilt from the ledger when the day rolls over.
- **Overflow and honesty.** When the primary models were out, other models answered, and when none could, the case took the deterministic route and is labelled `fallback_quota`. The share of rows from the agent is reported as it came out, not tuned.
- **Paid tiers were ruled out** by the task (free tools only), so some cases could not be given a model turn at all.
- **Prefetching facts to save turns was rejected** (see section 2): it would have helped quota and hidden the model's tool choices.

## 7. Known gaps in the design

- The cache key omits the model name, so a recorded answer can be served for a model that would have answered differently. The per-model counts in the usage report reflect who answered, not who would have.
- Guardrail rules are not versioned, so a recorded answer does not say which version of the rules accepted it. The prompt version is part of the cache key; the guardrail version is not.
- The free-text rules, the question-reading rules (`handlers/question_rules.py`, `freetext/result_date.py`) and the cohort rule are tuned to the wording in one dataset. They are a cross-check and the fallback, not a general reader.
- The evaluator is my own and shares assumptions with the guardrails it checks. It finds rule violations and unsupported claims; it does not know a hidden right answer.
- The plan-first variant (planning without the reference plan) is in `experiments/` but was never completed, so nothing here says whether the reference plan helps or anchors the model.
