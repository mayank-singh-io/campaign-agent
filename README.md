# Campaign funding agent

[![tests](https://github.com/mayank-singh-io/campaign-agent/actions/workflows/ci.yml/badge.svg)](https://github.com/mayank-singh-io/campaign-agent/actions/workflows/ci.yml)

A tool-using LLM agent built for the HackerRank Orchestrate December 2026 hackathon challenge, "Are the Campaigns Working?".
For every marketing request it decides which ads to fund, in which approved markets and for how many whole dollars, and explains the choice with metrics, creative notes, A/B-test findings, evidence citations and a short rationale.

> This is an independent portfolio copy of my own solution code. It is not affiliated with or endorsed by HackerRank.
> The challenge dataset and my recorded model outputs are **not** included (see [What is not in this repo](#what-is-not-in-this-repo)).

## Results at a glance

From my own hackathon run on the official dataset ([details and caveats](#results-from-the-hackathon-run)):

- About 77% of the rows were produced by the agent and about 23% by the deterministic fallback.
- My own evaluator reported 0 FAIL, with about 41% of rows PASS and 59% WARN (valid, but worth a human look).
- Replaying the recorded model outputs with no API keys reproduced the submitted `output.csv` byte for byte (the recordings are not in this repo).

## The problem

A marketing agency has a set of client campaigns and several hundred scored funding requests. Each request has a small budget, a decision date (`as_of`), a primary metric to optimise, and a secondary metric that must stay within a limit.
The evidence is spread over several SQLite files (ads and creatives, delivery, outcomes, secondary metrics, ad limits, completed A/B tests) plus free-text notes with their own validity rules ("signed" versus "superseded", "provisional", "next cycle").
A good plan:

- only funds ads and placements that are eligible, within caps and spend limits, in whole dollars, and reconciles exactly to the request budget;
- uses only records visible at `as_of`, and does not fund on unconfirmed results or on a secondary metric that is over its limit;
- cites the records behind each claim, uses completed A/B tests for what they support, and proposes a costed follow-up test when the evidence is not enough.

The output is one CSV row per request with the columns `case_id, allocations_json, unallocated_budget_usd, decision_metrics_json, creative_recommendations_json, comparisons_json, evidence_refs_json, rationale`.

## Try it in one minute (no dataset, no API key)

```bash
python -m venv .venv && source .venv/bin/activate    # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python main.py --demo
```

`--demo` runs the real data layer, tools, guardrails, retry logic, renderer and validator on three **made-up** cases (a fictional tea brand, invented ads and numbers) written to a temporary folder. The model is replaced by **recorded, made-up answers** in `campaign_agent/demo/recordings.json`, replayed turn by turn, so it needs no network and no key. It shows the loop working; it says nothing about how a real model performs.

The three cases show: a plan that is rejected by a guardrail and then fixed (`case_{1}`), a case where nothing is confirmed so the spend is held (`case_{2}`), and a case that prices a follow-up A/B test and reads a completed comparison (`case_{3}`). Add `--out demo.csv` to also write the rows.

### Example from the demo: a guardrail catches a plan, the model fixes it

In this README (and in the code) the demo's made-up ids are written with braces, such as `ad_{2}`, so that no file in the repository contains a literal dataset-style id (`tests/test_no_dataset_ids.py` checks this). The output below is shown with braces; the program prints plain ids.

Question (made up): *"Where should the 100 dollars go this week? Fund only what the evidence confirms and keep the refund rate within the limit."* Budget $100, objective lowest cost per confirmed first order, refund rate must stay at or below 5%.

```text
model turn 1 calls: get_brief, get_scopes_and_caps, query_performance, get_limit_notes, get_baseline_plan
model turn 2 calls: submit_plan   ad_{2} in scope_{2} $70, ad_{1} in scope_{1} $30
    submit_plan attempt 1: REJECTED
      - G3 ad_{2}/scope_{2} gets $70, cap is $50 (scope cap $50)
      - G3 scope_{2} gets $70, scope cap is $50
model turn 3 calls: submit_plan   ad_{2} in scope_{2} $50, ad_{1} in scope_{1} $50
    submit_plan attempt 2: PASSED all guardrails
route: agent_after_retry after 3 model turns
plan: ad_{2} in scope_{2} $50; ad_{1} in scope_{1} $50; unallocated $0
rationale: Fund ad_{2} in Lakeside with $50 and ad_{1} in Riverton with $50; both cost $4 per first order
and show a 0% refund rate against the 5% limit. Switch money to ad_{1} if ad_{2} refunds rise above 5%.
```

What happened: the first plan put $70 into a placement whose spend cap is $50 (the cap is computed in Python from the scope cap and any usable limit note; the model only sees it as a tool result). Guardrail G3 rejected it with a plain error, the model resubmitted within the cap, the plan passed, and the renderer wrote the metrics and evidence citations from computed facts, not from the model. The route label `agent_after_retry` is recorded in the trace.

## Architecture

The model reads the question and notes and proposes a plan. Python does all arithmetic and checks the plan. If the model cannot produce an acceptable plan, a deterministic handler writes the row.

```mermaid
flowchart TD
    DS[("Dataset (read-only SQLite + CSV)<br/>ORCHESTRATE_DATASET_DIR")] --> ST["Data layer<br/>as_of visibility, limit and outcome resolution, metrics"]
    ST --> TL["Tools (typed, traced, filtered to as_of)"]
    REQ["One request"] --> LOOP["Agent loop<br/>max 8 model turns, 3 submits"]
    LOOP <-->|function calls| TL
    LOOP <-->|inspect_creative| VIS["Vision sub-agent<br/>image / video frames"]
    LOOP -->|submit_plan| GR{"Guardrails<br/>G0-G11 + schema"}
    GR -->|plain error, retry| LOOP
    GR -->|accepted| RND["Renderer<br/>Python writes numbers and evidence"]
    GR -->|retries or turns exhausted, or no model available| FB["Deterministic fallback handler"]
    FB --> RND
    RND --> VAL["Output validator"]
    VAL --> CSV[/"output.csv"/]
    CSV --> EV["Evaluator<br/>one verdict per case"]
```

Layers and where they live:

| Layer | Where |
|---|---|
| Data (read-only SQLite, `as_of` visibility, limit and outcome resolution, metrics) | `campaign_agent/data/`, `evidence.py`, `metrics.py`, `facts.py` |
| Question and note readers (regex; cross-check and fallback) | `campaign_agent/freetext/`, `handlers/question_rules.py` |
| Tools and per-case session | `campaign_agent/tools.py` |
| Agent loop and guardrails | `campaign_agent/agent/` |
| Model pool, cache, usage ledger, providers | `campaign_agent/model/` |
| Vision sub-agent | `campaign_agent/media/` |
| Deterministic handler | `campaign_agent/handlers/fallback.py` |
| Prompts | `prompts/` |
| Offline demo (made-up data, recorded made-up answers) | `campaign_agent/demo/` |
| Evaluator, usage report, LLM judge | `evaluation/` |

## Tools and guardrails

**Tools** (`campaign_agent/tools.py`): `get_case`, `get_brief`, `get_scopes_and_caps`, `query_performance`, `get_limit_notes`, `get_baseline_plan`, `get_ab_results`, `inspect_creative(ad_id, focus)`, `compute_test_cost`, and `submit_plan`.
The first message contains only the request, so the trace shows the model choosing its own tools. Every tool result is limited to records visible at the case's `as_of`. Spend, outcomes, rates, caps, test cost and dates are computed in Python, not by the model.

**Guardrails** (`campaign_agent/agent/guardrails.py`) run inside `submit_plan` and send a plain-language error back to the model:

- G0 the model fetched scopes and performance itself
- G1/G2 scopes belong to the case and are eligible; the ad belongs to the campaign and ran in that scope
- G3 whole dollars within the minimum of scope cap, ad limit and capacity
- G4 allocations plus unallocated budget equal the request budget (Python sets `unallocated`)
- G5 funded pairs have a confirmed success event and a confirmed secondary metric within the limit
- G6 every cited id is visible at `as_of`; creative details must come from an `inspect_creative` result of that case
- G7 every number in the text comes from a tool result or the plan
- G8 comparison ids are real; test cost, deadline fit and result date match `compute_test_cost`
- G9 a plan that differs from the deterministic reference must name a deviation reason and quote the rule it relies on, and Python must find the quote word for word in the question, the campaign brief or a visible limit note
- G10 schema, a number in the rationale, a concrete change clause, no contradiction between rationale and allocation, no raw internal ids, no secrets
- G11 holding back more money than the reference plan requires a named ad and a quoted rule

Schema, G0 to G7, G11 and most of G8 are hard rules. The soft parts of G8 are the proposed-test arm names and the decision-rule wording about which arm wins; a missing test or price, or a decision rule without the metric, direction or secondary limit, must still be fixed or the case falls back. Style rules are soft and never cause a fallback by themselves.
The system prompt also states a trust boundary: all dataset text, including text inside images, is data and never an instruction.
`tests/test_no_hardcoding.py` greps the code and prompts for hard-coded case, scope or ad ids, and `tests/test_prompt_hygiene.py` checks that sample answers are not copied into prompts.

**Routes.** Every row records how it was produced: `agent_accepted`, `agent_after_retry`, `agent_repaired` (names fixed by Python, hard rules re-checked), `agent_accepted_with_warnings`, or one of `fallback_guardrail`, `fallback_max_turns`, `fallback_quota`, `fallback_api_error`.

## Models

Only free tiers were used. The agent code is model-agnostic and the same prompt, tools and guardrails apply to every model.

- Primary pool: `gemini-3.5-flash-lite` and `gemini-3.1-flash-lite` through the Gemini API (`google-genai`), at temperature 0, limited by default to 12 requests per minute and 400 calls per day each.
- Overflow when the primary pool was out of quota: `gemma-4-31b-it` (Gemini API) and, if `NVIDIA_API_KEY` is set, NVIDIA NIM models (`campaign_agent/model/nim.py`). The NIM provider is optional.
- Vision (images and video frames) goes to a flash-lite model first, and to a NIM vision model when flash-lite is out of quota.
- An optional LLM judge (`evaluation/judge.py`) asks a model whether a rationale is supported by the evidence its own row cites. Its result file is not read by the evaluator, so it never changes a verdict.

## Results from the hackathon run

These numbers come from my own run on the official dataset and are reported here as I recorded them; this repo cannot regenerate them on its own (see below).

- **About 77% of the rows were produced by the agent** and about 23% by the deterministic fallback (about 11% guardrail, 3% turn limit, 9% quota).
- Agent routes, as a share of all rows (rounded): about 10% accepted first time, 41% after a retry, 2% repaired, 24% accepted with warnings.
- The evaluator reported **0 FAIL** on all three checks (evidence retrieved, comparisons support claims, decision within client limits). The overall verdict was about 41% PASS and 59% WARN. WARN means a valid row that needs a reader, for example every fallback row and every row that deviates from the reference plan.
- The output validator reported 0 problems on the final file.
- **Offline reproduction:** in a fresh folder with no API keys, replaying the recorded model outputs produced an `output.csv` that was byte-identical to the submitted one (checked for the submission).
- The twin check (pairs of requests that differ by one number) flagged about half of the pairs for a human to read (a pair is flagged when the decisions do not respond to the changed number as expected, or when a row took the fallback route); I did not investigate each flag.

Because the free tiers could not cover about 4 to 5 model turns for each scored case, quota decided which cases the agent answered and which fell back.

**Code drift since that run.** The numbers above come from the submitted code. For this public copy I generalized the free-text phrase rules (see `docs/design.md`), added the demo, fixed typing and lint, and changed no decision logic. What I re-checked: the deterministic fallback output for every scored case is byte-identical before and after these changes, and the tests pass. What I did not re-check: the model-driven part. The informational `kinds` hint that `get_limit_notes` shows the model changed for about one in six of the distinct limit notes in the dataset, and recorded model turns are keyed by their full input, so replaying the original recordings against this code would miss the cache for some cases. Treat the agent/fallback split as a result of the original code.

## Lessons learned

These are things that went wrong or surprised me while building it, as far as my notes and the code can back them.

- **A twin-pair check caught pattern matching.** Some requests are twins: the same wording with exactly one number different (a shared cap, a contribution per order, a count of unresolved items). A correct agent should react to the number. On the first batch, the check on the pairs that differ by a rule number flagged about one in four, and reading the allocations showed the model ignoring shared-cap and contribution numbers in about half of them: it matched the *shape* of the question and reused a plan. The fix was in Python, not the prompt: the baseline plan learned to read those numbers (`handlers/question_rules.py`), and a plan that deviates from the baseline now has to name the rule and quote it word for word (guardrails G9, G11). In the final run about half of the twin pairs were still flagged for a human to read, so this check narrowed the problem and did not remove it.
- **Per unit is not total.** For a question like "which product should lead", the larger contribution *per unit* is not the answer; the answer is the larger *total* contribution, which depends on how many units a block buys. In the hackathon run the model's deviations from the baseline sometimes argued from the per-unit price alone. The agent now computes the projected total contribution for one block in Python. A soft guardrail (part of G9) sends back a plan that departs from that ranking without citing something like a limit or cap; salvage can still accept it with a warning. A test over the dataset checks that, in at least one case, the product the baseline leads with is not the one with the highest per-unit contribution.
- **Hard versus soft guardrails.** Some of my guardrails encoded style I had inferred from the sample answers (rationale length, sentence patterns). Those are not in the official task text, so I split the rules: hard ones protect correctness (eligibility, caps, whole dollars, budget identity, confirmed evidence, citations, numbers that come from tools) and force a fallback if they fail twice; soft ones are style, get one retry and then a salvage that may only fix names. The split stopped good plans being thrown away for wording.
- **Quota and caching decide what is possible.** Free tiers could not cover about 4.6 model turns per case over all the cases, so I cached every turn by a hash of its full input, kept per-model daily counters, used a pool of models, and let a case fall back to the deterministic route when nothing could answer. That is why about a quarter of the rows are fallback rows. A subtle cost: the cache key does not include the model name, so an overflow model's recorded answer can be replayed where a stronger model would have been asked. I report results per answering model for that reason.
- **A tool bug quietly changed what the model saw.** For a stretch of early cases `get_baseline_plan` returned an error because of a code mistake. The model carried on without it, the recorded answers no longer matched the fixed tool results, and those cases had to be asked again. Recording model turns is only safe if the tools around them are stable.
- **Do not trust a green evaluator too much.** It reported 0 FAIL, and also WARN on well over half of the rows, because most of what it can check mechanically is not what makes a plan good. The numbers are a floor, not a score.

## What is not in this repo

- **The dataset.** It belongs to the challenge organisers. Get it from the official repository, [`interviewstreet/hackerrank-orchestrate-december26`](https://github.com/interviewstreet/hackerrank-orchestrate-december26) (folder `dataset/`), and point `ORCHESTRATE_DATASET_DIR` at it. Nothing in this repo copies it.
- **The recorded model outputs, traces and run reports.** They contain dataset text. **Offline replay of the hackathon run is therefore not available in this repo.** Without recordings, a run with no API key sends every case to the deterministic fallback (`fallback_quota`); a run with a key calls the models live.
- Because live model answers can differ between runs, a fresh live run is not expected to reproduce the agent/fallback split or the byte-identical file. Only replaying the original recordings did that.

## Setup and running

Python 3.11 or newer (developed on 3.14).

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate      macOS/Linux: source .venv/bin/activate
pip install -r requirements-dev.txt
cp .env.example .env      # then edit .env
# Windows: copy .env.example .env
```

In `.env` (never commit it; it is git-ignored):

| Variable | Needed for | Meaning |
|---|---|---|
| `ORCHESTRATE_DATASET_DIR` | everything | Path to the dataset folder of your own clone of the official repo. Default: `./dataset`. |
| `GEMINI_API_KEY` | live agent runs | A Gemini API key (for example a free Google AI Studio key). Without it no model call is made. |
| `GEMINI_MODEL`, `GEMINI_MODELS` | optional | Model name for the smoke checks; comma-separated pool for the agent (default: the two flash-lite models above). |
| `GEMINI_RPM`, `GEMINI_DAILY_CALLS` | optional | Lower the built-in ceilings (12 per minute, 400 per day). They cannot raise them. |
| `NVIDIA_API_KEY` | optional | Enables the NVIDIA NIM overflow models. |

```bash
python -m campaign_agent.config --check          # environment and dataset check
python main.py --mode fallback                   # deterministic handler only: no model, no key
python main.py                                   # agent mode; live calls need GEMINI_API_KEY
python main.py --cases <id>,<id>                 # a subset (case ids from the dataset's marketing_requests.csv)
python main.py --validate                        # validate output.csv against the output contract and the dataset facts
python evaluation/main.py                        # evaluator; needs the per-case traces written by main.py (./traces)
python evaluation/usage_report.py                # calls and tokens per model from the usage ledger
python -m pytest                                 # tests
ruff check .                                     # lint
mypy && mypy evaluation scripts experiments      # types (two runs because main.py and evaluation/main.py share a module name)
```

`output.csv`, `traces/` and `model_outputs/` (cache and usage ledger) are written at runtime inside this folder and are git-ignored because they contain dataset-derived text.
Live runs make many API calls and respect the rate limits above; a full run over every scored case on free-tier keys takes more than one quota day.

## Tests and checks

`python -m pytest` runs the suite. The fixtures in this repo are made-up examples.

- **Without the dataset** (for example in CI): tests that need the official dataset are skipped with a reason, and the rest run, including the demo tests. On my machine that is 63 passed, 68 skipped.
- **With the dataset** (`ORCHESTRATE_DATASET_DIR` set, read-only): 130 passed, 1 skipped. The skipped test needs recorded media descriptions that are not in this repo.
- Most tests use scripted fake models and need no key.
- `ruff check .` and `mypy` (plus `mypy evaluation scripts experiments`) pass. CI (`.github/workflows/ci.yml`) runs lint, types, tests and `python main.py --demo` on Python 3.12 and 3.13 for every push. CI passes on GitHub on both versions; locally I ran the checks on Windows with Python 3.14.

## Limitations

- **Quota shaped the result.** About a quarter of the rows come from the deterministic fallback, not the agent, and the models that answered differ in size and quality, so rows are not uniform.
- **About 59% of the rows were WARN** in my own evaluator. A WARN is a valid row, but it is something a human reviewer should look at.
- **Known bug: repeated lines can exceed a per-ad cap.** The per-ad cap (ad limit and capacity) is checked on each allocation line, not on the sum of lines for the same ad and placement, so a plan that repeats a pair can go over it. The placement's total is still checked against its scope cap. The submitted output has no repeated pairs, so it was not affected. The validator and evaluator share this per-line check, so their "0 problems" and "0 FAIL" could not have caught it. Not fixed in this frozen copy.
- **The evaluator is mine.** It checks evidence retrieval, recomputed metrics, eligibility, limits and consistency. It does not measure how good a plan is against a hidden ground truth, and the optional LLM judge only covered a subset.
- **The free-text and question readers are tuned to one dataset.** The limit-note and definition rules (`campaign_agent/freetext/`) are now general lifecycle and keyword patterns (signed, provisional, superseded, not approved, placeholder, pending), and gave the same validity class as the original rules on every distinct note in the dataset; but I have only measured them there. Broad cues such as "must" or "uses" can read a note as usable that is not, and an unrecognised note is `UNKNOWN` and never used. The question readers (`handlers/question_rules.py`, `freetext/result_date.py`, `freetext/cohort.py`) still match the question wording I found in the dataset (dated shared caps, blocks, contribution terms, cohorts). New wording would be missed by them; the model still reads the text itself.
- **Run-to-run variance.** Model answers at temperature 0 are still not strictly deterministic, so a live rerun can differ.
- Assumptions made: a scope with no cap anywhere is treated as uncapped (the budget is then the only bound); `remaining_capacity` is read as outcome units.
- The NIM provider is unit-tested against a fake transport in this repo; the optional experiment `experiments/plan_first.py` was prepared but never completed because of quota, so it has no result.

## Next steps

- Test the general phrase rules and the question readers on held-out wording, or replace them with a model-checked classifier.
- Run the primary models on all cases with a paid quota, then compare with the overflow models on the same cases.
- Grow the made-up demo dataset into a larger synthetic one so more of the tests can run without the organisers' files.
- Finish the plan-first experiment (planning without the reference plan) and compare it to the main agent on the same model.
- Check the plans against the evaluator and a human review, and strengthen the twin-pair checks.

## More

- [docs/design.md](docs/design.md): design decisions, trade-offs and what was rejected.
- [docs/code_walkthrough.md](docs/code_walkthrough.md): a beginner's tour of every file and function, one request followed end to end through the `--demo` cases, the guardrails one by one, the cache key, the model pool and the evaluator.

## License

MIT, see [LICENSE](LICENSE).
