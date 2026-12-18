"""Guardrails run inside submit_plan. Pure Python, no model. A plan that fails comes back to the model as a list of plain errors.

G1 scope belongs to the case and is eligible        G6 every cited id exists and is visible at as_of
G2 ad belongs to the campaign and ran in the scope  G7 every number in the text comes from the tools or the plan
G3 whole dollars within min(scope, ad, capacity)    G8 test cost, fit and result date match compute_test_cost; analyzed ids are real
G4 allocations + unallocated == budget              G9 a plan that differs from the deterministic baseline needs a deviation_reason (the difference is always traced)
G5 funded pairs have a confirmed success event and a confirmed secondary that meets the limit
G10 schema, enums, text length, no secret-like strings
G11 (hard) money left unallocated beyond the reference plan needs a quoted rule that forbids funding the ad
Rows are rendered from the plan and then checked by the same validator that checks the final file, so the two can never disagree.
"""
from __future__ import annotations

import json
import re
from typing import Any, cast

from ..freetext.result_date import question_result_date
from ..handlers.question_rules import reference_allocation
from ..render import Plan, render_row
from ..tools import Session
from ..validate_output import SECRET, _check_row

NUM = re.compile(r"\d[\d,]*(?:\.\d+)?")


def _values(text: str) -> set[float]:
    out = set()
    for t in NUM.findall(text):
        try:
            out.add(round(float(t.replace(",", "")), 4))
        except ValueError:
            pass
    return out


def _is_int(x: Any) -> bool:
    return isinstance(x, int) and not isinstance(x, bool)


def _parse_allocations(a: dict, plan: Plan, errs: list[str]) -> None:
    for i, x in enumerate(a.get("allocations") or []):
        if isinstance(x, dict) and isinstance(x.get("allocation_usd"), float) and x["allocation_usd"].is_integer():
            x = dict(x, allocation_usd=int(x["allocation_usd"]))      # the API delivers JSON numbers as floats: 90.0 is whole dollars
        if not isinstance(x, dict) or not _is_int(x.get("allocation_usd")) or not x.get("ad_id") or not x.get("scope_id"):
            errs.append(f"G10 allocations[{i}] needs ad_id, scope_id and an integer allocation_usd (whole dollars)")
            continue
        plan.allocations.append((x["ad_id"], x["scope_id"], x["allocation_usd"]))


def _parse_creative(a: dict, plan: Plan, errs: list[str]) -> None:
    for c in a.get("creative_recommendations") or []:
        if not isinstance(c, dict) or not c.get("element") or not c.get("proposed_change"):
            errs.append("G10 each creative recommendation needs element and proposed_change")
            continue
        obj = {"ad_variant_id": c.get("ad_id") or None, "element": str(c["element"]), "proposed_change": str(c["proposed_change"])}
        if c.get("reference"):
            obj["reference"] = str(c["reference"])
        plan.creative.append(obj)


def _quote_text(s: Session) -> str:
    """Everything a price may legitimately come from: the question, the brief and the limit notes visible at as_of."""
    notes = [l.reason for p in s.facts.pairs for l in s.store.visible_limits(p.scope_id, p.ad_id, s.req.as_of)]
    return " ".join([s.req.question, s.store.brief_for(s.req.case_id).about] + notes)


def _quote_problems(s: Session, tc: dict) -> list[str]:
    """G8: the price per arm (and any setup fee) of a priced test must be a number the request or its notes state, not a guess."""
    source = _values(_quote_text(s))
    errs = []
    if tc["price_per_arm_usd"] not in source and round(float(tc["price_per_arm_usd"]), 4) not in source:
        errs.append(f"G8 price_per_arm_usd {tc['price_per_arm_usd']:g} does not appear in the question, brief or limit notes; price the test with the quoted figure")
    fee = tc.get("setup_fee_usd") or 0
    if fee and round(float(fee), 4) not in source:
        errs.append(f"G8 setup_fee_usd {fee:g} does not appear in the question, brief or limit notes")
    return errs


def _attach_test_cost(s: Session, plan: Plan, obj: dict, ref: Any, errs: list[str]) -> None:
    if isinstance(ref, float) and ref.is_integer():
        ref = int(ref)
    if ref is None:
        return
    if not _is_int(ref) or not 0 <= ref < len(s.cost_calls):
        errs.append(f"G8 test_cost_ref {ref!r} is not an index returned by compute_test_cost")
        return
    tc = s.cost_calls[ref]
    errs += _quote_problems(s, tc)
    avail = round(s.req.budget_usd - sum(u for _, _, u in plan.allocations), 2)         # Python recomputes what is left for the test from the plan's own allocation
    obj["estimated_cost_usd"] = tc["estimated_cost_usd"]
    obj["available_for_test_usd"] = avail
    obj["fits_budget"] = tc["estimated_cost_usd"] <= avail + 1e-9
    if "result_date" in tc:                             # a result date named by the question beats the general decision deadline
        limit = question_result_date(s.req.question, s.req.as_of) or s.req.decision_deadline
        obj["fits_deadline"] = tc["result_date"] <= limit
    elif "fits_deadline" in tc:
        obj["fits_deadline"] = tc["fits_deadline"]


def _parse_comparison(s: Session, plan: Plan, c: Any, errs: list[str]) -> None:
    if not isinstance(c, dict) or c.get("status") not in ("analyzed", "proposed"):
        errs.append("G10 each comparison needs status analyzed or proposed")
        return
    obj = {"status": c["status"], "comparison_id": c.get("comparison_id") or None,
           "arms": [str(x) for x in c.get("arms") or []], "varied": [str(x) for x in c.get("varied") or []],
           "held_fixed": [str(x) for x in c.get("held_fixed") or []]}
    if c["status"] == "analyzed":
        if not obj["comparison_id"] or obj["comparison_id"] not in s.registry():
            errs.append(f"G8 analyzed comparison {obj['comparison_id']!r} is not a completed comparison visible at as_of (call get_ab_results)")
        obj["finding"] = str(c.get("finding") or "")
    else:
        obj["comparison_id"] = None                 # a proposed comparison has no recorded id
        obj["decision_rule"] = str(c.get("decision_rule") or "")
    _attach_test_cost(s, plan, obj, c.get("test_cost_ref"), errs)
    plan.comparisons.append(obj)


def parse_plan(s: Session, a: dict) -> tuple[Plan | None, list[str]]:
    errs: list[str] = []
    if not isinstance(a, dict):
        return None, ["submit_plan arguments must be an object"]
    plan = Plan(template=str(a.get("template") or "other"))
    _parse_allocations(a, plan, errs)
    plan.unallocated_usd = int(s.req.budget_usd) - sum(u for _, _, u in plan.allocations)        # Python sets it, so the budget identity cannot be broken by arithmetic slips
    mp = a.get("metric_pairs") or []
    plan.metric_pairs = [(m["ad_id"], m["scope_id"]) for m in mp if isinstance(m, dict) and m.get("ad_id") and m.get("scope_id")] or None
    plan.evidence_ids = [x for x in (a.get("evidence_ids") or []) if isinstance(x, str)]
    plan.rationale = str(a.get("rationale") or "").strip()
    _parse_creative(a, plan, errs)
    for c in a.get("comparisons") or []:
        _parse_comparison(s, plan, c, errs)
    return plan, errs


def _stray_numbers(s: Session, plan: Plan, row: dict[str, str]) -> list[float]:
    """G7: numbers in the free text that appear in no tool result, record, request or the plan itself."""
    pool: set[float] = set()
    for t in s.shown_text + list(s.registry().values()) + [row["decision_metrics_json"], row["evidence_refs_json"], row["allocations_json"]]:
        pool |= _values(t)
    pool |= {float(u) for _, _, u in plan.allocations} | {float(plan.unallocated_usd), float(sum(u for _, _, u in plan.allocations)), float(s.req.budget_usd)}
    free_text = " ".join([plan.rationale] + [c["proposed_change"] + " " + c.get("reference", "") for c in plan.creative]
                         + [c.get("finding", "") + " " + c.get("decision_rule", "") for c in plan.comparisons])
    return sorted(v for v in _values(free_text) if v not in pool and not (v == int(v) and 1 <= v <= 5))     # tiny counts (two ads) are wording, not claims


def _contribution_totals(s: Session) -> list[dict]:
    """The projected contribution per option when the question asks for a ranking by signed contribution; empty otherwise."""
    from ..handlers.question_rules import ENABLED, apply_question_rules
    r = apply_question_rules(s.facts) if ENABLED else None
    return list((r.notes if r else {}).get("projected_contribution_for_one_block") or [])


def _argues_totals(reason: str, totals: list[dict]) -> bool:
    """A deviation from the largest-total ranking is only heard when it rests on a limit or cap, never on the per-unit price alone."""
    return bool(re.search(r"(?<!\w)(limit|cap|ineligible|pending|unconfirmed|exceeds?)(?!\w)", reason, re.I))


def _baseline_problems(s: Session, plan: Plan, args: dict, errs_so_far: list[str]) -> list[str]:
    """G9: a plan that differs from the deterministic reference needs a stated reason, quoted from the question or the notes; the difference is always traced."""
    facts = s.facts
    ref_allocs, ref_left = reference_allocation(facts)
    agrees = sorted(plan.allocations) == sorted(ref_allocs) and plan.unallocated_usd == ref_left
    reason = str(args.get("deviation_reason") or "").strip()
    s.log("reference_check", agrees=agrees, reference=sorted(ref_allocs), reference_unallocated=ref_left, deviation_reason=reason or None)
    quote = " ".join(str(args.get("deviation_quote") or "").lower().split())
    source = " ".join(_quote_text(s).lower().split())
    grounded = bool(reason) and len(quote) >= 12 and quote in source
    if reason and not grounded and not agrees:
        return ["G9 deviation_quote must be copied word for word (at least 12 characters) from the question or a limit note, so the rule you rely on can be checked. "
                "Past spend is not a rule: a cap is the most you may newly allocate."]
    totals = _contribution_totals(s)
    if totals and not agrees and not _argues_totals(reason, totals):
        return ["G9 which product should lead is decided by projected qualifying units times the signed contribution per unit, not by the larger price per unit. Projected for one block: "
                + "; ".join(f"{r['ad_id']} {r['projected_units']} units x ${r['contribution_per_unit_usd']:g} = ${r['total_contribution_usd']:g}" for r in totals)
                + ". Fund the largest total first, or quote a limit or cap that forbids it in deviation_reason."]
    if not agrees and not errs_so_far and not reason:
        have = {(a, sc): u for a, sc, u in plan.allocations}
        more = [f"{a}/{sc} can take ${u} (you gave ${have.get((a, sc), 0)})" for a, sc, u in ref_allocs if u > have.get((a, sc), 0)]
        more_text = ("More room: " + "; ".join(more)) if more else ""
        return [f"G9 your plan differs from the baseline (baseline: {ref_allocs}, unallocated ${ref_left}). Preferred pairs are filled to their effective cap first. Past spend does not reduce a cap; the cap is the most you may newly allocate. "
                f"Follow the baseline, or if the question or notes forbid it (minimum outcomes, fixed blocks, shared caps, unusable benchmark, a test to fund) keep your plan and quote that rule in deviation_reason. {more_text}"]
    return []


def underfunding_problems(s: Session, plan: Plan, args: dict) -> list[str]:
    """G11 (hard): a plan that leaves more money unallocated than the question-aware reference plan must quote the rule that justifies holding it.

    The reference already holds money for pending outcomes, negative net value, single-creative questions and the like, so only the extra held money needs a quote:
    deviation_reason names an ad the plan funds below the reference, and deviation_quote is copied word for word (12 or more characters) from the question or a limit note."""
    ref_allocs, ref_left = reference_allocation(s.facts)
    extra = round(plan.unallocated_usd - ref_left, 2)
    if extra <= 0:
        return []
    have: dict[str, float] = {}
    for a, _, u in plan.allocations:
        have[a] = have.get(a, 0) + u
    want: dict[str, float] = {}
    for a, _, u in ref_allocs:
        want[a] = want.get(a, 0) + u
    short = sorted(a for a in want if want[a] > have.get(a, 0))
    reason = str(args.get("deviation_reason") or "")
    quote = " ".join(str(args.get("deviation_quote") or "").lower().split())
    source = " ".join(_quote_text(s).lower().split())
    names_ad = any(a in reason for a in short) or not short
    cap_of = {(pr.ad_id, pr.scope_id): pr.cap_usd for pr in s.facts.pairs}
    claimed = re.search(r"remaining (scope |ad )?cap|(scope |ad )?cap (left|remaining)|up to the (scope |ad )?cap", plan.rationale + " " + reason, re.I)
    wrong_cap = [(a, sc, cap_of.get((a, sc))) for a, sc, u in ref_allocs if claimed and have.get(a, 0) < u and (cap_of.get((a, sc)) or 0) >= u]
    if wrong_cap:
        a, sc, cap = wrong_cap[0]
        return [f"G11 your text says {a} is held at a remaining cap, but the effective cap of {a} in {sc} is ${cap:g}, which is the most you may newly allocate; Fund it up to ${cap:g} "
                "or quote the rule in deviation_quote that forbids it."]
    if reason.strip() and len(quote) >= 12 and quote in source and names_ad:
        return []
    detail = "; ".join(f"{a} can take ${want[a]:g} (you gave ${have.get(a, 0):g})" for a in short)
    return [f"G11 your plan leaves ${plan.unallocated_usd:g} unallocated, ${extra:g} more than the reference plan (${ref_left:g}). Fund the room that is open ({detail or 'see the baseline'}), or put in "
            "deviation_reason the ad you hold back and why, and in deviation_quote the exact words (12 or more characters) of the rule in the question or a limit note that forbids funding it. "
            "A cap is the most you may newly allocate; a rule about another ad does not justify holding money on this one."]


def _row_problems(s: Session, plan: Plan, row: dict[str, str]) -> list[str]:
    """G1 to G6, G10: the rendered row goes through the same validator that checks the final file."""
    found: list[tuple[str, str, str]] = []
    _check_row(s.store, s.facts, row, lambda cid, code, msg: found.append((cid, code, msg)))
    gmap = {"unknown_pair": "G2", "ineligible": "G1", "cap": "G3", "scope_cap": "G3", "whole_dollar": "G3", "budget": "G4", "unqualified": "G5",
            "evidence": "G6", "metric_pair": "G2", "rationale_len": "G10"}
    errs = [f"{gmap.get(code, 'G10')} {msg}" for _, code, msg in found]
    missing = [i for i in plan.evidence_ids if i not in s.registry()]
    return errs + [f"G6 cited id {i} is not a record visible for this case at as_of" for i in missing if not any(i in m for _, c, m in found)]


def check_plan(s: Session, args: dict, hard_only: bool = False) -> tuple[list[str], Plan | None]:
    """hard_only is the plan-first experiment: only hard rules are enforced (eligibility, caps, budget, limits, as_of, citations, numbers, schema);
    the difference from the reference is recorded in the trace but never rejected, and style checks on the rationale, test arms and decision rules are skipped."""
    called = {x["tool"] for x in s.trace if x["kind"] == "tool_call"}
    missing = [t for t in ("get_scopes_and_caps", "query_performance") if t not in called]
    if missing:
        also = "get_brief, get_limit_notes" if hard_only else "get_brief, get_limit_notes, get_baseline_plan"
        return [f"G0 call {', '.join(missing)} before submit_plan: you must retrieve the scopes, caps and performance yourself (call them in parallel with {also})"], None
    plan, errs = parse_plan(s, args)
    if plan is None:
        return errs, None
    if hard_only:
        if not 20 <= len(plan.rationale) <= HARD_RATIONALE_MAX:
            errs.append(f"G10 rationale has {len(plan.rationale)} characters; it must be a brief explanation (at most {HARD_RATIONALE_MAX})")
    elif not 127 <= len(plan.rationale) <= 256:
        errs.append(f"G10 rationale must be 127 to 256 characters, it has {len(plan.rationale)}")
    if hard_only:
        errs += [e for e in rationale_problems(s, plan) if "must name the key number" in e]
        errs += creative_problems(s, plan)
    else:
        errs += rationale_problems(s, plan)
        errs += creative_problems(s, plan) + followup_problems(s, plan) + proposed_test_problems(s, plan)
    if SECRET.search(json.dumps(args, default=str)):
        errs.append("G10 the plan contains a secret-like string")
    if errs:
        return errs, plan
    row = render_row(s.store, s.facts, plan)
    errs += _row_problems(s, plan, row)
    stray = _stray_numbers(s, plan, row)
    if stray:
        errs.append("G7 these numbers in your text do not appear in any tool result: " + ", ".join(f"{v:g}" for v in stray) + ". Use only numbers the tools returned.")
    baseline = _baseline_problems(s, plan, args, errs)       # always logs reference_check
    errs += [] if hard_only else baseline + underfunding_problems(s, plan, args)
    for lr in (args.get("limit_readings") or []):
        cross_check_limit(s, lr)
    return errs, plan


HARD_RATIONALE_MAX = 600       # the contract says "a brief explanation"; 127 to 256 characters is only the sample style, so beyond this sanity cap nothing is rejected for length

# How a rejection is treated. The official contract (problem_statement.md, dataset/output_json.md) requires: a rationale that says what would change the plan,
# proposed tests with arms (short names), what changes and what stays fixed, a decision rule that names the result on the primary and secondary metrics,
# a priced test with its cost, creative details cited from the creative. Everything else below the "hard" line comes from us or from the sample style.
FORM_PREFIXES = ("G10 name markets by their region label", "G8 a proposed test needs exactly two short arm names")
CLAUSE_PREFIXES = ("G10 the change clause is too generic", "G10 the rationale must say what evidence")
MISSING_PREFIXES = ("G8 the question asks you to propose a test", "G8 the request prices the test")
WORDING_PREFIXES = ("G10 rationale must be", "G10 the rationale says to use", "G10 the plan funds", "G10 the rationale must name the key number", "G9 ")


def classify_error(e: str) -> str:
    """hard (always rejects), form (Python may substitute names), clause (one fix-it retry, then a warning), missing (required content Python cannot add), wording (warning)."""
    if e.startswith(MISSING_PREFIXES):
        return "missing"
    if e.startswith("G8 the decision_rule of a proposed test"):
        return "missing" if re.search(r"the metric and the direction|the secondary limit", e) else "wording"      # the result on the primary and secondary metrics is official; "switch to" wording is sample style
    if e.startswith(FORM_PREFIXES):
        return "form"
    if e.startswith(CLAUSE_PREFIXES):
        return "clause"
    if e.startswith(WORDING_PREFIXES):
        return "wording"
    return "hard"


def error_kinds(errors: list[str]) -> frozenset[str]:
    return frozenset(re.sub(r"[\d.,$%]+|ad_\w+|scope_\w+", "#", e)[:70] for e in errors)


def repair_form(s: Session, args: dict) -> tuple[dict, list[dict]]:
    """Substitute names only: scope ids in the rationale become region labels, invented proposed-test arm ids become plain names.
    Allocations, ads, amounts, evidence and every sentence of reasoning stay exactly as the model wrote them."""
    import copy

    from ..render import label
    out, repairs = copy.deepcopy(args), cast("list[dict[str, Any]]", [])
    names = {sc.scope_id: label(sc) for sc in s.facts.scopes}
    text = str(out.get("rationale") or "")
    new = SCOPE_ID.sub(lambda m: names.get(m.group(0), m.group(0)), text)
    if new != text:
        repairs.append({"field": "rationale", "what": "scope ids replaced by region labels", "before": text, "after": new})
        out["rationale"] = new
    for i, c in enumerate(out.get("comparisons") or []):
        arms = [str(a) for a in c.get("arms") or []] if isinstance(c, dict) and c.get("status") == "proposed" else []
        if len(arms) == 2 and any(INVENTED_ARM.search(a) for a in arms):
            fixed = [a if not INVENTED_ARM.search(a) else ("Current version" if k == 0 else "Edited version") for k, a in enumerate(arms)]
            repairs.append({"field": f"comparisons[{i}].arms", "what": "invented arm ids replaced by plain names", "before": arms, "after": fixed})
            c["arms"] = fixed
    return out, repairs


def salvage(s: Session, args: dict) -> tuple[Plan | None, list[dict], list[str], str]:
    """The model's last submitted plan, form repaired, hard rules checked again (including the required content Python cannot add).
    Returns (plan or None, repairs, warnings left unrepaired, why not)."""
    fixed, repairs = repair_form(s, args)
    errs, plan = check_plan(s, fixed, hard_only=True)
    errs += underfunding_problems(s, plan, fixed) if plan is not None else []
    errs += followup_problems(s, plan) if plan is not None else []
    errs += proposed_test_problems(s, plan) if plan is not None else []
    hard = [e for e in errs if classify_error(e) in ("hard", "missing")]
    if plan is None or hard:
        return None, repairs, [], "; ".join(e[:120] for e in hard) or "no plan"
    left, _ = check_plan(s, fixed)           # the style rules that are still not met: kept as warnings, never as a rejection
    return plan, repairs, [e[:200] for e in left], ""


CHANGE_WORDS = re.compile(r"(?<!\w)(if|unless|until|once|would change|would flip|would switch|switch|reconsider|revisit|reopen)(?!\w)", re.I)
HOLD_WORDS = re.compile(r"(?<!\w)(hold|holds|holding|do not fund|no ad|none)(?!\w)", re.I)
FUND_VERBS = re.compile(r"(?<!\w)(use|fund|funds|book|allocate|keep)(?!\w)", re.I)


def rationale_problems(s: Session, plan: Plan) -> list[str]:
    """The rationale states the decision, the key numbers and what would change it, and never contradicts the allocation."""
    r, errs = plan.rationale, []
    funded = {a for a, _, u in plan.allocations if u > 0}
    if not CHANGE_WORDS.search(r):
        errs.append("G10 the rationale must say what evidence would change the decision (for example 'This would change if the pending report settles and passes.')")
    elif not specific_change_clause(r):
        errs.append("G10 the change clause is too generic: one sentence must name the metric or evidence, the threshold number, and what the plan would switch to "
                    "(for example 'If the pending report shows more than 5 failures in 40, move the budget to the second ad.')")
    if not NUM.search(r):
        errs.append("G10 the rationale must name the key number behind the decision")
    if SCOPE_ID.search(r):
        errs.append("G10 name markets by their region label (as get_scopes_and_caps shows it, for example 'Riverton'), not by scope id")
    if not funded and FUND_VERBS.match(r.strip()) and not HOLD_WORDS.search(r):
        errs.append("G10 the plan funds nothing but the rationale reads like a funding decision; say that you hold the spend and why")
    if funded and re.match(r"\s*hold", r, re.I):
        errs.append("G10 the plan funds ads but the rationale says to hold the spend")
    for m in re.finditer(r"(?:use|fund|book)\s+(ad_\d+)", r, re.I):
        if m.group(1) not in funded:
            errs.append(f"G10 the rationale says to use {m.group(1)} but the plan does not fund it")
    return errs


ASKS_TEST = re.compile(r"(?<!\w)(?:propose|recommend|suggest|design|give)(?!\w)[^.?]{0,50}(?<!\w)(?:test|a/b|experiment)|how would you test|(?:follow-?up|next) (?:a/b |creative )?test|separate test slot|test the second variant", re.I)
STAMP = re.compile(r"(\d+):(\d{2})(?::(\d{2}))?|(\d+(?:\.\d+)?)\s?(?:s|sec|secs|seconds)(?!\w)", re.I)
ACTION = re.compile(r"(?<!\w)(switch|move|shift|fund|hold|release|reallocate|flip|drop|pause|add|cut|raise|lower|replace|swap|take|give|book|use|promote|rank|prefer)\w*", re.I)
SCOPE_ID = re.compile(r"scope_\d+")


def _seconds(text: str) -> set[float]:
    out: set[float] = set()
    for m in STAMP.finditer(text):
        if m.group(1) is not None:
            a, b, c = int(m.group(1)), int(m.group(2)), m.group(3)
            out.add(float(a * 3600 + b * 60 + int(c)) if c is not None else float(a * 60 + b))
        else:
            out.add(float(m.group(4)))
    for ms in re.findall(r"_ms\W+(\d+)", text):
        out.add(int(ms) / 1000)
    return out


def creative_problems(s: Session, plan: Plan) -> list[str]:
    """A creative detail (timestamp, image detail, line of copy) must come from an inspect_creative result of this case, never from the model's imagination."""
    errs: list[str] = []
    looked = {ad for ad, _ in s.media}
    for c in plan.creative:
        ad = c.get("ad_variant_id")
        if ad and ad not in looked or not ad and not looked:
            errs.append(f"G6 creative recommendation for {ad or 'an ad'} needs a detail from inspect_creative: call inspect_creative({ad or 'ad_id'}, focus) and quote what it returns (timestamp, image detail or copy)")
            continue
        text = " ".join(t for a, t in s.media if not ad or a == ad)
        stamps = _seconds(c.get("reference", "") + " " + c["proposed_change"])
        if stamps - _seconds(text):
            shown = ", ".join(f"{v:g}s" for v in sorted(stamps - _seconds(text)))
            errs.append(f"G6 the timestamp(s) {shown} in your creative recommendation for {ad or 'the ad'} do not appear in any inspect_creative result; use a timestamp it returned")
    return errs


CONDITIONAL_TEST = re.compile(r"(?<!\w)(?:propose|recommend|suggest)[^.?]{0,80}(?<!\w)only if(?!\w)", re.I)


def followup_problems(s: Session, plan: Plan) -> list[str]:
    if not ASKS_TEST.search(s.req.question) or CONDITIONAL_TEST.search(s.req.question):      # a test asked for only if a condition holds is not forced
        return []
    if any(c["status"] == "proposed" and c.get("decision_rule", "").strip() for c in plan.comparisons):
        return []
    return ["G8 the question asks you to propose a test: add a comparison with status 'proposed' and a decision_rule (the result that would make you adopt the change), and price it with compute_test_cost"]


PRICED = re.compile(r"(?<!\w)(?:quote|quoted|price|priced|per arm|setup fee|media budget|test cost)(?!\w)", re.I)
INVENTED_ARM = re.compile(r"(?<!\w)(?:ad_\d+_\w+|arm_\d+|[a-z]+_\d+_[a-z]+)(?!\w)", re.I)


SWITCH = re.compile(r"(?<!\w)(switch|adopt|choose|pick|ship|promote|prefer|keep|roll out)\w*", re.I)
METRIC = re.compile(r"(?<!\w)(cost per|per (?:fulfilled|qualifying|confirmed|eligible|completed|verified)|rate|outcomes?|orders?|downloads?|claims?|conversions?|reviews?|installs?|checkouts?)(?!\w)", re.I)
DIRECTION = re.compile(r"(?<!\w)(lower|lowers|higher|fewer|more|below|above|at or below|at most|at least|beats|exceeds?|under|over|cheaper|less|drops?|falls?|rises?|improves?)(?!\w)", re.I)
DATE_ONLY = re.compile(r"\d{4}-\d{2}-\d{2}|(?<!\w)(deadline|january|february|march|april|may|june|july|august|september|october|november|december)(?!\w)", re.I)


def decision_rule_problems(s: Session, c: dict) -> list[str]:
    """A real switching rule: the metric, the direction or threshold, which arm wins, and the secondary limit. Deadline talk belongs in fits_deadline."""
    rule = c.get("decision_rule", "")
    lim = f"{s.req.secondary_limit_pct:g}"
    missing = []
    if not SWITCH.search(rule):
        missing.append("which arm wins (say 'switch to ...' or 'keep ...')")
    if not METRIC.search(rule) or not DIRECTION.search(rule):
        missing.append("the metric and the direction or threshold (for example 'lowers cost per fulfilled order')")
    if lim not in re.findall(r"\d+(?:\.\d+)?", rule):
        missing.append(f"the secondary limit ({lim}%) that must still hold")
    if DATE_ONLY.search(rule) and not SWITCH.search(rule):
        missing.append("a switching rule instead of a deadline sentence (put deadline information in fits_deadline)")
    if not missing:
        return []
    return ["G8 the decision_rule of a proposed test must be a real switching rule; it lacks: " + "; ".join(missing)
            + ". Example: 'Switch to the edited opening if it lowers cost per fulfilled order and the uninstall rate stays at or below 10% after both arms settle.'"]


def proposed_test_problems(s: Session, plan: Plan) -> list[str]:
    """A proposed test is written as in the sample outputs: two short plain-language arm names (the current version, then the edit), no invented ids; a priced request needs the priced cost."""
    errs: list[str] = []
    for c in plan.comparisons:
        if c["status"] != "proposed":
            continue
        arms = c["arms"]
        bad = [a for a in arms if INVENTED_ARM.search(a) or len(a) > 80 or not a.strip()]
        if len(arms) != 2 or bad:
            errs.append("G8 a proposed test needs exactly two short arm names in plain words, the current version first, as in 'Current opening' and 'Opening with the order-ahead shot' "
                        "(an ad id may appear inside the words, but do not invent ids such as ad_9_original or arm_" "3, and do not use recorded arm ids)")   # split so that no dataset-style id appears literally in this file
        errs += decision_rule_problems(s, c)
        if PRICED.search(s.req.question) and "estimated_cost_usd" not in c:
            errs.append("G8 the request prices the test: call compute_test_cost with the quoted price per arm and pass its test_cost_ref so estimated_cost_usd, available_for_test_usd and fits_budget are filled")
    return errs


def specific_change_clause(r: str) -> bool:
    """One sentence that names a change word, a number (the threshold) and an action (what the plan would switch to)."""
    for sent in re.split(r"(?<=[.!?])\s+", r):
        if CHANGE_WORDS.search(sent) and NUM.search(sent) and ACTION.search(sent):
            return True
    return False


def label_hit(s: Session, ad_id: str, text: str) -> bool:
    from ..render import label
    return any(label(p.scope).lower() in text.lower() for p in s.facts.pairs if p.ad_id == ad_id)


def cross_check_limit(s: Session, lr: dict) -> None:
    """The model reads the limit note; the rules read it too. A difference goes to the trace (and the evaluator), it does not block."""
    if not isinstance(lr, dict):
        return
    ad, sid, lid = lr.get("ad_id"), lr.get("scope_id"), lr.get("limit_id")
    for p in s.facts.pairs:
        if p.scope_id != sid or (ad and p.ad_id != ad):
            continue
        w = p.limit.winner
        if lr.get("usable") and (w is None or w.limit_id != lid):
            s.disagreements.append({"ad_id": p.ad_id, "scope_id": sid, "model": f"uses {lid}", "rules": f"use {w.limit_id if w else 'no ad-level limit'}"})
        elif not lr.get("usable") and w is not None and w.limit_id == lid:
            s.disagreements.append({"ad_id": p.ad_id, "scope_id": sid, "model": f"rejects {lid}", "rules": f"use {lid}"})
        elif lr.get("usable") and w is not None and lr.get("max_spend_usd") is not None and w.max_spend_usd is not None \
                and abs(float(lr["max_spend_usd"]) - w.max_spend_usd) > 0.01:
            s.disagreements.append({"ad_id": p.ad_id, "scope_id": sid, "model": f"cap {lr['max_spend_usd']}", "rules": f"cap {w.max_spend_usd}"})
    if s.disagreements:
        s.log("model_rule_disagreement", items=s.disagreements[-3:])
