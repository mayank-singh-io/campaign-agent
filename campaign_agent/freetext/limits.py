"""Rules-first classifier for `ad_limits.reason`. No model is involved; general lifecycle and keyword patterns, no brand, market or product names.

Two questions are answered per string:
  validity  USABLE (SIGNED / APPROVED / REVISED / CURRENT_NOTE) or NOT usable (PROVISIONAL / SUPERSEDED / FUTURE / NOT_APPROVED)
  kinds     what the row talks about (cap, capacity, booking_block, contribution, test_terms, creative_requirement, ...)
The date rule (effective_on / reported_on <= as_of) is applied by the data layer, not here.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

USABLE = {"SIGNED", "APPROVED", "REVISED", "CURRENT_NOTE"}
UNKNOWN = "UNKNOWN"

CROSS_CHECK = re.compile(r"^cross-check this unit against the same placement sign-off\.\s*", re.I)

# (validity, regex) tried in order; the first match wins. Lifecycle words first (they decide whether a note may be used at all),
# then affirmative wording for notes that simply confirm something is available or allowed. The patterns are deliberately general:
# they name the lifecycle (signed / approved / revised / provisional / superseded / not approved / next cycle), not any one market,
# brand or product. A string with no recognisable cue is UNKNOWN (never silently usable); `python -m campaign_agent.freetext.coverage` lists them.
VALIDITY_RULES: list[tuple[str, re.Pattern]] = [(v, re.compile(p, re.I)) for v, p in [
    ("NOT_APPROVED", r"\bnot approved for (the|this) current\b|^not approved\b"),
    ("SUPERSEDED", r"supersed|\breplaced by\b|\binitially\b"),
    ("FUTURE", r"\btoo late to use\b|^next\b|^the next\b"),
    ("PROVISIONAL", r"^(earlier )?provisional\b|^tentative\b"),
    ("SUPERSEDED", r"^(preliminary|the (preliminary|first|working draft|earlier|initial|provisional|unsigned)|(an? )?(working )?draft|unsigned|mock-up initially)\b"),
    ("FUTURE", r"\b(expected|returns?|resumes?|opens?|starts?|withdrawn|replaces?|replaced|switches?)\b[^.]*\b(after|in|at) the (next|later)\b"),
    ("SIGNED", r"^(current )?signed\b"),
    ("APPROVED", r"^(current )?approved\b|^(placement |spend )?approval\b|^updated [\w ]{0,30}approval\b|\b(operations|ops) cleared\b|^approved\b"),
    ("REVISED", r"^revised\b[^.]*\b(clearance|approval)\b"),
    ("CURRENT_NOTE", r"\b(confirmed|signed|cleared|clearance|approved|enough|safely|supports?|accepts?|attach(es)?|available|permitted|allowed|"
                    r"can (support|run|use)|uses?|must|needs?|should|requires?|keep|has no remaining|creative names)\b|^use\b"),
]]

# A row can carry several kinds at once (a rollout clearance can also spell out test terms), so every matching rule counts.
KIND_RULES: list[tuple[str, re.Pattern]] = [(k, re.compile(p, re.I)) for k, p in [
    ("cap", r"\b(spend|placement|rollout) (clearance|approval)\b|\bceiling\b|\bcleared up to\b|\b(supports|can support) only\b|\bno remaining\b|"
            r"^revised\b[^.]*\bclearance\b"),
    ("capacity", r"\bcapacity (limit|for)\b|\b(backup|local|spare) capacity\b|\ballocation (limit|window)\b|\bapproval for stock\b|^(provisional allocation|next release)\b"),
    ("booking_block", r"indivisible booking|\bfull block\b"),
    ("contribution", r"contribution(?: is)?\s+\$"),
    ("test_terms", r"\bper arm\b|\btest terms\b|\baccelerated\b|\bboth (arms|slots) attach\b"),
    ("creative_blocker", r"\bcreative (names|mentions|cites)\b"),
    ("creative_requirement", r"trafficking handoff|slot spec|booking proposal|artwork|video|caption|\bcuts?\b|image|photo|picture|render|swipe|gallery|"
                             r"creative|layout|mock-up|talent|motion|draft|unsigned|first quote|quote assumed|\bpage\b|\bslot\b|\bbrief\b|\bunit accepts\b"),
]]
DEFAULT_KINDS = ("cap",)

_TOTAL = re.compile(r"\$([\d,]+(?:\.\d+)?)\s+total")
_CONTRIB = re.compile(r"contribution(?: is)?\s+\$([\d,]+(?:\.\d+)?)", re.I)


@dataclass(frozen=True)
class LimitText:
    validity: str
    kinds: tuple[str, ...]
    cross_check: bool = False
    fields: dict = field(default_factory=dict)

    @property
    def usable(self) -> bool:
        return self.validity in USABLE


def classify_limit(text: str) -> LimitText:
    body = text.strip()
    cross = bool(CROSS_CHECK.match(body))
    body = CROSS_CHECK.sub("", body)
    validity = next((v for v, rx in VALIDITY_RULES if rx.search(body)), UNKNOWN)
    kinds = tuple(k for k, rx in KIND_RULES if rx.search(body)) or DEFAULT_KINDS
    fields: dict = {}
    if m := _TOTAL.search(body):
        fields["booking_total_usd"] = float(m.group(1).replace(",", ""))
    if m := _CONTRIB.search(body):
        fields["contribution_per_order_usd"] = float(m.group(1).replace(",", ""))
    if re.search(r"no partial placement", body, re.I):
        fields["no_partial_placement"] = True
    if re.search(r"not a per-arm test fee", body, re.I):
        fields["not_a_test_fee"] = True
    return LimitText(validity, kinds, cross, fields)
