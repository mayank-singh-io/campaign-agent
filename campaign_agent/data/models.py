"""Plain read-only records, one per table row. Field names match the database columns."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Request:
    case_id: str
    campaign_id: str
    question: str
    as_of: str
    decision_deadline: str
    budget_usd: float
    objective: str
    success_event: str
    outcome_value_usd: float | None
    incentive_cost_usd: float | None
    secondary_metric: str
    secondary_operator: str
    secondary_limit_pct: float | None


@dataclass(frozen=True)
class Brief:
    campaign_id: str
    brand: str            # from the brief's file name (a lower-case brand slug)
    title: str
    about: str
    primary_metric: str
    qualifying_outcome: str
    total_budget_usd: float
    testing_allowance_usd: float
    decision_deadline: str


@dataclass(frozen=True)
class Scope:
    scope_id: str
    case_id: str | None   # None = peer scope, not tied to any case
    country: str
    region: str | None
    audience: str
    platform: str
    channel: str
    device: str | None
    os: str | None
    language: str | None
    age_band: str | None
    eligible: bool | None
    max_spend_usd: float | None


@dataclass(frozen=True)
class Delivery:
    delivery_id: str
    scope_id: str
    delivery_date: str
    impressions: int
    clicks: int
    interactions: int | None
    video_starts: int | None
    spend_usd: float
    ad_id: str


@dataclass(frozen=True)
class Ad:
    ad_id: str
    campaign_id: str
    ad_copy: str | None
    cta: str | None
    media_path: str
    ad_source: str        # "campaign" or "peer"
    brand: str


@dataclass(frozen=True)
class Outcome:
    report_id: str
    delivery_id: str
    event: str
    stage: str            # "funnel" or "outcome"
    count: int | None
    reported_on: str
    settles_on: str | None
    measurement_definition: str | None


@dataclass(frozen=True)
class Secondary:
    report_id: str
    delivery_id: str
    metric: str
    numerator: int | None
    denominator: int | None
    window_days: int
    reported_on: str
    settles_on: str | None


@dataclass(frozen=True)
class AdLimit:
    limit_id: str
    scope_id: str
    ad_id: str
    max_spend_usd: float | None
    remaining_capacity: int | None
    effective_on: str
    reported_on: str
    reason: str


@dataclass(frozen=True)
class AbArm:
    comparison_id: str
    arm_id: str
    delivery_id: str
    assignment_method: str
    changed_element: str
    held_fixed: str
    reported_on: str


@dataclass(frozen=True)
class Segment:
    segment_report_id: str
    delivery_id: str
    segment_start_ms: int
    segment_end_ms: int
    playbacks_at_start: int
    playbacks_at_end: int
    cta_clicks: int | None
    reported_on: str
