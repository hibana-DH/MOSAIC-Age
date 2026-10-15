"""Shared formal/holdout evaluation representation contract.

The functions in this module transform metadata only. They never inspect an
outcome to select a conversion rule, and they never overwrite reported time.
"""

from __future__ import annotations

import json
from typing import Any, Mapping

import numpy as np


DAY_SCALE_FACTORS = {
    "day": 1.0,
    "week": 7.0,
    "month": 30.4375,
    "year": 365.25,
}

NONCALENDAR_TOKENS = (
    "simulat",
    "crop_harvest",
    "cropping_sequence",
    "growth_stage",
    "phase_event",
    "pore_volume",
    "l/s ratio",
    "cumulative percolate",
    "season",
    "calendar_date",
    "fit_window",
)

NONCONVERSION_STATUS_TOKENS = (
    "not_converted",
    "noncalendar",
    "non-calendar",
)


def finite(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if np.isfinite(number) else None


def evaluation_time_day(record: Mapping[str, Any]) -> tuple[float | None, str]:
    """Return a model-day coordinate plus an explicit derivation status."""

    scale = str(record.get("time_scale") or "").strip().lower()
    unit = str(
        record.get("time_unit_original") or record.get("time_unit") or ""
    ).strip().lower()
    reported_status = str(record.get("time_day_status") or "").strip().lower()
    evaluation_status = str(record.get("evaluation_time_status") or "").strip()
    time_type = str(record.get("time_type") or "").strip().lower()
    semantic = f"{scale}|{unit}|{reported_status}|{time_type}"

    prederived = finite(record.get("evaluation_time_day"))
    if prederived is not None:
        if prederived < 0:
            return None, "invalid_negative_time_coordinate"
        return prederived, evaluation_status or "prederived_calendar_day"

    # A source-reported or explicitly derived day outranks a broad unit label.
    explicit_day = finite(record.get("time_day"))
    if explicit_day is not None and not any(
        token in reported_status for token in NONCONVERSION_STATUS_TOKENS
    ):
        if explicit_day < 0:
            return None, "invalid_negative_time_coordinate"
        return explicit_day, "reported_or_source_derived_calendar_day"

    value = finite(record.get("time_order_value"))
    if value is None:
        value = finite(record.get("time_value"))
    if value is None:
        value = finite(record.get("time_value_original"))
    if value is None:
        return None, "missing_time_coordinate"
    if value < 0:
        return None, "invalid_negative_time_coordinate"

    if "calendar_year" in semantic and not any(
        token in semantic for token in ("since", "after", "elapsed", "offset", "trial")
    ):
        return None, "absolute_calendar_coordinate_not_elapsed"
    if any(token in semantic for token in NONCALENDAR_TOKENS):
        return None, "noncalendar_sequence_not_converted"
    if scale == "ordered:day" and unit not in {"", "d", "day", "days"}:
        return None, "ordered_day_unit_conflict"
    if scale == "calendar_day":
        return value, "reported_calendar_day"

    # The token order matters because 'reported_aging_days' includes 'day'.
    if "week" in semantic:
        return value * DAY_SCALE_FACTORS["week"], "derived_week_to_day"
    if "month" in semantic:
        return value * DAY_SCALE_FACTORS["month"], "derived_month_to_day"
    if "year" in semantic:
        return value * DAY_SCALE_FACTORS["year"], "derived_year_to_day"
    if "day" in semantic or unit == "d":
        return value, "reported_elapsed_day"
    return None, "unsupported_time_semantics"


def collapse_p1_role_pools(record: Mapping[str, Any]) -> tuple[list[float] | None, str]:
    """Collapse reviewed components to the three pools used by the frozen P1 head."""

    try:
        roles = json.loads(str(record.get("roles_json")))
        fractions = json.loads(str(record.get("closed_fractions_json")))
    except (TypeError, ValueError, json.JSONDecodeError):
        return None, "invalid_composition_json"
    if len(roles) != len(fractions):
        return None, "role_fraction_length_mismatch"

    pools = {"labile": 0.0, "intermediate": 0.0, "stable": 0.0}
    for role, fraction in zip(roles, fractions):
        role = str(role)
        value = finite(fraction)
        if role not in pools or value is None or value < 0:
            return None, "unmapped_or_invalid_component"
        pools[role] += value
    if any(value <= 0 for value in pools.values()):
        return None, "missing_positive_three_role_pool"

    return [
        float(np.log(pools["labile"] / pools["stable"])),
        float(np.log(pools["intermediate"] / pools["stable"])),
    ], "success_three_role_alr"


def primary_holdout_relation(record: Mapping[str, Any]) -> bool:
    """Allow primary external scoring only for predeclared compatible relations."""

    relation = str(record.get("holdout_relation_type") or "")
    return relation in {"exact_protocol", "same_compatible_superdomain"}

