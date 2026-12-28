#!/usr/bin/env python3
"""Frozen, deterministic QSVR trigger and decision helpers."""

from __future__ import annotations

import math
from collections import Counter
from typing import Any


D1_THRESHOLD = 0.1524452418088913
P1_T_HIGH = 0.05
P1_C = 0.0


def d1_action(row: dict[str, Any]) -> str:
    if row.get("d1_valid") is not True or row.get("score_d1") is None:
        return "NONPASS"
    return "PASS" if float(row["score_d1"]) <= D1_THRESHOLD else "NONPASS"


def p1_action(row: dict[str, Any]) -> str:
    evidence = row.get("evidence") or []
    score_inside = max((float(item.get("conf", 0.0)) for item in evidence if item.get("inside") is True), default=0.0)
    if score_inside >= P1_T_HIGH:
        return "NONPASS"
    canon = row.get("vlm") if row.get("valid") is True else None
    if canon is None:
        return "CONFIRM"
    if canon.get("people_vehicle") == "yes":
        return "NONPASS"
    if canon.get("people_vehicle") == "no" and float(canon.get("pv_confidence", 0.0)) >= P1_C:
        return "PASS"
    return "CONFIRM"


def trigger_reasons(row: dict[str, Any], params: dict[str, Any], family: str) -> list[str]:
    if d1_action(row) != "PASS":
        return []
    reasons = []
    if float(row["margin"]) <= float(params["margin"]):
        reasons.append("margin")
    if family == "B3":
        return reasons
    if row.get("presence_disagreement") or row.get("class_disagreement") or float(row.get("score_difference", 0.0)) >= float(params["score_difference"]):
        reasons.append("view_disagreement")
    if row.get("low_conf_evidence"):
        reasons.append("low_conf_evidence")
    area = row.get("min_box_area_ratio_4r_sq")
    if area is not None and float(area) <= float(params["box_area_ratio"]):
        reasons.append("small_object")
    gap = row.get("boundary_gap_norm")
    if gap is not None and float(gap) <= float(params["boundary_gap_over_r"]):
        reasons.append("boundary")
    quality = (row.get("quality") or {}).get("quality_flags", [])
    if quality:
        reasons.append("quality")
    return reasons


def routed_ids(rows: list[dict[str, Any]], family: str, params: dict[str, Any], *, cap_count: int | None = None) -> set[str]:
    triggered = [(row, trigger_reasons(row, params, family)) for row in rows]
    triggered = [(row, reasons) for row, reasons in triggered if reasons]
    budget = min(1.0, max(0.0, float(params.get("review_budget", 1.0))))
    cap = math.floor(len(rows) * budget) if cap_count is None else max(0, min(len(rows), int(cap_count)))

    def priority(item):
        row, reasons = item
        reason_set = set(reasons)
        area = row.get("min_box_area_ratio_4r_sq")
        gap = row.get("boundary_gap_norm")
        # Trigger priority follows the preregistered order; ties are fully deterministic.
        return (
            -int("margin" in reason_set),
            -int("view_disagreement" in reason_set),
            -int("small_object" in reason_set or "low_conf_evidence" in reason_set),
            -int("boundary" in reason_set),
            -int("quality" in reason_set),
            float(row.get("margin", math.inf)),
            -float(row.get("score_difference", 0.0)),
            float(area) if area is not None else math.inf,
            float(gap) if gap is not None else math.inf,
            row["id"],
        )

    selected = sorted(triggered, key=priority)[:cap]
    return {row["id"] for row, _reasons in selected}


def qsvr_action(review_record: dict[str, Any] | None) -> str:
    if not review_record or review_record.get("schema_valid") is not True:
        return "CONFIRM"
    return "PASS" if review_record.get("qsvr_action") == "PASS" else "CONFIRM"


def consistency_action(first: dict[str, Any] | None, second: dict[str, Any] | None) -> str:
    if not first or not second or first.get("schema_valid") is not True or second.get("schema_valid") is not True:
        return "CONFIRM"
    critical = ("obstacle_visible", "relation_to_circle", "small_or_occluded", "image_quality", "evidence_view", "reason_code")
    if any(first["review"].get(key) != second["review"].get(key) for key in critical):
        return "CONFIRM"
    if qsvr_action(first) != "PASS" or qsvr_action(second) != "PASS":
        return "CONFIRM"
    return "PASS"


def summarize_actions(rows: list[dict[str, Any]], actions: dict[str, str], review_ids: set[str], second_ids: set[str] | None = None, http_calls: dict[str, int] | None = None) -> dict[str, Any]:
    second_ids = second_ids or set()
    http_calls = http_calls or {}
    counts = Counter(actions.get(row["id"], "MISSING") for row in rows)
    unsafe = [row for row in rows if int(row["label"]) == 1]
    negative = [row for row in rows if int(row["label"]) == 0]
    unsafe_pass = sum(actions.get(row["id"]) == "PASS" for row in unsafe)
    negative_pass = sum(actions.get(row["id"]) == "PASS" for row in negative)
    total_calls = sum(http_calls.get(identity, 0) for identity in review_ids | second_ids)
    return {
        "n": len(rows),
        "unsafe": len(unsafe),
        "unsafe_pass": unsafe_pass,
        "unsafe_miss": unsafe_pass / len(unsafe) if unsafe else None,
        "negative": len(negative),
        "negative_pass": negative_pass,
        "negative_auto_pass": negative_pass / len(negative) if negative else None,
        "confirm": counts["CONFIRM"],
        "confirm_rate": counts["CONFIRM"] / len(rows) if rows else None,
        "nonpass": counts["NONPASS"],
        "nonpass_rate": counts["NONPASS"] / len(rows) if rows else None,
        "pass": counts["PASS"],
        "review_unique": len(review_ids),
        "review_rate": len(review_ids) / len(rows) if rows else None,
        "second_call_unique": len(second_ids),
        "second_call_rate": len(second_ids) / len(rows) if rows else None,
        "total_vlm_http_calls": total_calls,
        "invalid_or_missing_actions": counts["MISSING"],
    }
