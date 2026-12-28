#!/usr/bin/env python3
"""Deterministic, label-blind error-oriented Router for QSVR v2."""

from __future__ import annotations

import itertools
import math
from typing import Any

try:
    from .qsvr_router import D1_THRESHOLD, d1_action
except ImportError:
    from qsvr_router import D1_THRESHOLD, d1_action


def trigger_features(row: dict[str, Any], params: dict[str, Any], weights: dict[str, int]) -> dict[str, bool]:
    if d1_action(row) != "PASS":
        return {}
    quality_flags = set((row.get("quality") or {}).get("quality_flags", []))
    return {
        "presence_disagreement": bool(row.get("presence_disagreement")),
        "class_disagreement": bool(row.get("class_disagreement")),
        "low_conf_evidence": bool(row.get("low_conf_evidence")),
        "small_object": row.get("min_box_area_ratio_4r_sq") is not None
        and float(row["min_box_area_ratio_4r_sq"]) <= float(params["small_object_area_ratio_4r_squared"]),
        "circle_boundary": row.get("boundary_gap_norm") is not None
        and float(row["boundary_gap_norm"]) <= float(params["boundary_gap_over_r"]),
        "crop_padding": float(row.get("crop_padding_ratio", 0.0)) > 0.0
        or "crop_padding" in quality_flags,
        "image_quality": bool(quality_flags - {"crop_padding"}),
        "margin": row.get("margin") is not None
        and float(row["margin"]) <= float(params["margin_threshold"]),
    }


def error_score(row: dict[str, Any], params: dict[str, Any], weights: dict[str, int]) -> tuple[int, dict[str, bool]]:
    triggers = trigger_features(row, params, weights)
    return sum(int(weights[name]) for name, active in triggers.items() if active), triggers


def routed_ids(
    rows: list[dict[str, Any]],
    params: dict[str, Any],
    weights: dict[str, int],
    *,
    cap_count: int | None = None,
) -> set[str]:
    eligible = []
    for row in rows:
        score, triggers = error_score(row, params, weights)
        if score >= int(params["minimum_error_score"]):
            eligible.append((row, score, triggers))
    fraction = min(1.0, max(0.0, float(params["first_round_review_budget"])))
    cap = math.floor(len(rows) * fraction) if cap_count is None else max(0, min(len(rows), int(cap_count)))

    def priority(item):
        row, score, _triggers = item
        area = row.get("min_box_area_ratio_4r_sq")
        gap = row.get("boundary_gap_norm")
        return (
            -score,
            float(row.get("margin", math.inf)),
            float(area) if area is not None else math.inf,
            float(gap) if gap is not None else math.inf,
            row["id"],
        )

    eligible.sort(key=priority)
    return {row["id"] for row, _score, _triggers in eligible[:cap]}


def candidate_grid(grid: dict[str, Any]) -> list[dict[str, Any]]:
    values = grid["candidate_grid"]
    profiles = grid.get("weight_profiles") or {"balanced": grid["score_weights"]}
    keys = (
        "margin_threshold",
        "small_object_area_ratio_4r_squared",
        "boundary_gap_over_r",
        "minimum_error_score",
        "first_round_review_budget",
    )
    candidates = []
    for profile_name, weights in profiles.items():
        for combination in itertools.product(*(values[key] for key in keys)):
            params = dict(zip(keys, combination))
            candidate_id = profile_name + "_v2_" + "_".join(
                f"{key}={str(value).replace('.', 'p')}" for key, value in params.items()
            )
            candidates.append({
                "candidate_id": candidate_id,
                "grid_order": len(candidates),
                "weight_profile": profile_name,
                "weights": weights,
                "params": params,
            })
    return candidates
