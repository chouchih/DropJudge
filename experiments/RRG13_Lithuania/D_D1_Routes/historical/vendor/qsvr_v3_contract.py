#!/usr/bin/env python3
"""CPU-only contract helpers for selective frozen-P1 review."""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from copy import deepcopy
from typing import Any

try:
    from .qsvr_router import D1_THRESHOLD, p1_action
except ImportError:
    from qsvr_router import D1_THRESHOLD, p1_action


class CacheMismatch(ValueError):
    pass


def require_frozen_router(frozen: dict[str, Any]) -> dict[str, Any]:
    if frozen.get("status") != "TRAIN_GATE_PASSED_ROUTER_FROZEN":
        raise CacheMismatch("Dev diagnostic requires a passing Train-frozen Router")
    candidate = frozen.get("selected_candidate")
    if not candidate or candidate.get("gate_feasible") is not True:
        raise CacheMismatch("frozen Train Router candidate is missing or infeasible")
    if frozen.get("dev_used_for_selection") is not False:
        raise CacheMismatch("frozen Router provenance does not certify Train-only selection")
    return candidate


def freeze_router_from_train(train_result: dict[str, Any], provenance: dict[str, str], frozen_at: str) -> dict[str, Any]:
    """Freeze only a passing Train result; Dev results are not an input to this function."""
    if train_result.get("status") != "TRAIN_GATE_PASSED_ROUTER_FROZEN":
        raise ValueError("Train gate did not pass; no router may be frozen")
    candidate = train_result.get("selected_candidate")
    if not candidate or candidate.get("gate_feasible") is not True:
        raise ValueError("selected Train candidate is missing or infeasible")
    return {
        "status": "TRAIN_GATE_PASSED_ROUTER_FROZEN",
        "frozen_at": frozen_at,
        "selected_candidate": deepcopy(candidate),
        "provenance_sha256": dict(provenance),
        "selection_source": "Train group-aware CV only",
        "dev_used_for_selection": False,
    }


def d1_action(row: dict[str, Any]) -> str:
    if row.get("d1_valid") is not True or row.get("score_d1") is None:
        return "NONPASS"
    return "PASS" if float(row["score_d1"]) <= D1_THRESHOLD else "NONPASS"


def frozen_p1_action(row: dict[str, Any] | None) -> str:
    if row is None or row.get("valid") is not True or row.get("invalid_reason"):
        return "CONFIRM"
    return p1_action(row)


def compose_v3_action(d1_row: dict[str, Any], p1_row: dict[str, Any] | None, selected: bool) -> str:
    """P1 is a one-way veto/confirm reviewer and never rescues D1 NONPASS."""
    frozen_d1 = d1_action(d1_row)
    if frozen_d1 != "PASS":
        return "NONPASS"
    if not selected:
        return "PASS"
    action = frozen_p1_action(p1_row)
    return action if action in {"NONPASS", "CONFIRM"} else "PASS"


def validate_cache_alignment(
    d1_rows: list[dict[str, Any]],
    p1_rows: list[dict[str, Any]],
    *,
    expected_hashes: dict[str, str],
    actual_hashes: dict[str, str],
    expected_count: int = 2_192,
) -> dict[str, dict[str, Any]]:
    for name, expected in expected_hashes.items():
        if actual_hashes.get(name) != expected:
            raise CacheMismatch(f"SHA-256 mismatch: {name}")
    d1_by_id = {row.get("id"): row for row in d1_rows}
    p1_by_id = {row.get("sample", {}).get("code2_sample_id"): row for row in p1_rows}
    if len(d1_by_id) != len(d1_rows) or len(p1_by_id) != len(p1_rows):
        raise CacheMismatch("duplicate D1/P1 query IDs")
    if len(d1_by_id) != expected_count or len(p1_by_id) != expected_count or set(d1_by_id) != set(p1_by_id):
        raise CacheMismatch("D1/P1 cache ID coverage mismatch")

    for identity, d1 in d1_by_id.items():
        p1 = p1_by_id[identity]
        sample = p1.get("sample") or {}
        if p1.get("mode") != "vlm_det" or p1.get("model") != "qwen3vl_8b":
            raise CacheMismatch(f"P1 method/model mismatch: {identity}")
        if p1.get("model_revision") != "0c351dd01ed87e9c1b53cbc748cba10e6187ff3b":
            raise CacheMismatch(f"P1 model revision mismatch: {identity}")
        if (p1.get("prompt_version"), p1.get("schema_order"), p1.get("score_mode"), p1.get("views")) != (
            "v4.0", "answer_first", "verbal", "both"
        ):
            raise CacheMismatch(f"P1 invocation mismatch: {identity}")
        label = {1: "unsafe", 0: "safe"}.get(int(d1["label"]))
        if label is None or p1.get("label") != label:
            raise CacheMismatch(f"label mismatch: {identity}")
        if sample.get("group_id") != d1.get("group_id") or sample.get("split") != d1.get("split"):
            raise CacheMismatch(f"group/split mismatch: {identity}")
        p1_image = Path(p1.get("image", ""))
        d1_image = Path(d1.get("image_path", ""))
        if (
            p1_image.name != d1.get("image_name")
            or p1_image.resolve() != d1_image.resolve()
            or Path(str(sample.get("img_id", ""))).name != d1_image.stem
            or not d1.get("image_sha256")
        ):
            raise CacheMismatch(f"image identity mismatch: {identity}")
        for p1_key, d1_key in (("x", "cx"), ("y", "cy"), ("r", "r")):
            if abs(float(p1[p1_key]) - float(d1[d1_key])) > 1e-6:
                raise CacheMismatch(f"geometry mismatch ({p1_key}): {identity}")
    return p1_by_id


def validate_group_folds(train_rows: list[dict[str, Any]], fold_rows: list[dict[str, Any]], *, k: int = 5) -> dict[str, int]:
    query_counts = Counter(row["group_id"] for row in train_rows)
    by_group = {row.get("group_id"): row for row in fold_rows}
    if len(by_group) != len(fold_rows) or set(by_group) != set(query_counts):
        raise CacheMismatch("Train group-fold manifest does not exactly cover frozen groups")
    assignment = {}
    for group, count in query_counts.items():
        entry = by_group[group]
        fold = int(entry["fold"])
        if not 0 <= fold < k or (entry.get("n_queries") not in (None, "") and int(entry["n_queries"]) != count):
            raise CacheMismatch(f"Train group-fold row mismatch: {group}")
        assignment[group] = fold
    return assignment


def summarize_v3(rows: list[dict[str, Any]], actions: dict[str, str], routed: set[str]) -> dict[str, Any]:
    unsafe = [row for row in rows if int(row["label"]) == 1]
    negative = [row for row in rows if int(row["label"]) == 0]
    resolved = len(unsafe) + len(negative)
    unsafe_pass = sum(actions.get(row["id"]) == "PASS" for row in unsafe)
    negative_pass = sum(actions.get(row["id"]) == "PASS" for row in negative)
    return {
        "n": len(rows),
        "unsafe_n": len(unsafe),
        "unsafe_pass": unsafe_pass,
        "unsafe_miss": unsafe_pass / len(unsafe) if unsafe else None,
        "negative_n": len(negative),
        "negative_pass": negative_pass,
        "negative_auto_pass": negative_pass / len(negative) if negative else None,
        "unresolved_excluded": len(rows) - resolved,
        "routed_count": len(routed),
        "projected_p1_review_rate": len(routed) / len(rows) if rows else None,
        "pass_n": sum(actions.get(row["id"]) == "PASS" for row in rows),
        "confirm_n": sum(actions.get(row["id"]) == "CONFIRM" for row in rows),
        "nonpass_n": sum(actions.get(row["id"]) == "NONPASS" for row in rows),
        "missing_action_n": sum(actions.get(row["id"]) not in {"PASS", "CONFIRM", "NONPASS"} for row in rows),
    }


def group_metrics(rows: list[dict[str, Any]], actions: dict[str, str], routed: set[str]) -> list[dict[str, Any]]:
    by_group: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        by_group.setdefault(row["group_id"], []).append(row)

    result = []
    for group_id, group_rows in sorted(by_group.items()):
        metrics = summarize_v3(group_rows, actions, routed & {row["id"] for row in group_rows})
        result.append({"group_id": group_id, **metrics})
    return result
