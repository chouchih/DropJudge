"""Approved H/V zero-area box isolation and fail-closed action propagation."""

from __future__ import annotations

import math
from typing import Any


POLICY_ID = "EVD4UAV_SUPPLEMENTARY_ZERO_AREA_BOX_POLICY_V1"
ALLOWED_PANELS = {"EVD4UAV_SUPPLEMENTARY"}
ALLOWED_STAGES = {"D1_GLOBAL", "D1_LOCAL"}


class UnsupportedDetectionBox(ValueError):
    def __init__(self, reason: str, audit_record: dict[str, Any]):
        super().__init__(reason)
        self.reason = reason
        self.audit_record = audit_record


def _safe_number(value: Any) -> float | str | None:
    if isinstance(value, bool):
        return str(value)
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return str(value)
    if math.isnan(numeric):
        return "NaN"
    if math.isinf(numeric):
        return "Infinity" if numeric > 0 else "-Infinity"
    return numeric


def classify_xywh(xywh: list[Any] | tuple[Any, ...]) -> tuple[str, str | None]:
    """Return valid/zero_area; reject negative, non-finite, and malformed geometry."""
    if not isinstance(xywh, (list, tuple)) or len(xywh) != 4:
        raise ValueError("bbox must have exactly four xywh values")
    if any(isinstance(value, bool) for value in xywh):
        raise ValueError("boolean bbox coordinate is an unauthorized anomaly")
    values = [float(value) for value in xywh]
    if not all(math.isfinite(value) for value in values):
        raise ValueError("non-finite bbox coordinate is an unauthorized anomaly")
    _x, _y, width, height = values
    if width < 0 or height < 0:
        raise ValueError("negative bbox width/height is an unauthorized anomaly")
    zero_width, zero_height = width == 0, height == 0
    if zero_width or zero_height:
        if zero_width and zero_height:
            return "zero_area", "zero_width_and_height"
        return "zero_area", "zero_width" if zero_width else "zero_height"
    return "valid", None


def classify_xyxy(xyxy: list[Any] | tuple[Any, ...]) -> tuple[str, str | None, list[float]]:
    if not isinstance(xyxy, (list, tuple)) or len(xyxy) != 4:
        raise ValueError("xyxy box must have exactly four values")
    if any(isinstance(value, bool) for value in xyxy):
        raise ValueError("boolean xyxy coordinate is an unauthorized anomaly")
    coords = [float(value) for value in xyxy]
    if not all(math.isfinite(value) for value in coords):
        raise ValueError("non-finite xyxy coordinate is an unauthorized anomaly")
    x1, y1, x2, y2 = coords
    width, height = x2 - x1, y2 - y1
    state, reason = classify_xywh([x1, y1, width, height])
    return state, reason, [x1, y1, width, height]


def audit_record(
    *, panel: str, stage: str, image_id: str, sequence_id: str, group_id: str,
    query_circle_ids: list[str], box_index: int, raw_xyxy: list[Any], raw_xywh: list[Any],
    transformed_xyxy: list[Any] | None, transformed_xywh: list[Any] | None,
    class_id: Any, confidence: Any, classification: str, reason: str | None,
    model_class_id: Any = None,
    raw_xywh_format: str = "native_unspecified",
) -> dict[str, Any]:
    if panel not in ALLOWED_PANELS:
        raise ValueError(f"panel outside approved scope: {panel}")
    if stage not in ALLOWED_STAGES:
        raise ValueError(f"stage outside approved scope: {stage}")
    if not query_circle_ids or len(set(query_circle_ids)) != len(query_circle_ids):
        raise ValueError("query_circle_ids must be non-empty and deduplicated")
    if classification not in {"zero_area", "unsupported"}:
        raise ValueError(f"invalid anomaly classification: {classification}")
    return {
        "policy_id": POLICY_ID,
        "panel": panel,
        "stage": stage,
        "image_id": image_id,
        "sequence_id": sequence_id,
        "group_id": group_id,
        "query_circle_ids": sorted(query_circle_ids),
        "box_index": int(box_index),
        "raw_xyxy": [_safe_number(value) for value in raw_xyxy],
        "raw_xywh": [_safe_number(value) for value in raw_xywh],
        "raw_xywh_format": raw_xywh_format,
        "transformed_xyxy": None if transformed_xyxy is None else [_safe_number(value) for value in transformed_xyxy],
        "transformed_xywh": None if transformed_xywh is None else [_safe_number(value) for value in transformed_xywh],
        "class_id": _safe_number(class_id),
        "model_class_id": _safe_number(model_class_id),
        "confidence": _safe_number(confidence),
        "classification": classification,
        "reason": reason,
    }


def action_overrides(
    query_id: str,
    *,
    global_anomaly_ids: set[str],
    local_anomaly_ids: set[str],
    base_c0: str,
    base_c1: str,
    base_c2: str,
) -> dict[str, Any]:
    """Global evidence affects all methods; local D1 evidence affects C0/C2 only."""
    if query_id in global_anomaly_ids:
        return {
            "c0_action": "CONFIRM", "c1_action": "CONFIRM", "c2_action": "CONFIRM",
            "forced_confirm_reason": "global_zero_area_box",
            "global_anomaly": True, "local_anomaly": query_id in local_anomaly_ids,
        }
    if query_id in local_anomaly_ids:
        return {
            "c0_action": "CONFIRM", "c1_action": base_c1, "c2_action": "CONFIRM",
            "forced_confirm_reason": "local_zero_area_box",
            "global_anomaly": False, "local_anomaly": True,
        }
    return {
        "c0_action": base_c0, "c1_action": base_c1, "c2_action": base_c2,
        "forced_confirm_reason": None,
        "global_anomaly": False, "local_anomaly": False,
    }


def anomaly_counts(records: list[dict[str, Any]]) -> dict[str, int]:
    unique_boxes = {(row["panel"], row["stage"], row["image_id"], row["box_index"]) for row in records}
    unique_images = {(row["panel"], row["stage"], row["image_id"]) for row in records}
    unique_queries = {(row["panel"], row["stage"], query_id) for row in records for query_id in row["query_circle_ids"]}
    return {"anomaly_boxes": len(unique_boxes), "affected_images": len(unique_images), "affected_query_ids": len(unique_queries)}
