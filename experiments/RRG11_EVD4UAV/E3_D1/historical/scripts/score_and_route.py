#!/usr/bin/env python3
"""Recompute frozen D1 scores/features and freeze label-blind per-panel Router IDs."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path
from typing import Any

from experiment_core import fixed_router_cap
from invalid_box_policy import POLICY_ID, anomaly_counts, audit_record, classify_xyxy


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n")


def append_jsonl(path: Path, row: dict[str, Any]) -> None:
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(row, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n")


def local_xywh(raw_xyxy: list[Any]) -> list[Any]:
    try:
        x1, y1, x2, y2 = map(float, raw_xyxy)
        return [x1, y1, x2 - x1, y2 - y1]
    except (TypeError, ValueError, OverflowError):
        return [None, None, None, None]


def valid_local_confidence(value: Any) -> bool:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    numeric = float(value)
    return math.isfinite(numeric) and 0.0 <= numeric <= 1.0


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def run(panel: str, queries_path: Path, global_path: Path, local_path: Path,
        frozen_router_path: Path, global_anomalies_path: Path,
        code2_source: Path, output_root: Path) -> dict[str, Any]:
    sys.path.insert(0, str(output_root / "vendor"))
    from prepare_qsvr_inputs import feature_boxes, image_quality, map_local_box, rect_metrics  # noqa: PLC0415
    from qsvr_v2_router import error_score, routed_ids  # noqa: PLC0415

    queries = read_jsonl(queries_path)
    local_records = [row for row in read_jsonl(local_path) if row.get("record_type") != "header"]
    global_doc = json.loads(global_path.read_text(encoding="utf-8"))
    global_images = global_doc.get("images")
    if not isinstance(global_images, dict):
        raise ValueError("global detector export must be dropjudge-dets-v1")
    global_anomaly_rows = read_jsonl(global_anomalies_path)
    if any(row.get("panel") != panel for row in global_anomaly_rows):
        raise ValueError(f"{panel} global anomaly ledger contains another panel")
    global_anomaly_ids = {query_id for row in global_anomaly_rows for query_id in row.get("query_circle_ids", [])}
    query_ids_by_image: dict[str, set[str]] = {}
    for query in queries:
        query_ids_by_image.setdefault(query["image_id"], set()).add(query["id"])
    for anomaly in global_anomaly_rows:
        affected = set(anomaly.get("query_circle_ids", []))
        if not anomaly.get("zero_area_box_count", 0) or affected != query_ids_by_image.get(anomaly.get("image_id"), set()):
            raise ValueError(f"{panel} global anomaly does not cover exactly all frozen circles for its image")
    if global_anomaly_ids - {row["id"] for row in queries}:
        raise ValueError(f"{panel} global anomaly ledger contains an unknown query ID")
    by_local = {row["query_id"]: row for row in local_records}
    if len(by_local) != len(local_records) or set(by_local) != {row["id"] for row in queries}:
        raise ValueError(f"{panel} local exporter IDs differ from frozen queries")
    image_names = {row["image_name"] for row in queries}
    if set(global_images) != image_names:
        missing = sorted(image_names - set(global_images))[:5]
        extra = sorted(set(global_images) - image_names)[:5]
        raise ValueError(f"{panel} global image coverage mismatch; missing={missing}, extra={extra}")

    global_by_id = {row["image_id"]: row for row in queries}
    features, scores = [], []
    quality_cache: dict[str, dict[str, Any]] = {}
    output = output_root / "results" / panel
    output.mkdir(parents=True, exist_ok=True)
    local_zero_path = output / "D1_LOCAL_ZERO_AREA_AUDIT.jsonl"
    local_unsupported_path = output / "D1_LOCAL_UNSUPPORTED_AUDIT.jsonl"
    local_zero_path.write_text("", encoding="utf-8")
    local_unsupported_path.write_text("", encoding="utf-8")
    local_anomaly_ids: set[str] = set()
    for query in queries:
        qid = query["id"]
        local = by_local[qid]
        image_name = query["image_name"]
        if (
            local.get("valid") is not True
            or local.get("image_id") != query["image_id"]
            or local.get("source_image_id") != query["source_image_id"]
            or local.get("image_sha256") != query["image_sha256"]
        ):
            valid = False
        else:
            valid = True
        global_boxes = []
        for raw in global_images[image_name]:
            x, y, w, h, confidence, class_id = map(float, raw)
            global_boxes.append({
                "class_id": int(class_id), "confidence": confidence,
                "xyxy_global": [x, y, x + w, y + h],
            })
        local_meta = local["crop_metadata"]
        if local_meta.get("query") != [query["cx"], query["cy"], query["radius"]]:
            if any(abs(float(a) - float(b)) > 1e-6 for a, b in zip(local_meta.get("query", []), (query["cx"], query["cy"], query["radius"]))):
                raise ValueError(f"{panel} crop geometry changed: {qid}")
        local_boxes = []
        for box_index, box in enumerate(local.get("boxes", [])):
            raw_xyxy = list(box.get("xyxy", []))
            raw_xywh = local_xywh(raw_xyxy)
            try:
                state, reason, _raw_top_left_xywh = classify_xyxy(raw_xyxy)
                raw_class_id = box["class_id"]
                raw_confidence = box["confidence"]
                if isinstance(raw_class_id, bool) or not isinstance(raw_class_id, int) or not 1 <= raw_class_id <= 10:
                    raise ValueError("unsupported local class id")
                if isinstance(raw_confidence, bool) or not isinstance(raw_confidence, (int, float)):
                    raise ValueError("unsupported local confidence type")
                class_id = raw_class_id
                confidence = float(raw_confidence)
                if not valid_local_confidence(raw_confidence):
                    raise ValueError("unsupported local class/confidence anomaly")
                transformed_xyxy = map_local_box(box, local_meta)
                if any(not math.isfinite(float(value)) for value in transformed_xyxy):
                    raise ValueError("non-finite transformed local coordinates")
                transformed_width = float(transformed_xyxy[2]) - float(transformed_xyxy[0])
                transformed_height = float(transformed_xyxy[3]) - float(transformed_xyxy[1])
                if transformed_width < 0 or transformed_height < 0:
                    raise ValueError("negative transformed local extent")
                if (transformed_width == 0) != (float(raw_xywh[2]) == 0) or (transformed_height == 0) != (float(raw_xywh[3]) == 0):
                    raise ValueError("local zero-area extent changed under frozen affine mapping")
            except (ValueError, TypeError, KeyError, OverflowError) as exc:
                try:
                    transformed = map_local_box(box, local_meta)
                    transformed_xywh = [transformed[0], transformed[1],
                                        transformed[2] - transformed[0], transformed[3] - transformed[1]]
                except Exception:
                    transformed = transformed_xywh = None
                record = audit_record(
                    panel=panel, stage="D1_LOCAL", image_id=query["image_id"],
                    sequence_id=query["source_sequence_id"], group_id=query["source_group_id"],
                    query_circle_ids=[qid], box_index=box_index, raw_xyxy=raw_xyxy,
                    raw_xywh=raw_xywh, transformed_xyxy=transformed,
                    transformed_xywh=transformed_xywh, class_id=box.get("class_id"),
                    model_class_id=box.get("class_id"), confidence=box.get("confidence"),
                    classification="unsupported", reason=str(exc),
                    raw_xywh_format="derived_top_left_xywh_from_raw_xyxy",
                )
                record.update({"image_name": query["image_name"], "image_sha256": query["image_sha256"],
                               "image_rgb_sha256": query["image_rgb_sha256"], "crop_metadata": local_meta})
                append_jsonl(local_unsupported_path, record)
                raise ValueError(f"{panel} unauthorized local box anomaly at {qid}: {exc}") from exc
            if state == "zero_area":
                transformed_xywh = [transformed_xyxy[0], transformed_xyxy[1],
                                    transformed_xyxy[2] - transformed_xyxy[0],
                                    transformed_xyxy[3] - transformed_xyxy[1]]
                record = audit_record(
                    panel=panel, stage="D1_LOCAL", image_id=query["image_id"],
                    sequence_id=query["source_sequence_id"], group_id=query["source_group_id"],
                    query_circle_ids=[qid], box_index=box_index, raw_xyxy=raw_xyxy,
                    raw_xywh=raw_xywh, transformed_xyxy=transformed_xyxy,
                    transformed_xywh=transformed_xywh, class_id=class_id,
                    model_class_id=class_id, confidence=confidence,
                    classification=state, reason=reason,
                    raw_xywh_format="derived_top_left_xywh_from_raw_xyxy",
                )
                record.update({"image_name": query["image_name"], "image_sha256": query["image_sha256"],
                               "image_rgb_sha256": query["image_rgb_sha256"], "crop_metadata": local_meta})
                append_jsonl(local_zero_path, record)
                local_anomaly_ids.add(qid)
                continue
            local_boxes.append({
                "class_id": class_id, "confidence": confidence,
                "xyxy_global": transformed_xyxy,
            })

        global_anomaly = qid in global_anomaly_ids
        local_anomaly = qid in local_anomaly_ids

        score_by_view: dict[str, float] = {}
        candidate_boxes = []
        for view, boxes in (("global", global_boxes), ("local", local_boxes)):
            inside = []
            for box in boxes:
                geom = rect_metrics(query["cx"], query["cy"], query["radius"], box["xyxy_global"])
                if geom["intersects"]:
                    inside.append(box)
                if geom["min_dist_px"] <= 1.5 * query["radius"]:
                    candidate_boxes.append((view, box, geom))
            score_by_view[view] = max((box["confidence"] for box in inside), default=0.0)
        score = max(score_by_view.values()) if valid else None
        if valid:
            local_score = max((box["confidence"] for _view, box, geom in candidate_boxes
                               if _view == "local" and geom["intersects"]), default=0.0)
            global_score = max((box["confidence"] for _view, box, geom in candidate_boxes
                                if _view == "global" and geom["intersects"]), default=0.0)
            d1_valid = not (global_anomaly or local_anomaly)
        else:
            local_score = global_score = None
            d1_valid = False
        candidate_evidence = []
        for view, box, geom in candidate_boxes:
            rect = box["xyxy_global"]
            width, height = rect[2] - rect[0], rect[3] - rect[1]
            candidate_evidence.append({
                "view": view, "class_id": box["class_id"], "confidence": box["confidence"],
                "xyxy_global": rect, "min_distance_px": geom["min_dist_px"],
                "boundary_gap_norm": geom["boundary_gap_norm"],
                "intersects_circle": geom["intersects"],
                "area_ratio_4r_sq": width * height / ((4 * query["radius"]) ** 2),
            })
        low_conf = any(0.001 <= box["confidence"] < 0.05 for _view, box, _geom in candidate_boxes)
        min_gap = min((geom["boundary_gap_norm"] for _view, _box, geom in candidate_boxes), default=None)
        min_area = min((item["area_ratio_4r_sq"] for item in candidate_evidence), default=None)
        global_inside = [box for box in global_boxes if rect_metrics(query["cx"], query["cy"], query["radius"], box["xyxy_global"])["intersects"]]
        local_inside = [box for box in local_boxes if rect_metrics(query["cx"], query["cy"], query["radius"], box["xyxy_global"])["intersects"]]
        top_global = max(global_inside, key=lambda item: item["confidence"])["class_id"] if global_inside else None
        top_local = max(local_inside, key=lambda item: item["confidence"])["class_id"] if local_inside else None
        observed_fraction = float(local_meta["observed_pixel_fraction"])
        if query["image_path"] not in quality_cache:
            quality_cache[query["image_path"]] = image_quality(Path(query["image_path"]))
        quality = dict(quality_cache[query["image_path"]])
        quality["quality_flags"] = list(quality.get("quality_flags", []))
        if observed_fraction < 1.0:
            quality["quality_flags"].append("crop_padding")

        feature = {
            **{key: query[key] for key in ("id", "panel", "image_id", "image_path", "image_name", "image_sha256", "image_rgb_sha256", "source_group_id", "source_sequence_id", "split", "cx", "cy", "radius")},
            "d1_valid": d1_valid,
            "d1_score_valid": valid,
            "score_d1": score,
            "global_anomaly": global_anomaly,
            "local_anomaly": local_anomaly,
            "score_global": global_score,
            "score_local": local_score,
            "margin": abs(float(score) - 0.1524452418088913) if score is not None else None,
            "global_present": bool(global_inside),
            "local_present": bool(local_inside),
            "presence_disagreement": bool(global_inside) != bool(local_inside),
            "top_class_global": top_global,
            "top_class_local": top_local,
            "class_disagreement": top_global is not None and top_local is not None and top_global != top_local,
            "score_difference": abs(float(global_score or 0.0) - float(local_score or 0.0)),
            "low_conf_evidence": low_conf,
            "boundary_gap_norm": min_gap,
            "min_box_area_ratio_4r_sq": min_area,
            "crop_padding_ratio": 1.0 - observed_fraction,
            "quality": quality,
            "detector_summary": {"candidate_boxes_within_1p5r": candidate_evidence},
            "invalid_reason": (
                "global_zero_area_box" if global_anomaly else
                "local_zero_area_box" if local_anomaly else
                (None if valid else (local.get("invalid_reason") or "invalid_or_unaligned_local_export"))
            ),
        }
        features.append(feature)
        scores.append({
            "record_type": "d1_prediction", "id": qid, "panel": panel,
            "image_id": query["image_id"], "image_name": image_name,
            "image_sha256": query["image_sha256"], "image_rgb_sha256": query["image_rgb_sha256"],
            "source_group_id": query["source_group_id"], "source_sequence_id": query["source_sequence_id"],
            "frame_id": query["frame_id"], "row": query["row"], "col": query["col"],
            "cx": query["cx"], "cy": query["cy"], "radius": query["radius"],
            "d1_valid": d1_valid, "score_d1": score,
            "d1_score_valid": valid,
            "d1_base_action": "PASS" if d1_valid and score is not None and score <= 0.1524452418088913 else "NONPASS",
            "action": "CONFIRM" if (global_anomaly or local_anomaly) else (
                "PASS" if d1_valid and score is not None and score <= 0.1524452418088913 else "NONPASS"
            ),
            "global_anomaly": global_anomaly,
            "local_anomaly": local_anomaly,
            "forced_confirm_reason": "global_zero_area_box" if global_anomaly else ("local_zero_area_box" if local_anomaly else None),
            "invalid_reason": feature["invalid_reason"],
        })

    if len(scores) != 9600 or len({row["id"] for row in scores}) != 9600:
        raise ValueError(f"{panel} D1 scoring did not cover all 9,600 frozen circles")
    router = json.loads(frozen_router_path.read_text(encoding="utf-8"))
    if router.get("status") != "TRAIN_GATE_PASSED_ROUTER_FROZEN":
        raise ValueError("frozen Router status is not accepted")
    candidate = router["selected_candidate"]
    cap = fixed_router_cap(len(features))
    selected = routed_ids(features, candidate["params"], candidate["weights"], cap_count=cap)
    selection_rows = []
    for feature in features:
        score_value, triggers = error_score(feature, candidate["params"], candidate["weights"])
        selection_rows.append({
            "id": feature["id"], "panel": panel,
            "d1_action": "PASS" if feature["d1_valid"] and feature["score_d1"] <= 0.1524452418088913 else "NONPASS",
            "router_selected": feature["id"] in selected,
            "router_error_score": score_value,
            "router_triggers": triggers,
            "global_anomaly": feature["global_anomaly"],
            "local_anomaly": feature["local_anomaly"],
        })
    if len(selected) > 960 or any(row["router_selected"] and row["d1_action"] != "PASS" for row in selection_rows):
        raise ValueError("Router selection violates frozen panel cap or D1-PASS eligibility")

    write_jsonl(output / "D1_FEATURES.jsonl", features)
    write_jsonl(output / "C0_D1_PREDICTIONS.jsonl", scores)
    write_jsonl(output / "ROUTER_SELECTION.jsonl", selection_rows)
    selected_path = output / "C2_SELECTED_IDS.txt"
    selected_path.write_text("".join(identity + "\n" for identity in sorted(selected)), encoding="utf-8")
    freeze = {
        "panel": panel, "status": "D1_AND_ROUTER_INPUTS_FROZEN",
        "queries": len(features), "selected_ids": len(selected), "review_cap": cap,
        "router_candidate_id": candidate["candidate_id"], "router_sha256": sha(frozen_router_path),
        "d1_features_sha256": sha(output / "D1_FEATURES.jsonl"),
        "d1_predictions_sha256": sha(output / "C0_D1_PREDICTIONS.jsonl"),
        "router_selection_sha256": sha(output / "ROUTER_SELECTION.jsonl"),
        "selected_ids_sha256": sha(selected_path),
        "contains_ground_truth": False,
    }
    (output / "ROUTER_FREEZE.json").write_text(json.dumps(freeze, indent=2) + "\n", encoding="utf-8")
    local_zero_records = read_jsonl(local_zero_path)
    global_counts = {
        "anomaly_boxes": sum(int(row.get("zero_area_box_count", 0)) for row in global_anomaly_rows),
        "affected_images": len({row["image_id"] for row in global_anomaly_rows}),
        "affected_query_ids": len({qid for row in global_anomaly_rows for qid in row["query_circle_ids"]}),
    }
    local_counts = anomaly_counts(local_zero_records)
    write_jsonl(output / "D1_ANOMALY_AUDIT_INDEX.jsonl", [
        {"stage": "D1_GLOBAL", **global_counts},
        {"stage": "D1_LOCAL", **local_counts},
    ])
    (output / "D1_ANOMALY_SUMMARY.json").write_text(json.dumps({
        "policy_id": POLICY_ID,
        "panel": panel,
        "global": global_counts,
        "local": local_counts,
        "global_anomaly_query_ids": sorted(global_anomaly_ids),
        "local_anomaly_query_ids": sorted(local_anomaly_ids),
        "unsupported_local_count": 0,
    }, indent=2) + "\n", encoding="utf-8")
    return freeze


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--panel", choices=("EVD4UAV_SUPPLEMENTARY",), required=True)
    parser.add_argument("--queries", type=Path, required=True)
    parser.add_argument("--global-export", type=Path, required=True)
    parser.add_argument("--local-export", type=Path, required=True)
    parser.add_argument("--global-anomaly-images", type=Path, required=True)
    parser.add_argument("--frozen-router", type=Path, required=True)
    parser.add_argument("--code2-source", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    args = parser.parse_args()
    result = run(args.panel, args.queries, args.global_export, args.local_export,
                 args.frozen_router, args.global_anomaly_images, args.code2_source, args.output_root)
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
