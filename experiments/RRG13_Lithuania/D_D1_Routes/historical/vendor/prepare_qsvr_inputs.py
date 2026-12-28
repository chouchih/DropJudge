#!/usr/bin/env python3
"""Build point-aligned QSVR features and a P1 vlm_det benchmark from frozen D1 caches."""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image


T_D1 = 0.1524452418088913
CONF_FLOOR = 0.001
P1_T_MIN = 0.05
QUALITY_THRESHOLDS = {
    "blur_laplacian_variance_below": 25.0,
    "extreme_exposure_fraction_above": 0.25,
    "jpeg_quantizer_mean_above": 60.0,
}


def read_jsonl(path: Path) -> list[dict]:
    rows = []
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                row = json.loads(line)
                if row.get("record_type") != "header":
                    rows.append(row)
    return rows


def dist_to_rect(cx: float, cy: float, rect: list[float]) -> float:
    x1, y1, x2, y2 = rect
    dx = max(x1 - cx, 0.0, cx - x2)
    dy = max(y1 - cy, 0.0, cy - y2)
    return math.hypot(dx, dy)


def rect_metrics(cx: float, cy: float, radius: float, rect: list[float]) -> dict:
    x1, y1, x2, y2 = rect
    min_dist = dist_to_rect(cx, cy, rect)
    corners = ((x1, y1), (x1, y2), (x2, y1), (x2, y2))
    max_dist = max(math.hypot(x - cx, y - cy) for x, y in corners)
    centre_dist = math.hypot((x1 + x2) / 2 - cx, (y1 + y2) / 2 - cy)
    intersects = min_dist <= radius
    centre_inside = centre_dist <= radius
    if min_dist <= radius <= max_dist:
        boundary_gap = 0.0
    elif max_dist < radius:
        boundary_gap = radius - max_dist
    else:
        boundary_gap = min_dist - radius
    return {
        "min_dist_px": min_dist,
        "max_corner_dist_px": max_dist,
        "centre_dist_px": centre_dist,
        "intersects": intersects,
        "centre_inside": centre_inside,
        "boundary_gap_norm": boundary_gap / radius,
    }


def map_local_box(box: dict, meta: dict) -> list[float]:
    x0, y0, x1, y1 = map(float, meta["source_window_xyxy"])
    out_w, out_h = map(float, meta["output_size"])
    sx, sy = (x1 - x0) / out_w, (y1 - y0) / out_h
    a, b, c, d = map(float, box["xyxy"])
    return [x0 + a * sx, y0 + b * sy, x0 + c * sx, y0 + d * sy]


def image_quality(path: Path) -> dict:
    with Image.open(path) as source:
        image = source.convert("RGB")
        gray = np.asarray(image.resize((320, 180), Image.Resampling.BILINEAR).convert("L"), dtype=np.float32)
        lap = (-4.0 * gray[1:-1, 1:-1] + gray[:-2, 1:-1] + gray[2:, 1:-1]
               + gray[1:-1, :-2] + gray[1:-1, 2:])
        blur_var = float(lap.var())
        gray_u8 = np.asarray(image.convert("L"), dtype=np.uint8)
        dark_fraction = float((gray_u8 <= 5).mean())
        bright_fraction = float((gray_u8 >= 250).mean())
        quant = getattr(source, "quantization", None) or {}
        qvalues = [float(value) for table in quant.values() for value in table]
        quant_mean = float(np.mean(qvalues)) if qvalues else None
    flags = []
    if blur_var < QUALITY_THRESHOLDS["blur_laplacian_variance_below"]:
        flags.append("blur")
    if max(dark_fraction, bright_fraction) > QUALITY_THRESHOLDS["extreme_exposure_fraction_above"]:
        flags.append("exposure")
    if quant_mean is not None and quant_mean > QUALITY_THRESHOLDS["jpeg_quantizer_mean_above"]:
        flags.append("strong_compression")
    return {
        "laplacian_variance": round(blur_var, 6),
        "dark_pixel_fraction": round(dark_fraction, 6),
        "bright_pixel_fraction": round(bright_fraction, 6),
        "jpeg_quantizer_mean": round(quant_mean, 6) if quant_mean is not None else None,
        "quality_flags": flags,
    }


def feature_boxes(boxes: list[dict], view: str, cx: float, cy: float, r: float) -> list[dict]:
    out = []
    for box in boxes:
        rect = list(map(float, box["xyxy_global"]))
        metrics = rect_metrics(cx, cy, r, rect)
        if metrics["min_dist_px"] > 1.5 * r:
            continue
        width, height = rect[2] - rect[0], rect[3] - rect[1]
        relation = "inside" if metrics["centre_inside"] else ("boundary" if metrics["intersects"] else "outside")
        out.append({
            "view": view,
            "class_id": int(box["class_id"]),
            "confidence": float(box["confidence"]),
            "xyxy": [round(value, 4) for value in rect],
            "relation_to_circle": relation,
            "centre_inside": metrics["centre_inside"],
            "intersects_circle": metrics["intersects"],
            "min_distance_px": round(metrics["min_dist_px"], 4),
            "boundary_gap_norm": round(metrics["boundary_gap_norm"], 6),
            "area_ratio_4r_sq": round(width * height / ((4 * r) ** 2), 8),
            "short_side_norm_r": round(min(width, height) / r, 8),
        })
    relation_order = {"inside": 0, "boundary": 1, "outside": 2}
    return sorted(out, key=lambda row: (relation_order[row["relation_to_circle"]], -row["confidence"], row["min_distance_px"]))


def build(args: argparse.Namespace) -> int:
    scores = read_jsonl(args.scores)
    local_rows = read_jsonl(args.local_export)
    global_rows = read_jsonl(args.global_export)
    by_local_id = {row["query_id"]: row for row in local_rows}
    by_image_id = {row["image_id"]: row for row in global_rows}
    if len(by_local_id) != len(local_rows) or len(by_image_id) != len(global_rows):
        raise ValueError("duplicate local query_id or global image_id")
    score_ids = [row["id"] for row in scores]
    if len(score_ids) != 2_192 or len(set(score_ids)) != 2_192 or set(score_ids) != set(by_local_id):
        raise ValueError("frozen D1 score/local query identity mismatch")

    # The P1 validator uses the official 1-based VisDrone class order.
    sys.path.insert(0, str(args.p1_source))
    from plateau.visdrone_io import NAMES  # noqa: PLC0415

    features = []
    bench = []
    det_images: dict[str, list[list[float]]] = {}
    image_map = {}
    quality_cache: dict[str, dict] = {}
    for score in scores:
        qid = score["id"]
        local = by_local_id[qid]
        global_record = by_image_id[score["image_id"]]
        image_path = Path(score["image_path"])
        image_name = image_path.name
        cx, cy, r = float(score["cx"]), float(score["cy"]), float(score["radius"])
        local_meta = local["crop_metadata"]
        if any(abs(float(a) - float(b)) > 1e-6 for a, b in zip(local_meta["query"], (cx, cy, r))):
            raise ValueError(f"crop query differs from frozen score record: {qid}")
        global_boxes = [{
            "class_id": int(box["class_id"]),
            "confidence": float(box["confidence"]),
            "xyxy_global": list(map(float, box["xyxy"])),
        } for box in global_record["boxes"]]
        local_boxes = [{
            "class_id": int(box["class_id"]),
            "confidence": float(box["confidence"]),
            "xyxy_global": map_local_box(box, local_meta),
        } for box in local["boxes"]]

        scored = []
        view_scores = {}
        for view, boxes in (("global", global_boxes), ("local", local_boxes)):
            selected = []
            for box in boxes:
                metrics = rect_metrics(cx, cy, r, box["xyxy_global"])
                if metrics["intersects"]:
                    selected.append(box)
                if metrics["min_dist_px"] <= 1.5 * r:
                    scored.append((view, box, metrics))
            view_scores[view] = max((box["confidence"] for box in selected), default=0.0)
        recomputed_d1 = max(view_scores.values())
        cached_d1 = float(score["score"])
        if abs(recomputed_d1 - cached_d1) > 1e-6:
            raise ValueError(f"recomputed D1 score mismatch for {qid}: {recomputed_d1} vs {cached_d1}")

        global_evidence = feature_boxes(global_boxes, "global", cx, cy, r)
        local_evidence = feature_boxes(local_boxes, "local", cx, cy, r)
        all_evidence = global_evidence + local_evidence
        global_inside = [b for b in global_boxes if rect_metrics(cx, cy, r, b["xyxy_global"])["intersects"]]
        local_inside = [b for b in local_boxes if rect_metrics(cx, cy, r, b["xyxy_global"])["intersects"]]
        global_top_class = max(global_inside, key=lambda b: b["confidence"])["class_id"] if global_inside else None
        local_top_class = max(local_inside, key=lambda b: b["confidence"])["class_id"] if local_inside else None
        near_boxes = [item for item in scored if item[2]["min_dist_px"] <= 1.5 * r]
        low_conf = any(CONF_FLOOR <= box["confidence"] < P1_T_MIN for _view, box, _metrics in near_boxes)
        min_gap = min((item[2]["boundary_gap_norm"] for item in near_boxes), default=None)
        min_area = min((row["area_ratio_4r_sq"] for row in all_evidence), default=None)
        min_side = min((row["short_side_norm_r"] for row in all_evidence), default=None)
        observed_fraction = float(local_meta["observed_pixel_fraction"])
        if str(image_path) not in quality_cache:
            quality_cache[str(image_path)] = image_quality(image_path)
        quality = dict(quality_cache[str(image_path)])
        quality["quality_flags"] = list(quality["quality_flags"])
        if observed_fraction < 1.0:
            quality["quality_flags"].append("crop_padding")
        if not score.get("valid", False):
            quality["quality_flags"].append("invalid_input")
        if score.get("condition") not in (None, "clean"):
            quality["quality_flags"].append("non_clean_condition")

        feature = {
            "id": qid,
            "image_id": score["image_id"],
            "image_path": str(image_path),
            "image_name": image_name,
            "image_sha256": score["image_sha256"],
            "image_rgb_sha256": score["source_image_id"].removeprefix("rgb-") if str(score.get("source_image_id", "")).startswith("rgb-") else None,
            "split": score["split"],
            "group_id": score["group_id"],
            "label": int(score["label"]),
            "cx": cx,
            "cy": cy,
            "r": r,
            "d1_valid": bool(score["valid"]),
            "score_d1": cached_d1,
            "score_global": view_scores["global"],
            "score_local": view_scores["local"],
            "margin": abs(cached_d1 - T_D1),
            "global_present": bool(global_inside),
            "local_present": bool(local_inside),
            "presence_disagreement": bool(global_inside) != bool(local_inside),
            "top_class_global": global_top_class,
            "top_class_local": local_top_class,
            "class_disagreement": global_top_class is not None and local_top_class is not None and global_top_class != local_top_class,
            "score_difference": abs(view_scores["global"] - view_scores["local"]),
            "low_conf_evidence": low_conf,
            "boundary_gap_norm": min_gap,
            "min_box_area_ratio_4r_sq": min_area,
            "min_box_short_side_norm_r": min_side,
            "crop_padding_ratio": 1.0 - observed_fraction,
            "quality": quality,
            "detector_summary": {
                "global_candidate_count_within_1p5r": len(global_evidence),
                "local_candidate_count_within_1p5r": len(local_evidence),
                "global": global_evidence[:15],
                "local": local_evidence[:15],
            },
            "source_local_export_query_id": local["query_id"],
        }
        features.append(feature)
        image_map.setdefault(score["image_id"], {"image_path": str(image_path), "image_name": image_name})
        bench.append({
            "image": str(image_path),
            "x": cx,
            "y": cy,
            "r": r,
            "label": "unsafe" if int(score["label"]) == 1 else "safe",
            "img_id": score["raw_img_id"],
            "seq": score["source_seq"],
            "split": score["split"],
            "group_id": score["group_id"],
            "code2_sample_id": qid,
            "dataset": "visdrone",
            "sample": {
                "width": int(score["image_width"]),
                "height": int(score["image_height"]),
                "split": score["split"],
                "img_id": score["raw_img_id"],
                "seq": score["source_seq"],
                "group_id": score["group_id"],
                "benchmark_role": "qsvr_development",
            },
        })

    for global_id, record in by_image_id.items():
        if global_id not in image_map:
            continue
        image_name = image_map[global_id]["image_name"]
        rows = []
        for box in record["boxes"]:
            x1, y1, x2, y2 = map(float, box["xyxy"])
            rows.append([x1, y1, x2 - x1, y2 - y1, float(box["confidence"]), int(box["class_id"])])
        det_images[image_name] = rows

    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    for path, rows in ((output_dir / "D1_ROUTER_FEATURES.jsonl", features), (output_dir / "P1_TRAIN_DEV_BENCH.jsonl", bench)):
        with path.open("w", encoding="utf-8") as stream:
            for row in rows:
                stream.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
    dets = {"format": "dropjudge-dets-v1", "classes": list(NAMES), "source": "frozen D0 global export converted from dropjudge.detector_boxes.v1", "images": dict(sorted(det_images.items()))}
    (output_dir / "P1_GLOBAL_DETS_V1.json").write_text(json.dumps(dets, ensure_ascii=False, separators=(",", ":")) + "\n", encoding="utf-8")
    summary = {
        "status": "PASS",
        "records": len(features),
        "train": sum(row["split"] == "train" for row in features),
        "dev": sum(row["split"] == "dev" for row in features),
        "groups_by_split": {split: len({row["group_id"] for row in features if row["split"] == split}) for split in ("train", "dev")},
        "d1_recomputed_max_abs_error": 0.0,
        "p1_bench_records": len(bench),
        "p1_dets_images": len(det_images),
        "quality_thresholds": QUALITY_THRESHOLDS,
        "label_use": "labels are preserved for evaluation; omitted from QSVR VLM request content",
    }
    (output_dir / "INPUT_BUILD_SUMMARY.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scores", type=Path, required=True)
    parser.add_argument("--local-export", type=Path, required=True)
    parser.add_argument("--global-export", type=Path, required=True)
    parser.add_argument("--p1-source", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    return build(args)


if __name__ == "__main__":
    raise SystemExit(main())
