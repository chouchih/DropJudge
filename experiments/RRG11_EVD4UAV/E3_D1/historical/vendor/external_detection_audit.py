"""H/V-specific, append-only global detector anomaly audit for policy V1."""

from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
from typing import Any

from invalid_box_policy import UnsupportedDetectionBox, audit_record, classify_xywh


DATASETS = ("EVD4UAV_SUPPLEMENTARY",)
POLICY_ID = "EVD4UAV_SUPPLEMENTARY_ZERO_AREA_BOX_POLICY_V1"
RULE = "finite_coordinates; nonnegative_width_height; isolate_only_if_either_extent_is_zero"
PANEL_BY_DATASET = {"EVD4UAV_SUPPLEMENTARY": "EVD4UAV_SUPPLEMENTARY"}


def sha_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def json_safe(value: Any) -> Any:
    if isinstance(value, bool) or value is None or isinstance(value, (str, int)):
        return value
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return str(value)
    if math.isnan(numeric):
        return "NaN"
    if math.isinf(numeric):
        return "Infinity" if numeric > 0 else "-Infinity"
    return numeric


class ExternalDetectionAudit:
    def __init__(self, directory: str | Path, dataset: str, *, synthetic: bool):
        if dataset not in DATASETS:
            raise ValueError(f"EVD4UAV_SUPPLEMENTARY_ZERO_AREA_BOX_POLICY_V1 does not cover dataset {dataset}")
        if synthetic:
            raise ValueError("synthetic detector results are forbidden for external evaluation")
        context_path = os.environ.get("QSVR_AUDIT_CONTEXT_PATH")
        if not context_path:
            raise ValueError("QSVR_AUDIT_CONTEXT_PATH is required for complete anomaly provenance")
        context = json.loads(Path(context_path).read_text(encoding="utf-8"))
        if context.get("policy_id") != POLICY_ID:
            raise ValueError("global audit context is not bound to the approved policy")
        self.context = context.get("images") or {}
        self.directory = Path(directory).absolute()
        self.dataset = dataset
        self.panel = PANEL_BY_DATASET[dataset]
        self.policy_id = POLICY_ID
        self.rule = RULE
        self.images: dict[str, dict[str, Any]] = {}
        self.zero_area_records: list[dict[str, Any]] = []
        self.unsupported_count = 0
        self.valid_box_count = 0
        self.raw_box_count = 0
        self.completed = False
        self._zero_stream = None
        self._unsupported_stream = None

    def _status(self, state: str, error: str | None = None) -> None:
        data = {
            "status": state,
            "policy_id": POLICY_ID,
            "authorization": "EVD4UAV_SUPPLEMENTARY_ZERO_AREA_BOX_POLICY_V1",
            "dataset": self.dataset,
            "panel": self.panel,
            "raw_boxes_seen": self.raw_box_count,
            "isolated_zero_area_boxes_seen": len(self.zero_area_records),
            "unsupported_anomalies_seen": self.unsupported_count,
        }
        if error:
            data["error"] = error
        partial = self.directory / "status.json.partial"
        partial.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        os.replace(partial, self.directory / "status.json")

    def __enter__(self):
        if self.directory.exists() or self.directory.is_symlink():
            raise FileExistsError(f"refusing to overwrite anomaly audit: {self.directory}")
        self.directory.mkdir(parents=True, exist_ok=False)
        self._zero_stream = (self.directory / "zero_area_boxes.jsonl").open("x", encoding="utf-8")
        self._unsupported_stream = (self.directory / "unsupported_boxes.jsonl").open("x", encoding="utf-8")
        self._status("RUNNING")
        return self

    def start_image(self, image_name: str, original_size: tuple[int, int], inference_size: tuple[int, int]) -> None:
        if image_name in self.images:
            raise ValueError(f"duplicate global image in audit: {image_name}")
        context = self.context.get(image_name)
        if not context or context.get("panel") != self.panel:
            raise ValueError(f"global image is absent from the frozen {self.panel} audit context: {image_name}")
        if [int(original_size[0]), int(original_size[1])] != [int(context["width"]), int(context["height"])]:
            raise ValueError(f"global image dimensions differ from frozen context: {image_name}")
        if int(inference_size[0]) <= 0 or int(inference_size[1]) <= 0:
            raise ValueError(f"invalid detector inference image dimensions: {image_name}")
        circle_ids = list(context["query_circle_ids"])
        if len(circle_ids) != 24 or len(set(circle_ids)) != 24:
            raise ValueError(f"global anomaly context must bind all 24 unique frozen circles: {image_name}")
        self.images[image_name] = {
            "panel": self.panel,
            "image_id": context["sample_id"],
            "sequence_id": context["source_sequence_id"],
            "group_id": context["source_group_id"],
            "frame_id": int(context["frame_id"]),
            "image_sha256": context["image_sha256"],
            "rgb_sha256": context["rgb_sha256"],
            "query_circle_ids": circle_ids,
            "original_size": [int(original_size[0]), int(original_size[1])],
            "inference_size": [int(inference_size[0]), int(inference_size[1])],
            "raw_boxes": 0,
            "valid_boxes": 0,
            "zero_area_boxes": 0,
        }

    def _converted(self, xywh: list[Any], image_name: str) -> tuple[list[float] | None, list[float] | None]:
        try:
            values = [float(value) for value in xywh]
        except (TypeError, ValueError, OverflowError):
            return None, None
        if len(values) != 4 or not all(math.isfinite(value) for value in values):
            return None, None
        image = self.images[image_name]
        original_w, original_h = image["original_size"]
        inference_w, inference_h = image["inference_size"]
        cx, cy, width, height = values
        x = (cx - width / 2) / inference_w * original_w
        y = (cy - height / 2) / inference_h * original_h
        w = width / inference_w * original_w
        h = height / inference_h * original_h
        return [x, y, w, h], [x, y, x + w, y + h]

    def _record(self, image_name: str, index: int, xyxy: list[Any], xywh: list[Any], score: Any,
                model_class: Any, export_class: Any, classification: str, reason: str | None) -> dict[str, Any]:
        context = self.images[image_name]
        converted_xywh, converted_xyxy = self._converted(xywh, image_name)
        row = audit_record(
            panel=self.panel,
            stage="D1_GLOBAL",
            image_id=context["image_id"],
            sequence_id=context["sequence_id"],
            group_id=context["group_id"],
            query_circle_ids=context["query_circle_ids"],
            box_index=index,
            raw_xyxy=xyxy,
            raw_xywh=xywh,
            transformed_xyxy=converted_xyxy,
            transformed_xywh=converted_xywh,
            class_id=export_class,
            model_class_id=model_class,
            confidence=score,
            classification=classification,
            reason=reason,
            raw_xywh_format="native_ultralytics_center_xywh",
        )
        row.update({
            "image_name": image_name,
            "image_sha256": context["image_sha256"],
            "image_rgb_sha256": context["rgb_sha256"],
            "original_size": context["original_size"],
            "inference_size": context["inference_size"],
            "coordinate_convention_raw": "xyxy=continuous_corners; xywh=ultralytics_center_size; inference_pixels",
            "coordinate_convention_transformed": "xyxy=continuous_corners; xywh=top_left_size; original_image_pixels",
        })
        return row

    @staticmethod
    def _finite_vector(values: list[Any], expected: int) -> bool:
        if not isinstance(values, (list, tuple)) or len(values) != expected:
            return False
        try:
            return all(not isinstance(value, bool) and math.isfinite(float(value)) for value in values)
        except (TypeError, ValueError, OverflowError):
            return False

    def _write_unsupported(self, image_name: str, index: int, xyxy: list[Any], xywh: list[Any],
                           score: Any, model_class: Any, export_class: Any, reason: str) -> None:
        row = self._record(image_name, index, xyxy, xywh, score, model_class, export_class, "unsupported", reason)
        self._unsupported_stream.write(json.dumps(row, ensure_ascii=False, sort_keys=True, allow_nan=False) + "\n")
        self._unsupported_stream.flush()
        self.unsupported_count += 1
        raise UnsupportedDetectionBox(reason, row)

    def record_unsupported(self, image_name: str, index: int, xyxy: list[Any], xywh: list[Any],
                           score: Any, model_class: Any, export_class: Any, reason: str) -> None:
        self.raw_box_count += 1
        self.images[image_name]["raw_boxes"] += 1
        self._write_unsupported(image_name, index, xyxy, xywh, score, model_class, export_class, reason)

    def record(self, image_name: str, index: int, xyxy: list[Any], xywh: list[Any], score: Any,
               category: Any, export_category: Any) -> bool:
        if image_name not in self.images:
            raise ValueError(f"global image was not started in audit: {image_name}")
        self.raw_box_count += 1
        self.images[image_name]["raw_boxes"] += 1
        if not self._finite_vector(xyxy, 4) or not self._finite_vector(xywh, 4):
            return self._write_unsupported(image_name, index, xyxy, xywh, score, category, export_category,
                                           "non_finite_or_malformed_box_coordinates")
        try:
            if isinstance(score, bool) or not math.isfinite(float(score)) or not 0 <= float(score) <= 1:
                return self._write_unsupported(image_name, index, xyxy, xywh, score, category, export_category,
                                               "non_finite_or_out_of_range_confidence")
            if isinstance(category, bool) or not math.isfinite(float(category)) or int(category) != float(category) or int(category) not in range(10):
                return self._write_unsupported(image_name, index, xyxy, xywh, score, category, export_category,
                                               "unsupported_model_class_id")
            if int(export_category) != int(category) + 1:
                return self._write_unsupported(image_name, index, xyxy, xywh, score, category, export_category,
                                               "class_mapping_mismatch")
            x1, y1, x2, y2 = map(float, xyxy)
            width_xyxy, height_xyxy = x2 - x1, y2 - y1
            if width_xyxy < 0 or height_xyxy < 0:
                return self._write_unsupported(image_name, index, xyxy, xywh, score, category, export_category,
                                               "negative_xyxy_extent")
            state, reason = classify_xywh(xywh)
            if (width_xyxy == 0) != (float(xywh[2]) == 0) or (height_xyxy == 0) != (float(xywh[3]) == 0):
                return self._write_unsupported(image_name, index, xyxy, xywh, score, category, export_category,
                                               "xyxy_xywh_zero_extent_mismatch")
            if abs(width_xyxy - float(xywh[2])) > 1e-3 or abs(height_xyxy - float(xywh[3])) > 1e-3:
                return self._write_unsupported(image_name, index, xyxy, xywh, score, category, export_category,
                                               "xyxy_xywh_representation_mismatch")
        except UnsupportedDetectionBox:
            raise
        except (ValueError, TypeError, OverflowError) as exc:
            return self._write_unsupported(image_name, index, xyxy, xywh, score, category, export_category,
                                           str(exc))
        if state == "zero_area":
            row = self._record(image_name, index, xyxy, xywh, score, category, export_category, state, reason)
            self._zero_stream.write(json.dumps(row, ensure_ascii=False, sort_keys=True, allow_nan=False) + "\n")
            self._zero_stream.flush()
            self.zero_area_records.append(row)
            self.images[image_name]["zero_area_boxes"] += 1
            return False
        self.valid_box_count += 1
        self.images[image_name]["valid_boxes"] += 1
        return True

    def finish(self, output: str | Path, images: dict[str, list[list[Any]]], weights_sha256: str) -> None:
        exported = sum(len(boxes) for boxes in images.values())
        if set(images) != set(self.images):
            raise ValueError("global audit/export image maps differ")
        if self.raw_box_count != self.valid_box_count + len(self.zero_area_records):
            raise ValueError("global anomaly counts do not reconcile")
        if self.valid_box_count != exported:
            raise ValueError("filtered global boxes do not reconcile with detector export")
        affected = {}
        for row in self.zero_area_records:
            key = row["image_name"]
            affected.setdefault(key, {"panel": row["panel"], "image_id": row["image_id"],
                                      "sequence_id": row["sequence_id"], "group_id": row["group_id"],
                                      "query_circle_ids": set(), "zero_area_box_count": 0,
                                      "reasons": set()})
            affected[key]["query_circle_ids"].update(row["query_circle_ids"])
            affected[key]["zero_area_box_count"] += 1
            affected[key]["reasons"].add(row["reason"])
        anomaly_rows = []
        for image_name, details in sorted(affected.items()):
            anomaly_rows.append({**details, "image_name": image_name,
                                 "query_circle_ids": sorted(details["query_circle_ids"]),
                                 "reasons": sorted(details["reasons"])})
        anomaly_path = self.directory / "global_anomaly_images.jsonl"
        with anomaly_path.open("x", encoding="utf-8") as stream:
            for row in anomaly_rows:
                stream.write(json.dumps(row, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n")
        self._zero_stream.flush(); os.fsync(self._zero_stream.fileno()); self._zero_stream.close()
        self._unsupported_stream.flush(); os.fsync(self._unsupported_stream.fileno()); self._unsupported_stream.close()
        report = {
            "status": "PASS",
            "policy_id": POLICY_ID,
            "authorization": "EVD4UAV_SUPPLEMENTARY_ZERO_AREA_BOX_POLICY_V1",
            "panel": self.panel,
            "dataset": self.dataset,
            "stage": "D1_GLOBAL",
            "weights_sha256": weights_sha256,
            "images": len(images),
            "raw_boxes": self.raw_box_count,
            "valid_boxes_exported": self.valid_box_count,
            "isolated_zero_area_boxes": len(self.zero_area_records),
            "unsupported_anomalies": self.unsupported_count,
            "affected_images": len(anomaly_rows),
            "affected_circle_ids": len({query_id for row in anomaly_rows for query_id in row["query_circle_ids"]}),
            "per_image": self.images,
            "anomaly_files": {
                "zero_area_boxes": {"path": str(self.directory / "zero_area_boxes.jsonl"), "sha256": sha_file(self.directory / "zero_area_boxes.jsonl")},
                "unsupported_boxes": {"path": str(self.directory / "unsupported_boxes.jsonl"), "sha256": sha_file(self.directory / "unsupported_boxes.jsonl")},
                "global_anomaly_images": {"path": str(anomaly_path), "sha256": sha_file(anomaly_path)},
                "filtered_global_export": {"path": str(Path(output).resolve()), "sha256": sha_file(Path(output))},
            },
        }
        audit_path = self.directory / "audit.json"
        audit_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        audit_files = [self.directory / "zero_area_boxes.jsonl", self.directory / "unsupported_boxes.jsonl",
                       anomaly_path, audit_path, Path(output)]
        with (self.directory / "SHA256SUMS").open("x", encoding="utf-8") as stream:
            for path in sorted(audit_files, key=lambda item: item.name):
                stream.write(f"{sha_file(path)}  {path.name}\n")
        self._status("PASS")
        self.completed = True

    def _status(self, value: str, error: str | None = None) -> None:
        status = {"status": value, "policy_id": POLICY_ID, "authorization": POLICY_ID,
                  "dataset": self.dataset, "panel": self.panel}
        if error:
            status["error"] = error
        (self.directory / "status.json").write_text(json.dumps(status, indent=2) + "\n", encoding="utf-8")

    def __exit__(self, kind, error, trace):
        if self._zero_stream and not self._zero_stream.closed:
            self._zero_stream.close()
        if self._unsupported_stream and not self._unsupported_stream.closed:
            self._unsupported_stream.close()
        if not self.completed:
            self._status("FAILED", str(error) if error else "global export did not complete")
        return False
