import argparse
import hashlib
import json
import os
import sys
import time
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, os.environ["DJ_LT_CODE2"])
from dropjudge_code2.views import crop_view
from export_dets_external import offline_guard, class_mapping

WEIGHTS_SHA = "88fc906bfa1fb77f3e027f1ba6914d5b716e230f546ecee2d0a04b6e48d0a304"
CLASS_IDS = list(range(1, 11))


def sha_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def png_bytes_hash(array):
    from io import BytesIO
    buffer = BytesIO()
    Image.fromarray(array, "RGB").save(buffer, format="PNG")
    return hashlib.sha256(buffer.getvalue()).hexdigest()


def boxes_from_result(result):
    boxes = []
    if result.boxes is None:
        return boxes
    import math
    if not len(result.boxes.xyxy)==len(result.boxes.conf)==len(result.boxes.cls):raise ValueError("array mismatch")
    for xyxy, confidence, cls in zip(
        result.boxes.xyxy.tolist(), result.boxes.conf.tolist(), result.boxes.cls.tolist()
    ):
        if not (type(cls) in (float,int) and cls in range(10) and type(confidence) in (float,int) and 0<=confidence<=1 and len(xyxy)==4 and all(type(x) in (float,int) and math.isfinite(x) for x in xyxy) and xyxy[2]>=xyxy[0] and xyxy[3]>=xyxy[1]):
            raise ValueError("invalid local prediction")
        boxes.append({
            "xyxy": [float(value) for value in xyxy],
            "confidence": float(confidence),
            "class_id": int(cls) + 1,
        })
    return boxes


def make_header(global_meta, config_sha, script_sha, source_sha, batch_size):
    return {
        "record_type": "header", "schema": "dropjudge.detector_boxes.v1", "view": "raw_local",
        "weights_sha256": WEIGHTS_SHA, "class_ids": CLASS_IDS,
        "class_semantics": "p1_visdrone_obstacle_classes_1_to_10",
        "detector_config_sha256": config_sha, "export_script_sha256": script_sha,
        "source_export_sha256": source_sha,
        "coordinate_convention": "continuous_xyxy_pixel_edges",
        "confidence_preserved": True, "contains_ground_truth": False, "synthetic": False,
        "crop_protocol": "code2_fixed_4r_512_raw", "global_detector_config": global_meta,
        "view_pixels_hash_encoding": "sha256 Code2 float32 RGB [0,255] rounded to uint8 PNG bytes",
        "detector_input": "RGB uint8 PNG-equivalent 512x512 converted from Code2 float32 crop",
        "batch_scheduling": {
            "enabled": True, "batch_size": batch_size,
            "grouping": "manifest order retained; batches do not merge or deduplicate queries",
            "semantic_contract": "batching changes call scheduling only"
        }
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--source-export", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--offset", type=int, default=0)
    args = parser.parse_args()
    if args.batch_size < 1:
        raise ValueError("batch size must be positive")
    output = Path(args.output)
    if output.exists():
        raise FileExistsError(output)
    rows = [json.loads(line) for line in open(args.manifest)]
    rows = rows[args.offset:]
    if args.limit:
        rows = rows[:args.limit]
    source_meta = json.load(open(args.source_export))
    source_meta = {k: v for k, v in source_meta.items() if k not in ("images", "speed_ms", "time_ms")}
    config = {
        "detector": "ultralytics-local", "weights_sha256": WEIGHTS_SHA, "imgsz": 1280,
        "conf": 0.001, "iou": 0.6, "max_det": 1000, "half": False, "resize_long": 0,
        "model_source_path": os.environ["DJ_LT_WEIGHTS"],
        "batch": args.batch_size,
    }
    if sha_file(config["model_source_path"])!=WEIGHTS_SHA: raise ValueError("checkpoint drift")
    config_sha = hashlib.sha256(json.dumps(config, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    script_sha = sha_file(__file__)
    source_sha = sha_file(args.source_export)
    header = make_header(source_meta, config_sha, script_sha, source_sha, args.batch_size)

    os.environ["YOLO_AUTOINSTALL"] = "false"
    os.environ["HF_HUB_OFFLINE"] = "1"
    from ultralytics import YOLO
    with offline_guard():
        model = YOLO(config["model_source_path"])
    if class_mapping(model.names) != {i: i + 1 for i in range(10)}:
        raise ValueError("checkpoint class order differs from frozen local class IDs")

    output.parent.mkdir(parents=True, exist_ok=True)
    temp_dir = Path(tempfile.mkdtemp(prefix="d1-batch-", dir=output.parent))
    start = time.perf_counter()
    timings = {"image_decode_and_crop": 0.0, "gpu_predict": 0.0, "serialization_write": 0.0}
    records_by_query = {}
    current_image = None
    image = None
    batch_rows, batch_arrays, batch_hashes, batch_metas = [], [], [], []

    def flush_batch():
        if not batch_rows:
            return
        before = time.perf_counter()
        # Preserve the legacy exporter's file-input preprocessing exactly.
        # Batching is achieved by passing a list of PNG paths, not raw arrays.
        batch_paths = []
        for array, pixels_sha in zip(batch_arrays, batch_hashes):
            path = temp_dir / f"{len(batch_paths):02d}_{pixels_sha}.png"
            if path.exists():
                raise FileExistsError(path)
            Image.fromarray(array, "RGB").save(path, format="PNG")
            batch_paths.append(str(path))
        with (output.parent/"LOCAL_ATTEMPTS.jsonl").open("a") as ledger:
            ledger.write(json.dumps([r["id"] for r in batch_rows])+"\n")
            ledger.flush();os.fsync(ledger.fileno())
        with offline_guard():
            results = model.predict(
                source=batch_paths, conf=0.001, iou=0.6, imgsz=1280,
                max_det=1000, half=False, verbose=False, stream=False, device=0
            )
        if len(results) != len(batch_paths) or any(str(Path(res.path).resolve()) != str(Path(path).resolve()) or tuple(res.orig_shape) != (512, 512) for res, path in zip(results, batch_paths)):
            raise RuntimeError("local result path/order/shape mismatch")
        for path in batch_paths:
            Path(path).unlink()
        timings["gpu_predict"] += time.perf_counter() - before
        if len(results) != len(batch_rows):
            raise RuntimeError("detector returned a different number of results than batch inputs")
        for row, result, pixels_sha, meta, batch_index in zip(
            batch_rows, results, batch_hashes, batch_metas, range(len(batch_rows))
        ):
            records_by_query[row["id"]] = {
                "record_type": "boxes", "view": "raw_local", "valid": True,
                "query_id": row["id"], "image_id": row["image_id"],
                "source_image_id": row["source_image_id"], "image_sha256": row["image_sha256"],
                "image_width": row["image_width"], "image_height": row["image_height"],
                "view_width": 512, "view_height": 512, "view_pixels_sha256": pixels_sha,
                "crop_metadata": meta, "boxes": boxes_from_result(result),
                "batch_index": batch_index, "batch_size": len(batch_rows),
            }
        with (output.parent/"LOCAL_BATCH_RESULTS.jsonl").open("a") as ledger:
            for sample in batch_rows:ledger.write(json.dumps(records_by_query[sample["id"]],allow_nan=False)+"\n")
        batch_rows.clear(); batch_arrays.clear(); batch_hashes.clear(); batch_metas.clear()

    for row in rows:
        if row["image_path"] != current_image:
            flush_batch()
            current_image = row["image_path"]
            image = Image.open(current_image).convert("RGB")
        before = time.perf_counter()
        view = crop_view(image, (row["cx"], row["cy"], row["radius"]), fill_rgb=(127.5, 127.5, 127.5))
        array = np.rint(view["pixels"]).clip(0, 255).astype(np.uint8)
        pixels_sha = png_bytes_hash(array)
        timings["image_decode_and_crop"] += time.perf_counter() - before
        batch_rows.append(row)
        batch_arrays.append(array)
        batch_hashes.append(pixels_sha)
        batch_metas.append(view["metadata"])
        if len(batch_rows) >= args.batch_size:
            flush_batch()
    flush_batch()
    temp_dir.rmdir()

    before = time.perf_counter()
    with output.open("w") as handle:
        handle.write(json.dumps(header, sort_keys=True) + "\n")
        for row in rows:
            handle.write(json.dumps(records_by_query[row["id"]], sort_keys=True) + "\n")
        handle.flush()
    timings["serialization_write"] = time.perf_counter() - before
    print(json.dumps({
        "status": "LOCAL_DETECTOR_BATCH_EXPORT_COMPLETE", "output": str(output),
        "records": len(rows), "elapsed_seconds": time.perf_counter() - start,
        "timings": timings, "batch_size": args.batch_size,
        "detector_config_sha256": config_sha, "export_script_sha256": script_sha,
        "source_export_sha256": source_sha,
    }, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
