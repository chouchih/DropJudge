"""Label-blind input and frozen decision helpers for the external confirmation run."""

from __future__ import annotations

import hashlib
import json
import math
from collections import Counter
from typing import Any

import numpy as np


GRID_COLS = 6
GRID_ROWS = 4
ROUTER_BUDGET = 0.10
D1_THRESHOLD = 0.1524452418088913


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_json(value: Any) -> str:
    return sha256_bytes(json.dumps(value, sort_keys=True, separators=(",", ":")).encode())


def normalize_sample(row: dict[str, Any], panel: str, image_path: str) -> dict[str, Any]:
    """Copy only frozen identity/geometry metadata; never propagate annotation fields."""
    sample_id = row["sample_id"]
    sequence_id = row["source_sequence_id"]
    width, height = int(row["width"]), int(row["height"])
    if width <= 0 or height <= 0:
        raise ValueError(f"invalid dimensions: {sample_id}")
    allowed = {
        "panel": panel,
        "sample_id": sample_id,
        "source_sequence_id": sequence_id,
        "source_group_id": row["source_group_id"],
        "frame_id": int(row["frame_id"]),
        "timestamp_seconds": float(row["timestamp_seconds"]),
        "width": width,
        "height": height,
        "image_path": image_path,
        "image_name": image_path.rsplit("/", 1)[-1],
        "image_sha256": row["image_file_sha256"],
        "rgb_sha256": row["rgb_sha256"],
        "split": "external_test",
    }
    if any(k.lower() in {"label", "gt", "positive", "negative", "unresolved", "annotation"} for k in allowed):
        raise AssertionError("ground-truth field entered inference identity")
    return allowed


def build_queries(frame_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Create all 24 frozen circles per frame without accepting labels as input."""
    queries = []
    seen = set()
    for frame in frame_rows:
        width, height = int(frame["width"]), int(frame["height"])
        radius = 0.08 * min(width, height)
        for row in range(GRID_ROWS):
            for col in range(GRID_COLS):
                query_id = f"{frame['sample_id']}-r{row}c{col}"
                if query_id in seen:
                    raise ValueError(f"duplicate query id: {query_id}")
                seen.add(query_id)
                cx = (col + 0.5) * width / GRID_COLS
                cy = (row + 0.5) * height / GRID_ROWS
                queries.append({
                    "id": query_id,
                    "panel": frame["panel"],
                    "image_id": frame["sample_id"],
                    "source_image_id": "rgb-" + frame["rgb_sha256"],
                    "image_path": frame["image_path"],
                    "image_name": frame["image_name"],
                    "image_sha256": frame["image_sha256"],
                    "image_rgb_sha256": frame["rgb_sha256"],
                    "image_width": width,
                    "image_height": height,
                    "source_sequence_id": frame["source_sequence_id"],
                    "source_group_id": frame["source_group_id"],
                    "frame_id": frame["frame_id"],
                    "timestamp_seconds": frame["timestamp_seconds"],
                    "split": "external_test",
                    "row": row,
                    "col": col,
                    "cx": cx,
                    "cy": cy,
                    "radius": radius,
                })
    return queries


def make_p1_bench_row(query: dict[str, Any]) -> dict[str, Any]:
    """Build a P1 request row without any ground-truth fields."""
    row = {
        "image": query["image_path"],
        "x": query["cx"],
        "y": query["cy"],
        "r": query["radius"],
        "label": None,
        "img_id": query["frame_id"],
        "seq": query["source_sequence_id"],
        "split": "test",
        "group_id": query["source_group_id"],
        "code2_sample_id": query["id"],
        "panel": query["panel"],
        "dataset": "qsvr_external_confirmation",
        "sample": {
            "width": query["image_width"],
            "height": query["image_height"],
            "split": "test",
            "img_id": query["frame_id"],
            "seq": query["source_sequence_id"],
            "group_id": query["source_group_id"],
            "benchmark_role": "external_confirmation",
        },
    }
    forbidden = {"label", "gt", "annotation", "positive", "negative", "unresolved"}
    if forbidden & {key.lower() for key in row if key != "label"} or forbidden & {key.lower() for key in row["sample"]}:
        raise AssertionError("ground truth entered P1 benchmark row")
    return row


def canonical_p1_query_id(record: dict[str, Any]) -> str:
    """Use frozen Code2 query ID, not the P1 runner's image|x|y display ID."""
    sample = record.get("sample") or {}
    query_id = sample.get("code2_sample_id")
    if query_id:
        return str(query_id)
    fallback = record.get("id")
    if not fallback:
        raise ValueError("P1 attempt record has neither code2_sample_id nor runner id")
    return str(fallback)


def d1_action(row: dict[str, Any]) -> str:
    if row.get("d1_valid") is not True or row.get("score_d1") is None:
        return "NONPASS"
    return "PASS" if float(row["score_d1"]) <= D1_THRESHOLD else "NONPASS"


def d1_base_action(score_valid: bool, score: float | None) -> str:
    """Frozen threshold action before a separately recorded V1 anomaly override."""
    if score_valid is not True or score is None:
        return "NONPASS"
    return "PASS" if float(score) <= D1_THRESHOLD else "NONPASS"


def fixed_router_cap(query_count: int, budget: float = ROUTER_BUDGET) -> int:
    if query_count < 0 or not 0.0 <= budget <= 1.0:
        raise ValueError("invalid frozen Router domain/budget")
    return math.floor(query_count * budget)


def compose_v3(d1_row: dict[str, Any], p1_row: dict[str, Any] | None, selected: bool) -> str:
    """Frozen one-way veto contract; P1 can never rescue D1 NONPASS."""
    if d1_action(d1_row) != "PASS":
        return "NONPASS"
    if not selected:
        return "PASS"
    if not p1_row or p1_row.get("valid") is not True or p1_row.get("invalid_reason"):
        return "CONFIRM"
    action = p1_row.get("p1_action")
    if action == "PASS":
        return "PASS"
    if action in {"NONPASS", "CONFIRM"}:
        return action
    return "CONFIRM"


def resolved_metrics(labels: list[str], actions: list[str]) -> dict[str, Any]:
    if len(labels) != len(actions):
        raise ValueError("label/action length mismatch")
    positive = [i for i, value in enumerate(labels) if value == "positive"]
    negative = [i for i, value in enumerate(labels) if value == "negative"]
    unresolved = sum(value == "unresolved" for value in labels)
    if len(positive) + len(negative) + unresolved != len(labels):
        raise ValueError("unknown trinary label")
    p_pass = sum(actions[i] == "PASS" for i in positive)
    n_pass = sum(actions[i] == "PASS" for i in negative)
    return {
        "n_total": len(labels),
        "positive_n": len(positive),
        "negative_n": len(negative),
        "unresolved_n": unresolved,
        "positive_pass_n": p_pass,
        "unsafe_miss_rate": p_pass / len(positive) if positive else None,
        "negative_auto_pass_n": n_pass,
        "negative_auto_pass_rate": n_pass / len(negative) if negative else None,
        "confirm_n": sum(action == "CONFIRM" for action in actions),
        "nonpass_n": sum(action == "NONPASS" for action in actions),
    }


def bootstrap_group_differences(
    rows: list[dict[str, Any]],
    action_left: str,
    action_right: str,
    *,
    iterations: int = 2000,
    seed: int = 0,
) -> dict[str, Any]:
    """Paired left-right cluster bootstrap; repeated sampled groups retain weight."""
    if iterations != 2000 or seed != 0:
        raise ValueError("the frozen bootstrap contract is B=2000, seed=0")
    groups: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        groups.setdefault(str(row["group_id"]), []).append(row)
    names = sorted(groups)
    if not names:
        raise ValueError("no source groups")
    rng = np.random.default_rng(seed)

    def diff(sampled_names: list[str]) -> tuple[float, float]:
        return paired_group_draw_difference(rows, action_left, action_right, sampled_names)

    point = diff(names)
    reps = np.empty((iterations, 2), dtype=np.float64)
    for index in range(iterations):
        draw = rng.choice(names, size=len(names), replace=True).tolist()
        reps[index] = diff(draw)
    low, high = np.quantile(reps, [0.025, 0.975], axis=0)
    return {
        "left_minus_right": {"positive_miss_rate": point[0], "negative_auto_pass_rate": point[1]},
        "ci95": {
            "positive_miss_rate": [float(low[0]), float(high[0])],
            "negative_auto_pass_rate": [float(low[1]), float(high[1])],
        },
        "groups": len(names),
        "iterations": iterations,
        "seed": seed,
    }


def paired_group_draw_difference(
    rows: list[dict[str, Any]], action_left: str, action_right: str, sampled_groups: list[str]
) -> tuple[float, float]:
    groups: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        groups.setdefault(str(row["group_id"]), []).append(row)
    expanded = [item for group in sampled_groups for item in groups[group]]
    pos = [row for row in expanded if row["label"] == "positive"]
    neg = [row for row in expanded if row["label"] == "negative"]
    if not pos or not neg:
        raise ValueError("bootstrap draw has zero positive or negative denominator")
    left_pos = sum(row[action_left] == "PASS" for row in pos) / len(pos)
    right_pos = sum(row[action_right] == "PASS" for row in pos) / len(pos)
    left_neg = sum(row[action_left] == "PASS" for row in neg) / len(neg)
    right_neg = sum(row[action_right] == "PASS" for row in neg) / len(neg)
    return left_pos - right_pos, left_neg - right_neg


def deterministic_file_hash(rows: list[dict[str, Any]]) -> str:
    payload = "\n".join(json.dumps(row, sort_keys=True, separators=(",", ":")) for row in rows).encode()
    return sha256_bytes(payload)
