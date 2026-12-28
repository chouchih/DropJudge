"""Export local Ultralytics weights to original-pixel dropjudge-dets-v1.

Example: python scripts/export_dets.py --weights /local/detector.pt --images DIR \
    --names-from bench.jsonl --resize-long 3000 --out new.v1.json
No model aliases, URLs, automatic dependency installation or weight downloads.
Long-side resizing is optional (0 = off); separate x/y ratios account for rounding.
Import/help/geometry and injected fake-model tests do not import Ultralytics.
"""
import argparse
import hashlib
import json
import math
import os
import socket
import sys
import tempfile
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

from PIL import Image

RUN_ROOT = Path(__file__).resolve().parents[1]
P1_SOURCE = Path(os.environ["DROPJUDGE_P1_SOURCE"])
sys.path.insert(0, str(RUN_ROOT))
sys.path.insert(0, str(RUN_ROOT / "scripts"))
sys.path.insert(0, str(P1_SOURCE))
from plateau.dets import image_names, write_dets_v1
from plateau.visdrone_io import NAMES
from external_detection_audit import DATASETS, ExternalDetectionAudit as DetectionAudit


def class_mapping(names):
    if isinstance(names, (list, tuple)):
        names = dict(enumerate(names))
    if not isinstance(names, dict) or set(names) != set(range(len(NAMES))) or any(type(k) is not int for k in names):
        raise ValueError('model names must have contiguous integer ids 0..9')
    if len(set(names.values())) != len(NAMES) or set(names.values()) != set(NAMES):
        raise ValueError(f'model names must match official VisDrone classes exactly: {NAMES}')
    return {idx: NAMES.index(name) + 1 for idx, name in names.items()}


def resized_size(width, height, resize_long):
    if width <= 0 or height <= 0 or resize_long < 0:
        raise ValueError('invalid image dimensions/resize-long')
    ratio = min(1., resize_long / max(width, height)) if resize_long else 1.
    return max(1, round(width * ratio)), max(1, round(height * ratio))


def restore_box(xywh, original_size, inference_size):
    if len(xywh) != 4 or any(not math.isfinite(float(x)) for x in xywh):
        raise ValueError('invalid model xywh')
    cx, cy, w, h = map(float, xywh)
    ow, oh = original_size
    iw, ih = inference_size
    if min(ow, oh, iw, ih) <= 0:
        raise ValueError('invalid original/inference dimensions')
    # Divide first: exact image-edge ratios stay exact (avoids 4001.0000000000005).
    return [(cx - w / 2) / iw * ow, (cy - h / 2) / ih * oh, w / iw * ow, h / ih * oh]


def select_images(directory, names_from=None):
    directory = Path(directory)
    if not directory.is_dir():
        raise ValueError(f'images directory does not exist: {directory}')
    paths = sorted(p for p in directory.rglob('*') if p.is_file() and p.suffix.lower() in ('.jpg', '.jpeg', '.png'))
    image_names([str(p) for p in paths])  # reject collisions before names-from filtering
    by_name = {p.name: p for p in paths}
    if names_from:
        samples = [json.loads(l) for l in Path(names_from).read_text().splitlines() if l.strip()]
        wanted = image_names([s['image'] for s in samples])
        missing = sorted(set(wanted) - set(by_name))
        if missing:
            raise ValueError(f'names-from references missing images: {missing}')
        paths = [by_name[name] for name in wanted]
    if not paths:
        raise ValueError('no images selected')
    return paths


@contextmanager
def offline_guard():
    """Defense in depth: no socket connections during local load or prediction."""
    def reject(*args, **kwargs):
        raise RuntimeError('network disabled: automatic weight/data downloads are forbidden')
    with patch.object(socket.socket, 'connect', reject), patch.object(socket.socket, 'connect_ex', reject), \
            patch.object(socket, 'create_connection', reject):
        yield


def _real_model(weights):
    os.environ['YOLO_AUTOINSTALL'] = 'false'
    os.environ['HF_HUB_OFFLINE'] = '1'
    try:
        from ultralytics import YOLO
    except ImportError as exc:
        raise RuntimeError('Ultralytics unavailable; install only in a separately authorized environment (T3 does not install it)') from exc
    return YOLO(str(weights))


def bounded_predictions(model, sources, **options):
    """List inputs form one backend batch even with stream=True; bound that batch."""
    for source in sources:
        with (RUN_ROOT/"run/GLOBAL_ATTEMPTS.jsonl").open("a") as ledger:
            ledger.write(json.dumps(str(source))+"\n");ledger.flush();os.fsync(ledger.fileno())
        yield from model.predict(source=[source], **options)


def export(a, model_factory=None):
    """Filtering requires explicit owner-authorized mode and a new audit destination."""
    filtering = getattr(a, 'filter_zero_area', False)
    audit_dir, dataset = getattr(a, 'audit_dir', None), getattr(a, 'dataset_name', None)
    if filtering:
        if not audit_dir or not dataset:
            raise ValueError('--filter-zero-area requires --audit-dir and --dataset-name')
        out = Path(a.out)
        if out.exists() or out.is_symlink():
            raise FileExistsError(f'refusing to overwrite: {out}')
        with DetectionAudit(audit_dir, dataset, synthetic=model_factory is not None) as audit:
            return _export(a, model_factory, audit)
    if audit_dir or dataset:
        raise ValueError('geometry audit options require explicit --filter-zero-area')
    return _export(a, model_factory)


def _export(a, model_factory=None, audit=None):
    """Injected factory is ONLY for synthetic/fake CPU tests, marked in metadata."""
    out = Path(a.out)
    if out.exists() or out.is_symlink():
        raise FileExistsError(f'refusing to overwrite: {out}')
    weights = Path(a.weights)
    if not weights.is_file() or weights.suffix.lower() != '.pt':
        raise ValueError('weights must be an existing local .pt file; aliases/URLs/downloads forbidden')
    if a.imgsz <= 0 or a.max_det <= 0 or not 0 <= a.conf <= 1 or not 0 <= a.iou <= 1 or a.resize_long < 0:
        raise ValueError('invalid inference options')
    if hashlib.sha256(Path(a.weights).read_bytes()).hexdigest() != os.environ["DJ_WEIGHT_SHA"]: raise ValueError("checkpoint drift")
    paths = select_images(a.images, a.names_from)
    weights_hash = hashlib.sha256(weights.read_bytes()).hexdigest()
    synthetic = model_factory is not None
    with offline_guard():
        model = (model_factory or _real_model)(weights.resolve())
        mapping = class_mapping(model.names)
        images, times, speeds = {}, {}, {}
        # Disk staging bounds memory and preserves basename/result-path identity.
        with tempfile.TemporaryDirectory(prefix='dropjudge-export-') as temporary:
            sources, sizes = [], {}
            for path in paths:
                original = path.resolve()
                with Image.open(original) as im:
                    size = im.size
                    resized = resized_size(*size, a.resize_long)
                    source = original
                    if size != resized:
                        # Lossless staging avoids adding JPEG artifacts during resize.
                        source = Path(temporary) / (path.name + '.png')
                        im.convert('RGB').resize(resized, Image.Resampling.LANCZOS).save(source)
                sources.append(str(source))
                sizes[str(source)] = (path.name, size, resized)
            results = bounded_predictions(model, sources, stream=True, conf=a.conf, iou=a.iou, imgsz=a.imgsz,
                                          max_det=a.max_det, half=a.half, verbose=False, device=0)
            for result in results:
                source = str(Path(result.path).resolve())
                if source not in sizes:
                    raise ValueError(f'unexpected model result path: {source}')
                name, original, resized = sizes[source]
                if name in images:
                    raise ValueError(f'duplicate model result: {name}')
                if tuple(result.orig_shape) != (resized[1], resized[0]):
                    raise ValueError(f'model result shape differs from inference image: {name}')
                xywh = result.boxes.xywh.tolist()
                xyxy = result.boxes.xyxy.tolist() if audit is not None else None
                conf = result.boxes.conf.tolist()
                classes = result.boxes.cls.tolist()
                if not len(xywh) == len(conf) == len(classes):
                    raise ValueError('inconsistent model box array lengths')
                if xyxy is not None and len(xyxy) != len(xywh):
                    raise ValueError('inconsistent native xyxy/xywh array lengths')
                if audit is not None:
                    audit.start_image(name, original, resized)
                rows = []
                for index, (box, score, cls) in enumerate(zip(xywh, conf, classes)):
                    native_xyxy = xyxy[index] if xyxy is not None else []
                    try:
                        class_ok = not isinstance(cls, bool) and math.isfinite(float(cls)) and int(cls) == cls and int(cls) in mapping
                    except (TypeError, ValueError, OverflowError):
                        class_ok = False
                    if not class_ok:
                        if audit is not None:
                            audit.record_unsupported(name, index, native_xyxy, box, score, cls, None,
                                                     "unsupported_model_class_id")
                        raise ValueError(f'unknown model class: {cls}')
                    if audit is not None and not audit.record(name, index, native_xyxy, box, score, cls, mapping[int(cls)]):
                        continue
                    restored = restore_box(box, original, resized)
                    rows.append(restored + [float(score), mapping[int(cls)]])
                speed = result.speed
                keys = ('preprocess', 'inference', 'postprocess')
                if not isinstance(speed, dict) or any(k not in speed for k in keys):
                    raise ValueError('result.speed missing preprocessing/inference/postprocessing timing')
                if any(isinstance(speed[k], bool) or not isinstance(speed[k], (int, float)) for k in keys):
                    raise ValueError('result.speed must contain numeric milliseconds')
                values = {k: float(speed[k]) for k in keys}
                if any(not math.isfinite(v) or v < 0 for v in values.values()):
                    raise ValueError('result.speed must be finite nonnegative milliseconds')
                images[name] = rows
                speeds[name] = values
                times[name] = sum(values.values())
            if set(images) != {p.name for p in paths}:
                raise ValueError('model omitted selected images; refusing partial detection export')
    if hashlib.sha256(weights.read_bytes()).hexdigest() != weights_hash:
        raise ValueError('weights changed during export')
    meta = {'detector': 'synthetic/fake' if synthetic else 'ultralytics-local',
            'synthetic': synthetic, 'weights_sha256': weights_hash,
            'weights_hash_scope': 'synthetic fixture bytes' if synthetic else 'local checkpoint bytes',
            'classes': NAMES, 'imgsz': a.imgsz, 'conf': a.conf, 'iou': a.iou, 'max_det': a.max_det,
            'half': a.half, 'resize_long': a.resize_long, 'coordinates': 'original image pixels, top-left xywh',
            'time_ms': times, 'speed_ms': speeds,
            'timing_scope': 'model preprocess+inference+postprocess only; excludes disk staging/resize',
            'names_from': str(a.names_from) if a.names_from else None}
    if audit is not None:
        meta['geometry_filter'] = {'enabled': True, 'rule': audit.rule,
                                  'authorization': audit.policy_id, 'dataset': audit.dataset,
                                  'audit': str(audit.directory / 'audit.json')}
    write_dets_v1(out, images, meta)
    if audit is not None:
        audit.finish(out, images, weights_hash)
    return {'out': str(out), 'images': len(images), 'detections': sum(map(len, images.values())), 'synthetic': synthetic}


def parser():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--weights', required=True)
    ap.add_argument('--images', required=True)
    ap.add_argument('--names-from', default=None)
    ap.add_argument('--imgsz', type=int, default=1280)
    ap.add_argument('--conf', type=float, default=.001)
    ap.add_argument('--iou', type=float, default=.6)
    ap.add_argument('--max-det', type=int, default=1000)
    ap.add_argument('--half', action='store_true')
    ap.add_argument('--resize-long', type=int, default=3000, help='optional long-side cap before inference; 0 disables')
    ap.add_argument('--out', required=True)
    ap.add_argument('--filter-zero-area', action='store_true', help='H/V V1 zero-area isolation with mandatory anomaly audit')
    ap.add_argument('--dataset-name', choices=DATASETS, default=None)
    ap.add_argument('--audit-dir', default=None, help='new audit directory; existing contents are never overwritten')
    return ap


def main(argv=None):
    a = parser().parse_args(argv)
    try:
        print(json.dumps(export(a), sort_keys=True))
        return 0
    except (ValueError, OSError, RuntimeError) as exc:
        print(json.dumps({'status': 'FAILED', 'error': str(exc)}, sort_keys=True), file=sys.stderr)
        return 2


if __name__ == '__main__':
    sys.exit(main())
