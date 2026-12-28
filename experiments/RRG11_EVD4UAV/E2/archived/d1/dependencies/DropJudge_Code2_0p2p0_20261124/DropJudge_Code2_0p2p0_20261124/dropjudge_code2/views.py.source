"""Fixed, continuous-coordinate query views; no labels or detector routing.

Original pixels have centres (x + .5, y + .5). A query (cx, cy, r)
requests the unchanged window [cx-2r, cx+2r) x [cy-2r, cy+2r).
Interpolation is bilinear with a constant processor-mean extension outside
the source. ``pixel_valid`` requires every nonzero interpolation contributor
to be observed. This is deliberately more conservative than centre-only
validity. A token is valid only if all its input pixels are valid.
"""
from __future__ import annotations

import math
from numbers import Real

import numpy as np
from PIL import Image, __version__ as PILLOW_VERSION

VIEW_PROTOCOL = "code2.fixed_4r_512.bilinear_mean_padding.v1"
SAMPLE_ALGORITHM = "continuous_pixel_centres_bilinear_constant_mean_v1"
DEGRADE_ALGORITHM = "pillow_F_per_channel_BILINEAR_reduction_v1"


def _finite(value, name):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
        raise ValueError(f"{name} must be a finite real number")
    value = float(value)
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite")
    return value


def _shape(size, name):
    if not isinstance(size, (tuple, list)) or len(size) != 2:
        raise ValueError(f"{name} must be (width, height)")
    if any(type(v) is not int or v <= 0 for v in size):
        raise ValueError(f"{name} must contain positive integers")
    return tuple(size)


def crop_geometry(image_size, query, *, output_size=512, degraded_size=None):
    """Return an explicit affine map; output coordinates use pixel centres.

    The affine multiplies [u, v, 1], where u=j+.5 and v=i+.5. No crop
    translation/clipping is allowed. ``degraded_size`` is the exact effective
    full-image processor resolution, in (width, height) order.
    """
    width, height = _shape(image_size, "image_size")
    if type(output_size) is not int or output_size <= 0:
        raise ValueError("output_size must be a positive integer")
    if not isinstance(query, (tuple, list, np.ndarray)) or len(query) != 3:
        raise ValueError("query must be (cx, cy, radius)")
    cx, cy, radius = (_finite(v, n) for v, n in zip(query, ("cx", "cy", "radius")))
    if radius <= 0 or not (0 <= cx < width and 0 <= cy < height):
        raise ValueError("query centre outside image or nonpositive radius")
    x0, y0, x1, y1 = cx - 2 * radius, cy - 2 * radius, cx + 2 * radius, cy + 2 * radius
    if not all(math.isfinite(v) for v in (x0, y0, x1, y1)):
        raise ValueError("nonfinite crop window")
    if degraded_size is not None:
        degraded_size = _shape(degraded_size, "degraded_size")
    scale = 4 * radius / output_size
    return {
        "view_protocol": VIEW_PROTOCOL,
        "view": "raw" if degraded_size is None else "degraded",
        "image_width": width, "image_height": height,
        "query": [cx, cy, radius],
        "source_window_xyxy": [x0, y0, x1, y1],
        "output_size": [output_size, output_size],
        "output_to_source": [[scale, 0.0, x0], [0.0, scale, y0], [0.0, 0.0, 1.0]],
        "coordinate_convention": "continuous image bounds; source/output pixel centres at index+0.5",
        "circle_fully_visible": bool(cx - radius >= 0 and cy - radius >= 0
                                     and cx + radius <= width and cy + radius <= height),
        "sample_algorithm": SAMPLE_ALGORITHM,
        "padding_rule": "constant processor mean; no translation or window clipping",
        "pixel_valid_rule": "all nonzero bilinear contributors inside sampled image",
        "token_valid_rule": "all patch input pixels valid",
        "exif_transpose": False,
        "degraded_size": list(degraded_size) if degraded_size is not None else None,
        "degrade_algorithm": DEGRADE_ALGORITHM if degraded_size is not None else None,
        "pillow_version": PILLOW_VERSION,
    }


def _coordinates(metadata):
    side = metadata["output_size"][0]
    x0, y0, x1, y1 = metadata["source_window_xyxy"]
    xs = x0 + (np.arange(side, dtype=np.float64) + .5) * (x1 - x0) / side
    ys = y0 + (np.arange(side, dtype=np.float64) + .5) * (y1 - y0) / side
    sampled_size = metadata["degraded_size"] or [metadata["image_width"], metadata["image_height"]]
    # Array indices corresponding to physical source coordinates.
    xs = xs * sampled_size[0] / metadata["image_width"] - .5
    ys = ys * sampled_size[1] / metadata["image_height"] - .5
    return xs, ys, sampled_size


def _contributors(metadata):
    xs, ys, (width, height) = _coordinates(metadata)
    ix = np.floor(xs).astype(np.int64)
    iy = np.floor(ys).astype(np.int64)
    dx, dy = xs - ix, ys - iy
    for xo, xw in ((0, 1 - dx), (1, dx)):
        for yo, yw in ((0, 1 - dy), (1, dy)):
            xx, yy = ix + xo, iy + yo
            weight = yw[:, None] * xw[None, :]
            inside = ((yy >= 0) & (yy < height))[:, None] & ((xx >= 0) & (xx < width))[None, :]
            yield xx, yy, weight, inside


def pixel_validity(metadata):
    side = metadata["output_size"][0]
    valid = np.ones((side, side), dtype=bool)
    for _xx, _yy, weight, inside in _contributors(metadata):
        valid &= inside | (weight == 0)
    return valid


def feature_geometry(image_size, query, *, output_size=512, patch_size=16, degraded_size=None):
    """Original-coordinate token centres and conservative patch validity."""
    meta = crop_geometry(image_size, query, output_size=output_size, degraded_size=degraded_size)
    if type(patch_size) is not int or patch_size <= 0 or output_size % patch_size:
        raise ValueError("output_size must be divisible by positive patch_size")
    n = output_size // patch_size
    x0, y0, x1, y1 = meta["source_window_xyxy"]
    xs = x0 + (np.arange(n, dtype=np.float64) + .5) * (x1 - x0) / n
    ys = y0 + (np.arange(n, dtype=np.float64) + .5) * (y1 - y0) / n
    xx, yy = np.meshgrid(xs, ys)
    xy = np.stack((xx, yy), axis=-1).astype(np.float32)
    valid = pixel_validity(meta).reshape(n, patch_size, n, patch_size).all(axis=(1, 3))
    return xy, valid


def crop_view(image, query, *, fill_rgb, output_size=512, degraded_size=None):
    """Sample a raw or degraded image window as float32 RGB in [0,255].

    A5 downsamples each float channel with Pillow BILINEAR. Pillow uses a
    widened triangular filter when reducing; the exact Pillow version is
    recorded. If the full-image processor enlarged a small source, A5 follows
    that exact resolution too, and is not described as added degradation.
    """
    if not isinstance(image, Image.Image) or image.mode != "RGB":
        raise ValueError("crop_view requires decoded, unrotated PIL RGB image")
    if getattr(image, "n_frames", 1) != 1:
        raise ValueError("animated image unsupported")
    meta = crop_geometry(image.size, query, output_size=output_size, degraded_size=degraded_size)
    if not isinstance(fill_rgb, (list, tuple, np.ndarray)) or len(fill_rgb) != 3:
        raise ValueError("fill_rgb must have three RGB values in [0,255]")
    fill = np.array([_finite(v, "fill_rgb") for v in fill_rgb], dtype=np.float64)
    if ((fill < 0) | (fill > 255)).any():
        raise ValueError("fill_rgb outside [0,255]")
    source = np.asarray(image, dtype=np.float32)
    if degraded_size is not None:
        source = np.stack([
            np.asarray(Image.fromarray(source[..., c]).resize(tuple(degraded_size), Image.Resampling.BILINEAR), dtype=np.float32)
            for c in range(3)
        ], axis=-1)
    sampled_height, sampled_width = source.shape[:2]
    pixels = np.zeros((output_size, output_size, 3), dtype=np.float64)
    valid = np.ones((output_size, output_size), dtype=bool)
    for xx, yy, weight, inside in _contributors(meta):
        values = source[np.clip(yy, 0, sampled_height - 1)[:, None], np.clip(xx, 0, sampled_width - 1)[None, :]]
        values = np.where(inside[..., None], values, fill)
        pixels += weight[..., None] * values
        valid &= inside | (weight == 0)
    # Floating roundoff at a constant 255 field must not breach the range.
    pixels = np.clip(pixels, 0, 255).astype(np.float32)
    meta["fill_rgb"] = fill.tolist()
    meta["observed_pixel_fraction"] = float(valid.mean())
    return {"pixels": pixels, "pixel_valid": valid, "metadata": meta}
