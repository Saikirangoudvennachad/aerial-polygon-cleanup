"""Raster cleanup for binary segmentation masks.

All functions take and return ``uint8`` masks where foreground is 255 and
background is 0. Areas here are in *pixels*; the pipeline converts ground
units to pixels before calling in.
"""

from __future__ import annotations

import cv2
import numpy as np


def binarize(mask: np.ndarray, threshold: int = 127) -> np.ndarray:
    """Coerce any single-channel or BGR mask into a strict 0/255 uint8 mask."""
    if mask.ndim == 3:
        mask = cv2.cvtColor(mask, cv2.COLOR_BGR2GRAY)
    if mask.dtype == bool:
        return mask.astype(np.uint8) * 255
    mask = mask.astype(np.uint8, copy=False)
    _, out = cv2.threshold(mask, threshold, 255, cv2.THRESH_BINARY)
    return out


def close_gaps(mask: np.ndarray, kernel_size: int) -> np.ndarray:
    """Bridge narrow breaks (branches, thin shadows) with elliptical closing.

    ``kernel_size`` is the structuring element diameter in pixels. Values
    <= 1 are a no-op. Even values are bumped to the next odd number so the
    kernel stays centred and the result does not drift by half a pixel.
    """
    if kernel_size <= 1:
        return mask.copy()
    if kernel_size % 2 == 0:
        kernel_size += 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
    # Pad before closing: dilation near the image edge would otherwise be
    # clipped and erosion would then eat into shapes that touch the border.
    pad = kernel_size
    padded = cv2.copyMakeBorder(mask, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=0)
    closed = cv2.morphologyEx(padded, cv2.MORPH_CLOSE, kernel)
    return closed[pad:-pad, pad:-pad]


def remove_small_components(mask: np.ndarray, min_area_px: int) -> np.ndarray:
    """Drop isolated foreground blobs smaller than ``min_area_px`` pixels."""
    if min_area_px <= 0:
        return mask.copy()
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    keep = np.zeros(n, dtype=bool)
    keep[1:] = stats[1:, cv2.CC_STAT_AREA] >= min_area_px  # label 0 = background
    return np.where(keep[labels], 255, 0).astype(np.uint8)


def fill_small_holes(mask: np.ndarray, max_hole_area_px: int) -> np.ndarray:
    """Fill interior holes up to ``max_hole_area_px`` pixels.

    Small holes are usually shadow or canopy dropouts; large ones are real
    cutouts (courtyards, planter islands) and are kept. Background regions
    that touch the image border are never holes.
    """
    if max_hole_area_px <= 0:
        return mask.copy()
    inv = cv2.bitwise_not(mask)
    # 4-connectivity for background so diagonal foreground pixels seal a hole,
    # matching the 8-connectivity used for foreground.
    n, labels, stats, _ = cv2.connectedComponentsWithStats(inv, connectivity=4)
    h, w = mask.shape
    out = mask.copy()
    for i in range(1, n):
        x, y, bw, bh, area = stats[i]
        touches_border = x == 0 or y == 0 or x + bw == w or y + bh == h
        if not touches_border and area <= max_hole_area_px:
            out[labels == i] = 255
    return out


def clean_mask(
    mask: np.ndarray,
    kernel_size: int = 7,
    min_area_px: int = 0,
    max_hole_area_px: int = 0,
) -> np.ndarray:
    """Full raster cleanup: binarize -> close -> drop speckles -> fill holes."""
    out = binarize(mask)
    out = close_gaps(out, kernel_size)
    out = remove_small_components(out, min_area_px)
    out = fill_small_holes(out, max_hole_area_px)
    return out
