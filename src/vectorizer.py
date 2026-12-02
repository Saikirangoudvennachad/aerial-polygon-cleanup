"""Contour extraction and pixel -> ground coordinate mapping."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from shapely.geometry import Polygon


@dataclass(frozen=True)
class AffineTransform:
    """North-up pixel-to-ground transform (GDAL geotransform without rotation).

    ``origin_x``/``origin_y`` are the ground coordinates of the top-left
    *corner* of pixel (0, 0). ``pixel_size`` is the ground sampling distance.
    Ground Y increases upward, so it decreases as the row index grows.
    """

    origin_x: float = 0.0
    origin_y: float = 0.0
    pixel_size: float = 1.0

    def to_ground(self, cols: np.ndarray, rows: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        # +0.5: contours trace pixel centres; map them to the centre in ground space.
        x = self.origin_x + (cols + 0.5) * self.pixel_size
        y = self.origin_y - (rows + 0.5) * self.pixel_size
        return x, y

    def to_pixel(self, x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        cols = (x - self.origin_x) / self.pixel_size - 0.5
        rows = (self.origin_y - y) / self.pixel_size - 0.5
        return cols, rows

    def area_to_pixels(self, ground_area: float) -> int:
        return int(round(ground_area / (self.pixel_size**2)))


@dataclass
class PixelPolygon:
    exterior: np.ndarray  # (N, 2) int, columns/rows
    holes: list[np.ndarray]


def extract_contours(mask: np.ndarray) -> list[PixelPolygon]:
    """Trace outer boundaries and their interior holes.

    ``RETR_CCOMP`` returns a two-level hierarchy: top-level contours are
    exteriors and their direct children are holes. Islands inside a hole
    come back as new top-level contours, so nesting of any depth is handled.
    """
    contours, hierarchy = cv2.findContours(mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    if hierarchy is None:
        return []
    hierarchy = hierarchy[0]  # (N, 4): next, prev, first_child, parent

    result: list[PixelPolygon] = []
    for i, contour in enumerate(contours):
        if hierarchy[i][3] != -1:
            continue  # a hole; collected via its parent below
        holes = []
        child = hierarchy[i][2]
        while child != -1:
            holes.append(contours[child].reshape(-1, 2))
            child = hierarchy[child][0]
        result.append(PixelPolygon(exterior=contour.reshape(-1, 2), holes=holes))
    return result


def _ring_to_ground(ring: np.ndarray, transform: AffineTransform) -> np.ndarray | None:
    if len(ring) < 3:
        return None  # 1- or 2-pixel slivers cannot form an area
    x, y = transform.to_ground(ring[:, 0].astype(float), ring[:, 1].astype(float))
    return np.column_stack([x, y])


def contours_to_polygons(
    pixel_polygons: list[PixelPolygon], transform: AffineTransform
) -> list[Polygon]:
    """Convert pixel rings to shapely polygons in ground coordinates.

    Output may be invalid (single-pixel bottlenecks make self-touching rings);
    the simplifier repairs it.
    """
    polygons = []
    for pp in pixel_polygons:
        shell = _ring_to_ground(pp.exterior, transform)
        if shell is None:
            continue
        holes = [h for h in (_ring_to_ground(r, transform) for r in pp.holes) if h is not None]
        polygons.append(Polygon(shell, holes))
    return polygons


def vectorize(mask: np.ndarray, transform: AffineTransform) -> list[Polygon]:
    return contours_to_polygons(extract_contours(mask), transform)
