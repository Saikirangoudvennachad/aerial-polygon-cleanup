"""GeoJSON serialization, rasterized IoU, and run metrics."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import numpy as np
from shapely.geometry import Polygon, mapping
from shapely.geometry.polygon import orient

from .vectorizer import AffineTransform


@dataclass
class RunMetrics:
    input_vertices: int
    output_vertices: int
    compression_pct: float
    iou: float
    polygon_count: int
    total_area: float
    elapsed_ms: float

    def as_dict(self) -> dict:
        return asdict(self)

    def summary(self) -> str:
        return (
            f"vertices {self.input_vertices} -> {self.output_vertices} "
            f"({self.compression_pct:.1f}% reduction) | IoU {self.iou:.4f} | "
            f"{self.polygon_count} polygon(s) | {self.elapsed_ms:.1f} ms"
        )


def rasterize(
    polygons: list[Polygon], shape: tuple[int, int], transform: AffineTransform
) -> np.ndarray:
    """Burn polygons back into a 0/255 mask on the source pixel grid."""
    out = np.zeros(shape, dtype=np.uint8)

    def to_px(ring) -> np.ndarray:
        xy = np.asarray(ring.coords)
        c, r = transform.to_pixel(xy[:, 0], xy[:, 1])
        return np.round(np.column_stack([c, r])).astype(np.int32)

    for poly in polygons:
        cv2.fillPoly(out, [to_px(poly.exterior)], 255)
        if poly.interiors:
            cv2.fillPoly(out, [to_px(r) for r in poly.interiors], 0)
    return out


def iou(mask_a: np.ndarray, mask_b: np.ndarray) -> float:
    a = mask_a > 0
    b = mask_b > 0
    union = np.logical_or(a, b).sum()
    if union == 0:
        return 1.0
    return float(np.logical_and(a, b).sum() / union)


def to_feature_collection(
    polygons: list[Polygon],
    metrics: RunMetrics | None = None,
    crs_name: str | None = None,
) -> dict:
    """Build a FeatureCollection with RFC 7946 ring winding.

    Exterior rings are counter-clockwise and holes clockwise. Invalid
    geometry is rejected rather than written, so downstream CAD tools never
    receive a self-intersecting footprint.
    """
    features = []
    for i, poly in enumerate(polygons):
        if not poly.is_valid:
            raise ValueError(f"polygon {i} is invalid and cannot be exported")
        poly = orient(poly, sign=1.0)
        features.append(
            {
                "type": "Feature",
                "id": i,
                "geometry": mapping(poly),
                "properties": {
                    "area": round(poly.area, 4),
                    "perimeter": round(poly.length, 4),
                    "vertices": len(poly.exterior.coords) - 1
                    + sum(len(r.coords) - 1 for r in poly.interiors),
                    "holes": len(poly.interiors),
                },
            }
        )
    fc: dict = {"type": "FeatureCollection", "features": features}
    if crs_name:
        # Not part of RFC 7946 (which assumes WGS84); kept as a foreign member
        # so local/projected coordinates are self-describing.
        fc["crs"] = {"type": "name", "properties": {"name": crs_name}}
    if metrics is not None:
        fc["metrics"] = metrics.as_dict()
    return fc


def write_geojson(fc: dict, path: str | Path, precision: int = 4) -> None:
    def round_coords(obj):
        if isinstance(obj, float):
            return round(obj, precision)
        if isinstance(obj, (list, tuple)):
            return [round_coords(v) for v in obj]
        if isinstance(obj, dict):
            return {k: round_coords(v) for k, v in obj.items()}
        return obj

    Path(path).write_text(json.dumps(round_coords(fc), indent=2) + "\n")
