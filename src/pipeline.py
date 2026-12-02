"""End-to-end orchestrator: mask -> morphology -> vector -> simplify -> export."""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
from shapely.geometry import Polygon

from . import morphology
from .exporter import RunMetrics, iou, rasterize, to_feature_collection, write_geojson
from .simplifier import count_vertices, simplify_polygon
from .vectorizer import AffineTransform, vectorize

log = logging.getLogger("aerial_polygon_cleanup")


@dataclass
class PipelineConfig:
    """Tuning knobs. Distances/areas are in ground units unless noted."""

    epsilon: float = 0.2  # RDP tolerance, e.g. metres
    min_area: float = 1.0  # drop blobs/polygons smaller than this (ground units^2)
    max_hole_area: float = 4.0  # fill holes up to this size (ground units^2)
    kernel_size: int = 7  # closing kernel diameter, pixels
    collinear_tol_deg: float = 2.0
    transform: AffineTransform = field(default_factory=lambda: AffineTransform(pixel_size=0.05))
    crs_name: str | None = None


@dataclass
class PipelineResult:
    polygons: list[Polygon]
    metrics: RunMetrics
    cleaned_mask: np.ndarray
    feature_collection: dict


def run(mask: np.ndarray, config: PipelineConfig | None = None) -> PipelineResult:
    cfg = config or PipelineConfig()
    t0 = time.perf_counter()
    tf = cfg.transform

    cleaned = morphology.clean_mask(
        mask,
        kernel_size=cfg.kernel_size,
        min_area_px=tf.area_to_pixels(cfg.min_area),
        max_hole_area_px=tf.area_to_pixels(cfg.max_hole_area),
    )

    raw = vectorize(cleaned, tf)
    input_vertices = sum(count_vertices(p) for p in raw)

    polygons: list[Polygon] = []
    for poly in raw:
        polygons.extend(
            simplify_polygon(
                poly,
                epsilon=cfg.epsilon,
                collinear_tol_deg=cfg.collinear_tol_deg,
                min_area=cfg.min_area,
            )
        )
    output_vertices = sum(count_vertices(p) for p in polygons)

    fidelity = iou(cleaned, rasterize(polygons, cleaned.shape, tf))
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    metrics = RunMetrics(
        input_vertices=input_vertices,
        output_vertices=output_vertices,
        compression_pct=(
            100.0 * (1 - output_vertices / input_vertices) if input_vertices else 0.0
        ),
        iou=fidelity,
        polygon_count=len(polygons),
        total_area=float(sum(p.area for p in polygons)),
        elapsed_ms=elapsed_ms,
    )
    log.info(metrics.summary())

    fc = to_feature_collection(polygons, metrics=metrics, crs_name=cfg.crs_name)
    return PipelineResult(polygons, metrics, cleaned, fc)


def load_mask(path: str | Path) -> np.ndarray:
    mask = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if mask is None:
        raise FileNotFoundError(f"could not read mask image: {path}")
    return mask


def run_file(
    input_path: str | Path,
    output_path: str | Path,
    config: PipelineConfig | None = None,
) -> PipelineResult:
    result = run(load_mask(input_path), config)
    write_geojson(result.feature_collection, output_path)
    return result
