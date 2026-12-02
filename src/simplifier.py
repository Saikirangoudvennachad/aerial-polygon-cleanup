"""Topology repair, Ramer-Douglas-Peucker simplification, collinear cleanup."""

from __future__ import annotations

import math

import numpy as np
from shapely.geometry import MultiPolygon, Polygon
from shapely.geometry.base import BaseGeometry


def explode(geom: BaseGeometry) -> list[Polygon]:
    """Flatten any geometry into its non-empty polygon parts."""
    if geom.is_empty:
        return []
    if isinstance(geom, Polygon):
        return [geom]
    if isinstance(geom, MultiPolygon):
        return [p for p in geom.geoms if not p.is_empty]
    if hasattr(geom, "geoms"):  # GeometryCollection
        return [p for g in geom.geoms for p in explode(g)]
    return []


def repair(polygon: Polygon) -> list[Polygon]:
    """Fix self-touching / self-crossing rings with the ``buffer(0)`` trick.

    A mask with a one-pixel bottleneck traces a ring that touches itself;
    ``buffer(0)`` splits it into valid parts. It can also return a
    MultiPolygon, so the result is always a list.
    """
    if polygon.is_valid:
        return [polygon]
    return explode(polygon.buffer(0))


def count_vertices(geom: BaseGeometry) -> int:
    """Unique vertices across all rings (closing point not double-counted)."""
    total = 0
    for poly in explode(geom):
        total += len(poly.exterior.coords) - 1
        total += sum(len(r.coords) - 1 for r in poly.interiors)
    return total


def _drop_collinear(coords: np.ndarray, angle_tol_deg: float) -> np.ndarray:
    """Remove vertices whose turn angle is below ``angle_tol_deg``.

    ``coords`` is an open ring (no repeated closing point). Iterates until
    stable because removing one vertex changes its neighbours' angles.
    """
    tol = math.radians(angle_tol_deg)
    pts = coords
    changed = True
    while changed and len(pts) > 3:
        changed = False
        prev = np.roll(pts, 1, axis=0)
        nxt = np.roll(pts, -1, axis=0)
        a = pts - prev
        b = nxt - pts
        norms = np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1)
        with np.errstate(invalid="ignore", divide="ignore"):
            cos = np.clip(np.einsum("ij,ij->i", a, b) / norms, -1.0, 1.0)
        turn = np.arccos(cos)
        # Zero-length edges (duplicate points) are also dropped.
        drop = (turn < tol) | (norms == 0)
        if drop.any():
            # Never drop two neighbours in one pass; it can collapse a corner.
            idx = np.flatnonzero(drop)
            keep_drop = [idx[0]]
            for j in idx[1:]:
                if j != keep_drop[-1] + 1:
                    keep_drop.append(j)
            if len(pts) - len(keep_drop) >= 3:
                pts = np.delete(pts, keep_drop, axis=0)
                changed = True
    return pts


def remove_collinear(polygon: Polygon, angle_tol_deg: float = 2.0) -> Polygon:
    """Merge near-collinear edges left over after RDP."""
    if angle_tol_deg <= 0:
        return polygon

    def ring(r) -> np.ndarray:
        return _drop_collinear(np.asarray(r.coords)[:-1], angle_tol_deg)

    shell = ring(polygon.exterior)
    holes = [h for h in (ring(r) for r in polygon.interiors) if len(h) >= 3]
    return Polygon(shell, holes)


def simplify_polygon(
    polygon: Polygon,
    epsilon: float,
    collinear_tol_deg: float = 2.0,
    min_area: float = 0.0,
) -> list[Polygon]:
    """Repair, simplify and clean one raw contour polygon.

    ``epsilon`` is the RDP distance tolerance in ground units.
    ``preserve_topology=True`` stops rings from crossing or holes escaping
    their shell, at the cost of keeping a few extra vertices.
    """
    out: list[Polygon] = []
    for part in repair(polygon):
        simple = part.simplify(epsilon, preserve_topology=True)
        for p in explode(simple):
            p = remove_collinear(p, collinear_tol_deg)
            for fixed in repair(p):
                if fixed.area > min_area:
                    out.append(fixed)
    return out
