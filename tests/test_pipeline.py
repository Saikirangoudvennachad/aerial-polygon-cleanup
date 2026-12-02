import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest
from shapely.geometry import LinearRing, Polygon

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "samples"))

import cli  # noqa: E402
from generate_sample import make_mask  # noqa: E402
from src import morphology  # noqa: E402
from src.pipeline import PipelineConfig, run  # noqa: E402
from src.simplifier import count_vertices, remove_collinear, repair, simplify_polygon  # noqa: E402
from src.vectorizer import AffineTransform, extract_contours, vectorize  # noqa: E402

GSD = 0.03


def rotated_rect_mask(size=600, w=360, h=220, angle=23.0) -> np.ndarray:
    mask = np.zeros((size, size), np.uint8)
    box = cv2.boxPoints(((size / 2, size / 2), (w, h), angle))
    cv2.fillPoly(mask, [np.round(box).astype(np.int32)], 255)
    return mask


@pytest.fixture(scope="module")
def sample_result():
    cfg = PipelineConfig(epsilon=0.2, transform=AffineTransform(pixel_size=GSD))
    return run(make_mask(), cfg)


# --- morphology -------------------------------------------------------------

def test_closing_bridges_branch_gap():
    mask = rotated_rect_mask()
    cv2.line(mask, (0, 300), (600, 280), 0, thickness=3)  # splits the roof in two
    n_before, *_ = cv2.connectedComponentsWithStats(mask)
    closed = morphology.close_gaps(mask, 7)
    n_after, *_ = cv2.connectedComponentsWithStats(closed)
    assert n_before - 1 == 2
    assert n_after - 1 == 1


def test_speckles_removed_and_small_holes_filled_but_courtyard_kept():
    mask = rotated_rect_mask()
    cv2.circle(mask, (40, 40), 2, 255, -1)  # speckle
    cv2.circle(mask, (250, 300), 4, 0, -1)  # shadow hole
    cv2.rectangle(mask, (320, 270), (400, 330), 0, -1)  # courtyard
    out = morphology.clean_mask(mask, kernel_size=3, min_area_px=100, max_hole_area_px=200)
    assert out[40, 40] == 0
    assert out[300, 250] == 255
    assert out[300, 360] == 0


def test_hole_touching_border_is_not_filled():
    mask = np.full((50, 50), 255, np.uint8)
    mask[20:30, 0:5] = 0  # notch open to the image edge
    out = morphology.fill_small_holes(mask, 1000)
    assert out[25, 2] == 0


def test_binarize_handles_bool_and_grey():
    assert morphology.binarize(np.array([[True, False]])).tolist() == [[255, 0]]
    assert morphology.binarize(np.array([[200, 50]], np.uint8)).tolist() == [[255, 0]]


# --- vectorizer -------------------------------------------------------------

def test_hierarchy_separates_exterior_from_holes():
    mask = np.zeros((100, 100), np.uint8)
    mask[10:90, 10:90] = 255
    mask[30:50, 30:50] = 0
    mask[60:80, 60:80] = 0
    polys = extract_contours(mask)
    assert len(polys) == 1
    assert len(polys[0].holes) == 2


def test_affine_transform_round_trip_and_scale():
    tf = AffineTransform(origin_x=500_000.0, origin_y=4_000_000.0, pixel_size=0.1)
    x, y = tf.to_ground(np.array([0.0, 10.0]), np.array([0.0, 10.0]))
    assert x[0] == pytest.approx(500_000.05)
    assert y[1] == pytest.approx(4_000_000.0 - 1.05)
    c, r = tf.to_pixel(x, y)
    assert c.tolist() == pytest.approx([0.0, 10.0], abs=1e-6)
    assert r.tolist() == pytest.approx([0.0, 10.0], abs=1e-6)

    mask = np.zeros((50, 50), np.uint8)
    mask[10:30, 10:40] = 255  # 30 x 20 px
    (poly,) = vectorize(mask, AffineTransform(pixel_size=0.5))
    # traced through pixel centres: (30-1) x (20-1) px
    assert poly.area == pytest.approx(29 * 19 * 0.25)


# --- simplifier -------------------------------------------------------------

def test_repair_splits_bowtie():
    bowtie = Polygon([(0, 0), (2, 2), (2, 0), (0, 2)])
    assert not bowtie.is_valid
    parts = repair(bowtie)
    assert parts and all(p.is_valid for p in parts)


def test_remove_collinear_drops_midpoints():
    square = Polygon([(0, 0), (1, 0), (2, 0), (2, 1), (2, 2), (0, 2), (0, 1)])
    assert count_vertices(remove_collinear(square, 1.0)) == 4


def test_rotated_rectangle_collapses_to_four_corners():
    tf = AffineTransform(pixel_size=GSD)
    (raw,) = vectorize(rotated_rect_mask(), tf)
    (simple,) = simplify_polygon(raw, epsilon=0.15)
    assert count_vertices(raw) > 500
    assert count_vertices(simple) == 4
    assert simple.area == pytest.approx(raw.area, rel=0.01)


# --- end to end -------------------------------------------------------------

def test_vertex_reduction_ratio(sample_result):
    m = sample_result.metrics
    assert m.input_vertices > 2000
    assert m.output_vertices <= 30
    assert m.compression_pct > 98.0


def test_topology_valid_and_courtyard_preserved(sample_result):
    polys = sample_result.polygons
    assert len(polys) == 1, "canopy gaps should be bridged into one footprint"
    (roof,) = polys
    assert roof.is_valid
    assert len(roof.interiors) == 1, "courtyard kept, shadow holes filled"


def test_iou_fidelity(sample_result):
    assert sample_result.metrics.iou > 0.99


def test_geojson_winding_and_schema(sample_result):
    fc = sample_result.feature_collection
    assert fc["type"] == "FeatureCollection"
    geom = fc["features"][0]["geometry"]
    # RFC 7946: exterior counter-clockwise, holes clockwise
    assert LinearRing(geom["coordinates"][0]).is_ccw
    assert not LinearRing(geom["coordinates"][1]).is_ccw


def test_empty_mask():
    result = run(np.zeros((64, 64), np.uint8))
    assert result.polygons == []
    assert result.metrics.iou == 1.0


def test_deterministic(sample_result):
    cfg = PipelineConfig(epsilon=0.2, transform=AffineTransform(pixel_size=GSD))
    again = run(make_mask(), cfg)
    assert again.polygons[0].equals_exact(sample_result.polygons[0], 1e-9)


def test_cli_writes_geojson(tmp_path):
    src = tmp_path / "mask.png"
    out = tmp_path / "out.geojson"
    cv2.imwrite(str(src), make_mask())
    code = cli.main([str(src), "-o", str(out), "--pixel-size", str(GSD), "--epsilon", "0.2", "-q"])
    assert code == 0
    data = json.loads(out.read_text())
    assert data["metrics"]["output_vertices"] <= 30
    assert len(data["features"]) == 1


def test_cli_missing_file(tmp_path):
    assert cli.main([str(tmp_path / "nope.png"), "-q"]) == 1
