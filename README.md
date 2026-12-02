# Aerial Surface Segmentation & Polygon Cleanup Pipeline

Turns noisy binary segmentation masks from overhead imagery (roofs, driveways,
landscaped beds) into clean, low-vertex GeoJSON polygons that CAD and
property-takeoff tools can use.

**Stack:** Python 3.11+, OpenCV, NumPy, Shapely, GeoJSON, Pytest

## The problem

Pixel masks from segmentation models have two structural artifacts:

1. **Staircase edges.** Any edge that isn't aligned to the pixel grid becomes
   a run of one-pixel steps. Vectorized directly, a simple rotated roof
   comes out with thousands of vertices.
2. **Fragmentation.** Overhanging tree branches and hard shadows punch thin
   gaps and small holes into surfaces, splitting one roof into several
   pieces or peppering it with fake courtyards.

This pipeline fixes both, so one roof comes out as one valid polygon with a
few vertices.

## Pipeline

```
mask.png ─▶ morphology ─▶ vectorizer ─▶ simplifier ─▶ exporter ─▶ output.geojson
            close gaps     contours +    repair +      validate,
            drop speckles  hierarchy     RDP +         wind, IoU,
            fill holes     affine map    collinear     metrics
```

| Module | Responsibility |
|---|---|
| [`src/morphology.py`](src/morphology.py) | Elliptical `MORPH_CLOSE` to bridge branch gaps; `connectedComponentsWithStats` to drop speckles below a minimum area; fills interior holes below a size threshold while keeping real cutouts |
| [`src/vectorizer.py`](src/vectorizer.py) | `findContours(RETR_CCOMP, CHAIN_APPROX_NONE)` to separate exteriors from holes; maps pixel coordinates into ground coordinates with an affine transform |
| [`src/simplifier.py`](src/simplifier.py) | `buffer(0)` repair for self-touching rings, `simplify(epsilon, preserve_topology=True)`, then removal of near-collinear vertices |
| [`src/exporter.py`](src/exporter.py) | RFC 7946 ring winding, rejection of invalid geometry, rasterized IoU, `RunMetrics` |
| [`src/pipeline.py`](src/pipeline.py) | Orchestration and telemetry |
| [`cli.py`](cli.py) | Argparse entry point |

## Key engineering decisions

**Gap bridging before vectorizing.** Closing with an elliptical kernel
(default 7 px) reconnects surfaces split by 3–4 px branch shadows without
squaring off real corners the way a rectangular kernel would. The mask is
padded before closing so shapes touching the image edge don't get eroded.

**Holes are filtered by size.** Holes below `--max-hole-area` (ground
units²) are treated as shadow dropouts and filled. Larger ones, such as
courtyards and planter islands, are kept as polygon interiors. Background
regions touching the image border are never treated as holes.

**Hierarchy-aware contours.** `RETR_CCOMP` gives a two-level tree: outer
boundaries and their holes. An island inside a courtyard comes back as a new
outer boundary, so nesting of any depth is handled.

**Topology-preserving simplification in ground units.** `epsilon` is a
distance in ground units (for example metres), so the same setting behaves
the same at any image resolution. `preserve_topology=True` stops holes from
escaping their shell. A collinear pass afterwards removes vertices RDP leaves
on nearly straight edges.

**Measurable fidelity.** Every run rasterizes the output polygons back onto
the source grid and reports Intersection-over-Union against the cleaned
mask, so tuning parameters is a measurement rather than a judgement call.

## Results on the sample

`samples/raw_mask_01.png` is a synthetic 1000×1000 mask at 3 cm GSD: an
L-shaped roof rotated 17° with a courtyard, three branch strokes cutting
across it, four shadow holes, edge jitter and 40 background speckles. You
can regenerate it with `samples/generate_sample.py`.

| `--epsilon` (m) | Input vertices | Output vertices | Reduction | IoU | Time |
|---|---|---|---|---|---|
| 0.10 | 2,743 | 23 | 99.2% | 0.9947 | ~9 ms |
| 0.15 | 2,743 | 13 | 99.5% | 0.9928 | ~9 ms |
| 0.20 | 2,743 | 13 | 99.5% | 0.9928 | ~9 ms |
| 0.30 | 2,743 | 10 | 99.6% | 0.9934 | ~9 ms |

At 0.30 m the output is the ideal 10 vertices (6-vertex L-shaped shell plus a
4-vertex courtyard). Every run produces a single valid polygon: the branch
gaps are bridged, the shadow holes and speckles are gone, and the courtyard
is kept. Timings are from an Apple Silicon laptop.

## Usage

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python cli.py samples/raw_mask_01.png -o samples/output_01.geojson \
    --pixel-size 0.03 --epsilon 0.2
# vertices 2743 -> 13 (99.5% reduction) | IoU 0.9928 | 1 polygon(s) | 8.7 ms
```

| Flag | Default | Meaning |
|---|---|---|
| `--epsilon` | 0.2 | RDP tolerance, ground units |
| `--min-area` | 1.0 | Drop blobs/polygons smaller than this, ground units² |
| `--max-hole-area` | 4.0 | Fill holes up to this size, ground units² |
| `--kernel-size` | 7 | Closing kernel diameter, pixels |
| `--collinear-tol` | 2.0 | Merge edges whose turn angle is below this, degrees |
| `--pixel-size` | 0.05 | Ground sampling distance |
| `--origin X Y` | 0 0 | Ground coordinate of the image's top-left corner |
| `--crs` | – | CRS name written to the output, e.g. `EPSG:32617` |
| `--metrics-json` | off | Print metrics as JSON instead of a log line |

### As a library

```python
from src import AffineTransform, PipelineConfig, run
import cv2

mask = cv2.imread("mask.png", cv2.IMREAD_GRAYSCALE)
cfg = PipelineConfig(
    epsilon=0.2,
    transform=AffineTransform(origin_x=500000, origin_y=4100000, pixel_size=0.05),
    crs_name="EPSG:32617",
)
result = run(mask, cfg)
result.polygons            # list[shapely.Polygon]
result.metrics.iou         # 0.99...
result.feature_collection  # GeoJSON dict
```

## Output format

A GeoJSON `FeatureCollection`. Exterior rings are counter-clockwise and holes
clockwise, as RFC 7946 requires. Each feature carries `area`, `perimeter`,
`vertices` and `holes`. The collection also carries a `metrics` object, plus
a `crs` member when `--crs` is given.

Coordinates are in whatever ground system the affine transform defines,
usually a projected CRS in metres. RFC 7946 assumes WGS84, so reproject the
output (for example with `ogr2ogr`) if a consumer needs strict lon/lat.

## Tests

```bash
pytest -q
```

17 tests cover:

- gap bridging, speckle removal, and hole filling versus courtyard retention
- contour hierarchy and the affine transform round trip
- `buffer(0)` repair and collinear cleanup
- a rotated rectangle collapsing to exactly 4 vertices
- end to end on the sample: more than 98% vertex reduction, IoU above 0.99, one valid polygon with its courtyard
- GeoJSON winding, determinism, empty input, and the CLI
