#!/usr/bin/env python3
"""Command-line entry point: binary mask PNG -> simplified GeoJSON."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

from src.pipeline import PipelineConfig, run_file
from src.vectorizer import AffineTransform


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="aerial-polygon-cleanup",
        description="Convert a noisy binary segmentation mask into clean, low-vertex GeoJSON polygons.",
    )
    p.add_argument("input", type=Path, help="binary mask image (PNG/TIFF, foreground > 127)")
    p.add_argument("-o", "--output", type=Path, help="output GeoJSON (default: <input>.geojson)")
    p.add_argument("--epsilon", type=float, default=0.2,
                   help="RDP simplification tolerance in ground units (default: 0.2)")
    p.add_argument("--min-area", type=float, default=1.0,
                   help="drop blobs/polygons smaller than this, ground units^2 (default: 1.0)")
    p.add_argument("--max-hole-area", type=float, default=4.0,
                   help="fill interior holes up to this size, ground units^2 (default: 4.0)")
    p.add_argument("--kernel-size", type=int, default=7,
                   help="morphological closing kernel diameter in pixels (default: 7)")
    p.add_argument("--collinear-tol", type=float, default=2.0,
                   help="merge edges whose turn angle is below this, degrees (default: 2.0)")
    p.add_argument("--pixel-size", type=float, default=0.05,
                   help="ground sampling distance per pixel (default: 0.05)")
    p.add_argument("--origin", type=float, nargs=2, metavar=("X", "Y"), default=(0.0, 0.0),
                   help="ground coordinate of the image's top-left corner (default: 0 0)")
    p.add_argument("--crs", default=None, help="CRS name to tag the output with, e.g. EPSG:32617")
    p.add_argument("--metrics-json", action="store_true",
                   help="print run metrics as JSON on stdout instead of a log line")
    p.add_argument("-q", "--quiet", action="store_true", help="suppress log output")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.WARNING if args.quiet or args.metrics_json else logging.INFO,
        format="%(message)s",
    )

    if args.kernel_size < 0 or args.epsilon < 0 or args.pixel_size <= 0:
        print("error: kernel-size and epsilon must be >= 0, pixel-size > 0", file=sys.stderr)
        return 2

    output = args.output or args.input.with_suffix(".geojson")
    config = PipelineConfig(
        epsilon=args.epsilon,
        min_area=args.min_area,
        max_hole_area=args.max_hole_area,
        kernel_size=args.kernel_size,
        collinear_tol_deg=args.collinear_tol,
        transform=AffineTransform(args.origin[0], args.origin[1], args.pixel_size),
        crs_name=args.crs,
    )

    try:
        result = run_file(args.input, output, config)
    except FileNotFoundError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1

    if args.metrics_json:
        print(json.dumps(result.metrics.as_dict(), indent=2))
    elif not args.quiet:
        logging.getLogger().info(f"wrote {output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
