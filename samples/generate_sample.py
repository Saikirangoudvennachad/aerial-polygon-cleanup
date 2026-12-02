#!/usr/bin/env python3
"""Generate a synthetic noisy roof mask with the artifacts the pipeline targets.

The mask is a rotated L-shaped roof with a courtyard, rendered at 3 cm GSD
so the rotated edges become pixel staircases. On top of that it adds:

* thin branch strokes cutting across the roof (canopy occlusion gaps)
* small shadow dropouts inside the roof
* salt-noise speckles in the background
* one-pixel edge jitter

Run:  python samples/generate_sample.py  ->  samples/raw_mask_01.png
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np


def make_mask(size: int = 1000, angle_deg: float = 17.0, seed: int = 7) -> np.ndarray:
    rng = np.random.default_rng(seed)
    mask = np.zeros((size, size), dtype=np.uint8)

    # L-shaped footprint (pixel coords before rotation) + courtyard.
    shell = np.array([[200, 200], [780, 200], [780, 480], [500, 480], [500, 820], [200, 820]], float)
    court = np.array([[290, 300], [420, 300], [420, 400], [290, 400]], float)

    centre = np.array([size / 2, size / 2])
    t = np.deg2rad(angle_deg)
    rot = np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])

    def place(pts: np.ndarray) -> np.ndarray:
        return np.round((pts - centre) @ rot.T + centre).astype(np.int32)

    cv2.fillPoly(mask, [place(shell)], 255)
    cv2.fillPoly(mask, [place(court)], 0)

    # Canopy occlusion: thin dark branch strokes across the roof.
    for (x1, y1), (x2, y2) in [((600, 160), (680, 520)), ((150, 650), (560, 700)), ((420, 760), (470, 880))]:
        p1, p2 = place(np.array([[x1, y1], [x2, y2]], float))
        cv2.line(mask, tuple(map(int, p1)), tuple(map(int, p2)), 0, thickness=3)

    # Shadow dropouts: small interior holes.
    for cx, cy, r in [(650, 300, 9), (330, 600, 12), (380, 720, 7), (700, 420, 6)]:
        c = place(np.array([[cx, cy]], float))[0]
        cv2.circle(mask, tuple(map(int, c)), r, 0, -1)

    # Edge jitter: randomly flip boundary pixels.
    edges = cv2.Canny(mask, 50, 150) > 0
    flip = edges & (rng.random(mask.shape) < 0.25)
    mask[flip] = 255 - mask[flip]

    # Background speckles (false positives).
    for _ in range(40):
        x, y = rng.integers(0, size, 2)
        if mask[y, x] == 0:
            cv2.circle(mask, (int(x), int(y)), int(rng.integers(1, 5)), 255, -1)

    return mask


if __name__ == "__main__":
    out = Path(__file__).with_name("raw_mask_01.png")
    cv2.imwrite(str(out), make_mask())
    print(f"wrote {out}")
