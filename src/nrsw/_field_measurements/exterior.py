"""Check sampled image blocks outside the registered document."""

import cv2
import numpy as np


def _exterior_grid_positions(height, width, quad):
    if min(height, width) < 8 or quad is None:
        return
    points = np.asarray(quad, dtype=np.float32)
    if points.shape != (4, 2) or not np.isfinite(points).all():
        return
    left, top = points.min(axis=0) - 8
    right, bottom = points.max(axis=0) + 8
    for oy in sorted({0, height % 8}):
        ny = (height - oy) // 8
        yy = oy + 8 * np.linspace(0, ny - 1, min(80, ny), dtype=int)
        for ox in sorted({0, width % 8}):
            nx = (width - ox) // 8
            xx = ox + 8 * np.linspace(0, nx - 1, min(80, nx), dtype=int)
            y, x = np.meshgrid(yy, xx, indexing="ij")
            external = (x < left) | (x > right) | (y < top) | (y > bottom)
            yield y[external], x[external]


def exterior_support(rgb, quad):
    """Require enough textured, non-clipped external blocks at every candidate grid origin."""
    rgb = np.asarray(rgb)
    if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.dtype != np.uint8:
        raise ValueError("Expected a decoded uint8 RGB image")
    offsets = np.arange(8)
    positions = list(_exterior_grid_positions(*rgb.shape[:2], quad))
    if not positions or any(len(y) < 192 for y, _ in positions):
        return False
    for y, x in positions:
        tiles = rgb[
            y[:, None, None] + offsets[None, :, None],
            x[:, None, None] + offsets[None, None, :],
        ]
        luminance = cv2.cvtColor(tiles.reshape(-1, 8, 3), cv2.COLOR_RGB2YCrCb)[
            :, :, 0
        ].reshape(-1, 64)
        dark = luminance.min(axis=1)
        light = luminance.max(axis=1)
        textured = (dark >= 4) & (light <= 251) & (light.astype(np.int16) - dark >= 10)
        if np.count_nonzero(textured) < 96:
            return False
    return True
