"""Colour-map measurements on the native luminance block grid. No file metadata."""

import cv2
import numpy as np
from scipy.fft import dctn

STEP = np.arange(3, 65, dtype=np.float32)
ABS_COEFF = np.arange(2049, dtype=np.float32) * 0.25
ELIGIBLE = np.ascontiguousarray((ABS_COEFF[:, None] >= 0.60 * STEP).astype(np.float32))
PERIOD = np.ascontiguousarray(np.cos(2 * np.pi * ABS_COEFF[:, None] / STEP) * ELIGIBLE)
ORDER = np.add.outer(np.arange(8), np.arange(8)).ravel()
BANDS = tuple((ORDER >= lo) & (ORDER <= hi) for lo, hi in ((1, 3), (4, 6), (7, 14)))


def block_view(y, ox, oy):
    h = (y.shape[0] - oy) // 8
    w = (y.shape[1] - ox) // 8
    return y[oy : oy + h * 8, ox : ox + w * 8].reshape(h, 8, w, 8).transpose(0, 2, 1, 3)


def coefficients(blocks):
    return dctn(
        blocks.astype(np.float32), axes=(-2, -1), norm="ortho", workers=1
    ).reshape(*blocks.shape[:-2], 64)


def background_sample(y, quad, ox, oy):
    tiles = block_view(y, ox, oy)
    h, w = tiles.shape[:2]
    ys = np.linspace(0, h - 1, min(80, h), dtype=int)
    xs = np.linspace(0, w - 1, min(80, w), dtype=int)
    ii, jj = np.meshgrid(ys, xs, indexing="ij")
    x0, y0 = quad.min(axis=0) - 8
    x1, y1 = quad.max(axis=0) + 8
    outside = (
        (jj * 8 + ox < x0)
        | (jj * 8 + ox > x1)
        | (ii * 8 + oy < y0)
        | (ii * 8 + oy > y1)
    )
    if outside.sum() < 192:
        outside = np.ones_like(outside)
    sample = tiles[ii[outside], jj[outside]]
    dark = sample.min(axis=(1, 2))
    light = sample.max(axis=(1, 2))
    take = (dark >= 4) & (light <= 251) & ((light.astype(np.int16) - dark) >= 10)
    if take.sum() >= 96:
        sample = sample[take]
    coeff = coefficients(sample)
    # On the compression grid high-frequency coefficients accumulate near zero.
    aligned = np.mean(abs(coeff[:, ORDER >= 5]) < 0.65)
    return coeff, float(aligned)


def steps(bg):
    hists = []
    for column in abs(bg).T:
        ix = np.rint(column * 4).astype(np.int32)
        hists.append(np.bincount(ix[ix < 2049], minlength=2049))
    hist = np.asarray(hists, np.float32)
    n = hist @ ELIGIBLE
    alignment = (hist @ PERIOD) / np.maximum(n, 1)
    supported = (n >= max(32, 0.015 * len(bg))) & (alignment >= 0.68)
    q = np.max(np.where(supported, STEP, 0), axis=1)
    q[0] = 0
    return q


def band_values(c, q, residual):
    if residual:
        q0 = np.maximum(q, 1)
        c = c - q0 * np.rint(c / q0)
    energy = []
    for group in BANDS:
        mask = group if not residual else group & (q > 0)
        if residual and mask.sum() < 2:
            mask = q > 0
        if mask.any():
            e = np.sqrt(np.mean(c[..., mask] ** 2, axis=-1))
            energy.append(e if residual else np.log1p(e))
        else:
            energy.append(np.zeros(c.shape[:-1], np.float32))
    return np.stack(energy, axis=-1)


def colour(values, bg, residual):
    center = np.median(bg, axis=0)
    scale = np.maximum(
        1.4826 * np.median(abs(bg - center), axis=0), 0.18 if residual else 0.25
    )
    if residual:
        pixels = 255 * np.clip((values - center) / (8 * scale), 0, 1)
    else:
        pixels = 127.5 + 127.5 * np.tanh((values - center) / (3 * scale))
    return np.rint(pixels).astype(np.uint8)


def render(rgb, quad, size, modes=("texture", "residual")):
    y = cv2.cvtColor(rgb, cv2.COLOR_RGB2YCrCb)[:, :, 0].copy()
    h, w = y.shape
    phases = [(ox, oy) for oy in sorted({0, h % 8}) for ox in sorted({0, w % 8})]
    candidates = [background_sample(y, quad, ox, oy) for ox, oy in phases]
    chosen = int(np.argmax([value for _, value in candidates]))
    ox, oy = phases[chosen]
    bg, alignment = candidates[chosen]
    q = steps(bg)
    tiles = block_view(y, ox, oy)
    ny, nx = tiles.shape[:2]
    # Only blocks intersecting the registration need full-resolution measurement.
    low = np.maximum(0, np.floor((quad.min(axis=0) - [ox, oy]) / 8).astype(int) - 2)
    high = np.minimum(
        [nx, ny], np.ceil((quad.max(axis=0) - [ox, oy]) / 8).astype(int) + 2
    )
    left, top = low
    right, bottom = high
    assert right > left and bottom > top
    c = coefficients(tiles[top:bottom, left:right])
    width, height = size
    target = np.array(
        [[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]], np.float32
    )
    matrix = cv2.getPerspectiveTransform(quad.astype(np.float32), target)
    origin = np.array(
        [[8.0, 0, ox + 8 * left + 3.5], [0, 8.0, oy + 8 * top + 3.5], [0, 0, 1.0]]
    )
    images = {}
    for mode in modes:
        is_residual = mode == "residual"
        values = colour(
            band_values(c, q, is_residual), band_values(bg, q, is_residual), is_residual
        )
        images[mode] = cv2.warpPerspective(
            values,
            matrix @ origin,
            (width, height),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(0, 0, 0),
        )
    detail = dict(
        phase=[ox, oy],
        alignment=alignment,
        supported=int((q > 0).sum()),
        steps=q.astype(int).tolist(),
        background_blocks=len(bg),
    )
    return images, detail
