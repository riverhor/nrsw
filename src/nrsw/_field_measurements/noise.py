"""Local attenuation and compression-residual maps on the native pixel grid."""

import cv2
import numpy as np
from scipy.fft import idctn

from .compression import background_sample, block_view, coefficients, steps


def smooth(values, width):
    return cv2.boxFilter(
        values, -1, (width, width), normalize=True, borderType=cv2.BORDER_REFLECT
    )


def edge_powers(channel):
    line = np.array([[-1.0, 0.0, 1.0]], np.float32)
    third = np.array([[-1.0, 3.0, -3.0, 1.0]], np.float32)
    mixed = np.array([[1.0, -1.0], [-1.0, 1.0]], np.float32)

    def power(kernel):
        u = cv2.filter2D(channel, cv2.CV_32F, kernel)
        return u * u

    extract = lambda image: smooth(image, 9)[4::8, 4::8].copy()
    first = extract(power(line) + power(line.T))
    fine = extract(power(third) + power(third.T))
    crossed = extract(power(mixed))
    return first, fine, crossed


def local_attenuation(first, fine):
    # Use a fixed noise floor of one digital level, squared.
    activity = np.log1p(first)
    ratios = np.log((1.0 + fine) / (1.0 + first))
    edges = np.unique(np.percentile(activity, [25, 50, 75]))
    group = np.digitize(activity, edges)
    departure = np.zeros_like(ratios)
    for level in range(len(edges) + 1):
        included = group == level
        if not included.any():
            continue
        mass = smooth(included.astype(np.float32), 9)
        total = smooth(np.where(included, ratios, 0), 9)
        keep = included & (mass >= 4 / 81)
        departure[keep] = total[keep] / mass[keep] - ratios[keep]
    scale = max(
        float(np.median(np.abs(departure - np.median(departure)))) * 1.4826, 0.05
    )
    return np.maximum(departure / scale, 0)


def coding_measures(c, q):
    active = q > 0
    if not active.any():
        q = np.ones(64, np.float32)
        active = np.arange(64) != 0
    difference = np.zeros_like(c)
    difference[..., active] = c[..., active] - q[active] * np.rint(
        c[..., active] / q[active]
    )
    energy = np.sqrt(np.mean(np.square(difference[..., active]), axis=-1))
    shape = c.shape[:-1] + (8, 8)
    spatial = idctn(difference.reshape(shape), axes=(-1, -2), norm="ortho", workers=1)
    excursion = np.mean(np.maximum(np.abs(spatial) - 0.5, 0), axis=(-1, -2))
    return energy, excursion


def maps(rgb, quad):
    y_all = cv2.cvtColor(rgb, cv2.COLOR_RGB2YCrCb)[:, :, 0].copy()
    h, w = y_all.shape
    phases = [(ox, oy) for oy in sorted({0, h % 8}) for ox in sorted({0, w % 8})]
    candidates = [background_sample(y_all, quad, x, y) for x, y in phases]
    selected = int(np.argmax([a for _, a in candidates]))
    ox, oy = phases[selected]
    bg = candidates[selected][0]
    q = steps(bg)
    low = np.maximum(0, np.floor((quad.min(0) - [ox, oy]) / 8).astype(int) - 2)
    high = np.minimum(
        [(w - ox) // 8, (h - oy) // 8],
        np.ceil((quad.max(0) - [ox, oy]) / 8).astype(int) + 2,
    )
    xmin, ymin = low * 8 + [ox, oy]
    xmax, ymax = high * 8 + [ox, oy]
    y = y_all[ymin:ymax, xmin:xmax]
    colour = rgb[ymin:ymax, xmin:xmax].astype(np.float32)
    result = []
    for channel in (
        y.astype(np.float32),
        colour[:, :, 0] - colour[:, :, 1],
        colour[:, :, 2] - colour[:, :, 1],
    ):
        first, fine, mixed = edge_powers(channel)
        result += [local_attenuation(first, fine), local_attenuation(first, mixed)]
    c = coefficients(block_view(y, 0, 0))
    baseline = coding_measures(bg, q)
    for value, normal, floor in zip(
        coding_measures(c, q), baseline, (0.015, 0.001), strict=True
    ):
        center = np.median(normal)
        scale = max(float(np.median(np.abs(normal - center))) * 1.4826, floor)
        z = cv2.blur((value - center) / scale, (2, 2))
        result += [np.maximum(0, z), np.maximum(0, -z)]
    return np.asarray(result), int(xmin), int(ymin)
