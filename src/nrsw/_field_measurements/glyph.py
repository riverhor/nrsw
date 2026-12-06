"""Within-image repeat evidence from non-overlapping, scale-normalized glyph regions."""

import cv2
import numpy as np

FEATURE_NAMES = (
    "shape_times_texture_agreement",
    "normalized_shape_correlation",
    "quiet_luma_correlation",
    "quiet_opponent_correlation",
    "quiet_fraction",
    "maximum_alternative_joint",
    "first_minus_alternative",
    "runner_up_target_joint",
)
S = 20


def components(gray):
    """Size bounds refer to the canonical 1024-pixel-wide document."""
    mask = cv2.adaptiveThreshold(
        gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 25, 7
    )
    _, _, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    x, y, w, h, ink = stats[1:].T
    good = (
        (h >= 7)
        & (h <= 44)
        & (w >= 3)
        & (w <= 1.6 * h)
        & (w >= 0.12 * h)
        & (ink >= 12)
        & (ink >= 0.10 * w * h)
        & (ink <= 0.89 * w * h)
    )
    good &= (
        (x > 1) & (y > 1) & (x + w < gray.shape[1] - 1) & (y + h < gray.shape[0] - 1)
    )
    return stats[1:][good, :4]


def patch_features(patch):
    rgb = cv2.resize(patch, (S, S), interpolation=cv2.INTER_LINEAR).astype(np.float32)
    y = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    smooth = cv2.GaussianBlur(y, (5, 5), 1.1)
    ds = cv2.resize(smooth, (12, 12), interpolation=cv2.INTER_AREA).ravel()
    ds -= ds.mean()
    ds /= max(1.0e-8, np.linalg.norm(ds))
    opp = rgb[:, :, 0:2] - rgb[:, :, 1:3]
    ry = y - smooth
    rc = opp - cv2.GaussianBlur(opp, (5, 5), 1.1)
    dx = cv2.Sobel(smooth, cv2.CV_32F, 1, 0, ksize=3)
    dy = cv2.Sobel(smooth, cv2.CV_32F, 0, 1, ksize=3)
    slope = (dx * dx + dy * dy)[2:-2, 2:-2]
    quiet = slope <= np.median(slope)
    return ds, ry[2:-2, 2:-2].ravel(), rc[2:-2, 2:-2].reshape(-1, 2), quiet.ravel()


def masked_corr(a, b, m):
    # Each row/channel has its own centring and scale on the same quiet pixels.
    m = m[:, :, None].astype(np.float32)
    n = np.maximum(1, m.sum(axis=1))
    a = (a - (a * m).sum(axis=1)[:, None, :] / n[:, None, :]) * m
    b = (b - (b * m).sum(axis=1)[:, None, :] / n[:, None, :]) * m
    stda = np.sqrt((a * a).sum(axis=1))
    stdb = np.sqrt((b * b).sum(axis=1))
    sufficient = (stda >= 0.5 * np.sqrt(n)) & (stdb >= 0.5 * np.sqrt(n))
    ratio = np.divide(
        (a * b).sum(axis=1), stda * stdb, out=np.zeros_like(stda), where=sufficient
    )
    active = sufficient.sum(axis=1)
    return ratio.sum(axis=1) / np.maximum(1, active), active


def match_glyphs(rgb):
    boxes = components(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY))
    n = len(boxes)
    pair_features = np.zeros((n, 7), np.float32)
    partners = np.full(n, -1, np.int32)
    if n < 2:
        return boxes, pair_features, partners
    rows = [patch_features(rgb[y : y + h, x : x + w]) for x, y, w, h in boxes]
    shape, ry, rc, quiet = map(np.stack, zip(*rows))
    x, y, w, h = boxes.T
    for start in range(0, n, 100):
        end = min(n, start + 100)
        indices = np.arange(start, end)
        similarities = shape[start:end] @ shape.T
        overlap = (x[indices, None] < x + w) & (x[indices, None] + w[indices, None] > x)
        overlap &= (y[indices, None] < y + h) & (
            y[indices, None] + h[indices, None] > y
        )
        consistent = (w[indices, None] >= 0.55 * w) & (w[indices, None] <= w / 0.55)
        consistent &= (h[indices, None] >= 0.55 * h) & (h[indices, None] <= h / 0.55)
        similarities[overlap | ~consistent] = -2
        k = min(6, n)
        js = np.argpartition(similarities, -k, axis=1)[:, -k:]
        ii = np.repeat(indices, k)
        jj = js.ravel()
        sc = similarities[np.repeat(np.arange(end - start), k), jj]
        keep = sc >= 0.65
        ii, jj, sc = ii[keep], jj[keep], sc[keep]
        if not len(ii):
            continue
        m = quiet[ii] & quiet[jj]
        ly, ya = masked_corr(ry[ii, :, None], ry[jj, :, None], m)
        co, ca = masked_corr(rc[ii], rc[jj], m)
        usable = (m.sum(1) >= 48) & (ya > 0) & (ca > 0)
        if not np.any(usable):
            continue
        joint = (
            np.maximum(sc - 0.65, 0)
            / 0.35
            * np.sqrt(np.maximum(ly, 0) * np.maximum(co, 0))
        )
        order = np.lexsort((jj, -sc, -joint, ii))
        order = order[usable[order]]
        ii, jj = ii[order], jj[order]
        for k0, k1 in zip(
            np.r_[0, np.flatnonzero(np.diff(ii)) + 1],
            np.r_[np.flatnonzero(np.diff(ii)) + 1, len(ii)],
        ):
            if k1 == k0:
                continue
            idx = order[k0]
            alt = joint[order[k0 + 1]] if k0 + 1 < k1 else 0.0
            target = ii[k0]
            partners[target] = jj[k0]
            pair_features[target] = [
                joint[idx],
                sc[idx],
                ly[idx],
                co[idx],
                m[idx].mean(),
                alt,
                joint[idx] - alt,
            ]
    return boxes, pair_features, partners


def field_measurements(boxes, features, partners, field_rows):
    result = np.zeros((*field_rows.shape[:2], len(FEATURE_NAMES)), np.float32)
    valid = np.zeros(field_rows.shape[:2], bool)
    gated = valid.copy()
    n = np.zeros(field_rows.shape[:2], np.int16)
    best_boxes = np.full((*field_rows.shape[:2], 2, 4), -1, np.int16)
    if len(boxes) == 0:
        return result, valid, gated, n, best_boxes
    p = boxes[:, :2] + 0.5 * boxes[:, 2:]
    for f in range(len(field_rows)):
        for j, (x0, y0, x1, y1) in enumerate(field_rows[f]):
            eligible = np.flatnonzero(
                (p[:, 0] >= x0)
                & (p[:, 1] >= y0)
                & (p[:, 0] < x1)
                & (p[:, 1] < y1)
                & (partners >= 0)
            )
            n[f, j] = len(eligible)
            if len(eligible) == 0:
                continue
            order = eligible[np.argsort(-features[eligible, 0], kind="stable")]
            idx = order[0]
            top = features[idx]
            result[f, j, :7] = top
            result[f, j, 7] = features[order[1], 0] if len(order) > 1 else 0.0
            valid[f, j] = True
            gated[f, j] = bool(top[1] >= 0.85 and top[2] >= 0.35 and top[3] >= 0.35)
            best_boxes[f, j] = boxes[[idx, partners[idx]]]
    return result, valid, gated, n, best_boxes
