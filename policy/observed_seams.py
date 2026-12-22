"""Conservative splitting of wide top surfaces using observed depth valleys.

All coordinates are in metres in the measured source-box frame.  Missing top
points are not evidence of a seam. A split requires actual lower returns
bracketed by top surfaces on both sides in independent calibrated views.
"""

from itertools import combinations

import numpy as np
from scipy.spatial import cKDTree


def _valleys(frame, box, face, lo, hi, top, height):
    """Project depth returns onto the top plane, preserving the viewing ray."""
    pose = frame.world_from_optical
    origin = (pose[:3, 3] - box.position) @ box.rotation
    if origin[2] <= top + 0.005 or len(face) < 80:
        return None
    ray_matrix = np.linalg.inv(frame.intrinsic).T @ pose[:3, :3].T @ box.rotation
    # Evaluate box-frame z first to avoid building a second full XYZ image.
    depth = frame.depth_m
    rows, cols = depth.shape
    dz = (
        (np.arange(cols) + 0.5) * ray_matrix[0, 2]
        + (np.arange(rows)[:, None] + 0.5) * ray_matrix[1, 2]
        + ray_matrix[2, 2]
    )
    z = origin[2] + depth * dz
    v, u = np.nonzero(
        (dz < -1e-5)
        & (depth > 0.0)
        & np.isfinite(depth)
        & (z < top - 0.0022)
        & (z >= top - height - 0.004)
    )
    if not len(v):
        return None
    rays = np.c_[u + 0.5, v + 0.5, np.ones(len(u))] @ ray_matrix
    xy = origin[:2] + rays[:, :2] * ((top - origin[2]) / rays[:, 2:3])
    xy = xy[
        (xy[:, 0] > lo + 0.004)
        & (xy[:, 0] < hi - 0.004)
        & (xy[:, 1] > face[:, 1].min())
        & (xy[:, 1] < face[:, 1].max())
    ]
    if not len(xy):
        return None
    # Require top evidence both immediately beside and farther from the drop
    # at the same longitudinal position. This excludes most gaps between rows.
    above = face[np.abs(face[:, 2] - top) < 0.0018]
    if len(above) < 80:
        return None
    projected = origin[:2] + (above[:, :2] - origin[:2]) * (
        (top - origin[2]) / (above[:, 2:3] - origin[2])
    )
    scale = np.array([0.0009, 0.00055])
    tree = cKDTree(projected / scale)
    # On a transverse row gap a lower ray can have nearby top samples only
    # ahead or only behind. Require support on BOTH sides of y at each lip.
    for offset in (
        (-0.0013, -0.00055),
        (-0.0013, 0.00055),
        (0.0013, -0.00055),
        (0.0013, 0.00055),
        (-0.0035, 0.0),
        (0.0035, 0.0),
    ):
        distance, _ = tree.query((xy + offset) / scale, distance_upper_bound=1.0)
        xy = xy[np.isfinite(distance)]
        if not len(xy):
            return None
    return origin, xy


def _seams(evidence, half_y):
    """Match observations by both x and y before grouping longitudinal seams."""
    matches = []
    scale = np.array([0.0009, 0.0012])
    for a, b in combinations(evidence, 2):
        ca, pa = evidence[a]
        cb, pb = evidence[b]
        if np.linalg.norm(ca - cb) < 0.005:
            continue
        d, idx = cKDTree(pb / scale).query(pa / scale, distance_upper_bound=1.0)
        ok = np.isfinite(d)
        if not ok.any():
            continue
        xa, xb = pa[ok], pb[idx[ok]]
        # A single transverse sampling stripe cannot establish a longitudinal
        # division. Require repeated support in separated row bands in both views.
        order = np.argsort(xa[:, 0] + xb[:, 0])
        x = 0.5 * (xa[order, 0] + xb[order, 0])
        for group in np.split(order, np.flatnonzero(np.diff(x) > 0.0009) + 1):
            if len(group) < 2 or min(np.ptp(p[group, 1]) for p in (xa, xb)) < 1.5 * half_y:
                continue
            xx = np.r_[xa[group, 0], xb[group, 0]]
            if np.ptp(xx) <= 0.0025:
                matches.append(float(np.median(xx)))
    if not matches:
        return []
    matches = np.sort(matches)
    return [
        float(np.median(group))
        for group in np.split(matches, np.flatnonzero(np.diff(matches) > 0.0015) + 1)
    ]


def split_span(cloud, lo, hi, half, *, views=None, box=None, top=None):
    """Return complete measured subspans or [] if any boundary lacks support.

    cloud is an N x 4 array of top samples (x, y, z, camera index).
    half gives the nominal cookie half sizes. Width is a post-fit check only.
    top, if supplied, is the observed upper surface z in the box frame.
    """
    width = 2 * half[0]
    if views is None or box is None or hi - lo <= 1.09 * width:
        return []
    cloud = np.asarray(cloud)
    pts = cloud[(cloud[:, 0] >= lo) & (cloud[:, 0] < hi) & np.isfinite(cloud).all(1)]
    if len(pts) < 160 or len(np.unique(pts[:, 3])) < 2:
        return []
    if top is None:
        top = float(np.quantile(pts[:, 2], 0.97))
    evidence = {}
    for i, frame in enumerate(views.frames):
        obs = _valleys(frame, box, pts[pts[:, 3] == i], lo, hi, top, 2 * half[2])
        if obs is not None:
            evidence[i] = obs
    seams = _seams(evidence, half[1])
    if not seams:
        return []
    result = []
    for left, right in zip([lo, *seams], [*seams, hi]):
        part = pts[(pts[:, 0] >= left) & (pts[:, 0] < right)]
        if len(part) < 80:
            return []
        x0, x1 = np.quantile(part[:, 0], [0.005, 0.995])
        if not 0.90 * width < x1 - x0 < 1.09 * width:
            return []
        if x0 - left > 0.002 or right - x1 > 0.002:
            return []
        votes = []
        for i in evidence:
            xs = part[part[:, 3] == i, 0]
            if len(xs) < 40:
                continue
            a, b = np.quantile(xs, [0.005, 0.995])
            if 0.88 * width < b - a < 1.09 * width and a - left < 0.002 and right - b < 0.002:
                votes.append((float((a + b) / 2), int(i)))
        if not any(
            np.linalg.norm(evidence[a][0] - evidence[b][0]) >= 0.005
            for (_, a), (_, b) in combinations(votes, 2)
        ):
            return []
        xs = np.array([v[0] for v in votes])
        if np.ptp(xs) > 0.002:
            return []
        result.append(
            {
                "x_m": float(np.median(xs)),
                "width_mm": float((x1 - x0) * 1000),
                "lo_mm": float(x0 * 1000),
                "hi_mm": float(x1 * 1000),
                "spread_mm": float(np.ptp(xs) * 1000),
                "votes": votes,
                "samples": len(part),
            }
        )
    return result
