"""Choose physical views from gaps in current RGB-D evidence.

Only compact measurements from an actual source-view request survive a wrist
move. They may corroborate a new full-width observation, never supply xyz,
an instance, or a free-space certificate by themselves.
"""

from collections import defaultdict

import numpy as np
from a3_batch_skills.visual_goals import floor_visibility, rectangle_samples


def _rows(scene):
    b = scene.source_box
    rows = defaultdict(list)
    for obj in scene.source_cookies:
        if obj.column is not None:
            rows[int(obj.column)].append((obj.position - b.position) @ b.rotation)
    return {k: np.array(sorted(v, key=lambda p: p[1])) for k, v in rows.items()}


def remember(packet, scene, fits, batch):
    b = scene.source_box
    points = _rows(scene)
    poses = [f.world_from_optical[:3, 3].copy() for f in packet.rgbd.frames]
    trusted = []
    for fit in fits:
        if fit.get("prior_support") or "outer_anchor" in fit or len(fit["votes"]) < 2:
            continue
        matches = [k for k, xyz in points.items() if abs(np.median(xyz[:, 0]) - fit["x_m"]) < 0.002]
        if len(matches) != 1:
            continue
        key = matches[0]
        trusted.append(
            {
                "column": key,
                "x": fit["x_m"],
                "width": fit["width_mm"],
                "yz": points[key][:, 1:].copy(),
                "views": [poses[i] for _, i in fit["votes"]],
            }
        )
    return {
        "time": float(packet.timestamp),
        "batch": batch,
        "position": b.position.copy(),
        "rotation": b.rotation.copy(),
        "trusted": trusted,
    }


def corroborate(packet, scene, previous, batch, spans):
    """Use fresh x only. Refuse handoffs between changed rows, boxes or batches."""
    if (
        not previous
        or previous["batch"] != batch
        or not 0 < packet.timestamp - previous["time"] <= 12
    ):
        return spans
    b = scene.source_box
    if (
        np.linalg.norm(b.position - previous["position"]) > 0.0015
        or np.linalg.norm(b.rotation - previous["rotation"]) > 0.022
    ):
        return spans
    current = _rows(scene)
    accepted, rejected = list(spans[0]), []
    for part in spans[1]:
        if part["reason"] != "insufficient_or_disagreeing_views" or len(part["votes"]) != 1:
            rejected.append(part)
            continue
        x, camera = part["votes"][0]
        origin = packet.rgbd.frames[camera].world_from_optical[:3, 3]
        matches = []
        for old in previous["trusted"]:
            group = current.get(old["column"])
            if group is None or len(group) != len(old["yz"]):
                continue
            if np.max(np.abs(group[:, 1:] - old["yz"])) > 0.0015:
                continue
            if abs(old["x"] - x) > 0.00125 or abs(old["width"] - part["width_mm"]) > 1.5:
                continue
            if abs((part["lo_mm"] + part["hi_mm"]) * 0.5 - x * 1000) > 1:
                continue
            if any(np.linalg.norm(origin - p) > 0.01 for p in old["views"]):
                matches.append(old)
        if len(matches) != 1:
            rejected.append(part)
            continue
        old = matches[0]
        accepted.append(
            dict(
                part, x_m=x, prior_support=old["column"], spread_mm=float(abs(x - old["x"]) * 1000)
            )
        )
    return accepted, rejected


def focus(packet, scene, spec, unknown, dense, attempt):
    """Prioritize blocked entry rays, then unmeasured lateral boundaries.

    Candidate points describe where to look, not where to place the gripper.
    The regular view planner checks IK and visibility at the requested pose.
    """
    b = scene.source_box
    half = np.asarray(spec["cookie_half_size"])
    floor = spec["source_floor_top_offset_m"]
    choices = []
    for k, row in _rows(scene).items():
        x = float(np.median(row[:, 0]))
        ends = [
            (-b.inner_half_size[1] + 0.001, row[0, 1] - half[1] - 0.0007),
            (row[-1, 1] + half[1] + 0.0007, b.inner_half_size[1] - 0.001),
        ]
        for end, (lo, hi) in enumerate(ends):
            if hi <= lo:
                continue
            samples = rectangle_samples([x - 0.018, lo], [x + 0.018, hi])
            visible = floor_visibility(packet.rgbd, b, samples, floor, return_mask=True)
            fraction = float(visible.mean())
            unresolved = str(k) in unknown
            if fraction >= 0.90 and not unresolved:
                continue
            if unresolved and fraction >= 0.90:
                point = np.array([x, row[-1 if end else 0, 1]])
                reason = "column_boundary"
            else:
                point = np.mean(samples[~visible], axis=0)
                reason = "entry_floor"
            # Keep both trays in reach of the observation. A far-side view
            # can hide the near rim behind the wrist even when the ROI fits.
            world = b.position[:2] + b.rotation[:2, :2] @ point
            distance = float(np.linalg.norm(world - scene.target_box.position[:2]))
            rank = (
                int(unresolved),
                distance - 0.055 * min(fraction, 0.90),
                -min(len(row), 10),
                k,
                end,
            )
            choices.append(
                (
                    rank,
                    point,
                    {
                        "reason": reason,
                        "column": k,
                        "end": end,
                        "floor_fraction": round(fraction, 4),
                    },
                )
            )
    for item in dense:
        if not item.get("needs_view") or item.get("focus_xy_m") is None:
            continue
        point = np.asarray(item["focus_xy_m"], float)
        if (
            point.shape == (2,)
            and np.all(np.isfinite(point))
            and np.all(abs(point) < b.inner_half_size)
        ):
            reason = "missing_count" if item.get("reason") == "missing_count" else "unresolved_seam"
            if reason == "unresolved_seam" and "extent_m" in item:
                # Aim across the span from the opposite side of the front
                # camera. Looking straight down its center reveals no parallax.
                left, right = item["extent_m"]
                mid = (left + right) / 2
                origins = item.get("view_x_m", {})
                front = origins.get("0", origins.get("1", mid))
                direction = -1.0 if front >= mid else 1.0
                if attempt:
                    direction *= -1.0
                point = point.copy()
                point[0] = np.clip(
                    mid + direction * 0.4 * (right - left),
                    -b.inner_half_size[0] + 0.010,
                    b.inner_half_size[0] - 0.010,
                )
                # The same wrist image should expose the insertion side.
                toward = (scene.target_box.position - b.position) @ b.rotation[:, 1]
                point[1] = np.copysign(max(0.0, b.inner_half_size[1] - 0.012), toward)
            choices.append(((0, -1.0, 0, 0, 0), point, {"reason": reason}))
    if not choices:
        return None
    choices.sort(key=lambda c: c[0])
    # A second request should examine a different region when possible.
    first = choices[0][1]
    options = [c for c in choices if np.linalg.norm(c[1] - first) > 0.025]
    # A seam request has already switched sides above. Do not replace it
    # with a different column or a generic entry-floor observation.
    alternate = bool(attempt and choices[0][2]["reason"] != "unresolved_seam")
    chosen_rank, point, detail = options[0] if alternate and options else choices[0]
    if not attempt and detail["reason"] == "entry_floor":
        # Cover the spread of the missing entry rays on that side instead
        # of centering the wrist on the most extreme object of a long row.
        same_side = [
            xy
            for rank, xy, d in choices
            if d["reason"] == "entry_floor"
            and d["end"] == detail["end"]
            and rank[0] == chosen_rank[0]
        ]
        if len(same_side) > 1:
            xy = np.asarray(same_side)
            point = (xy.min(0) + xy.max(0)) / 2.0
            detail = dict(detail, shared_entries=len(same_side))
    if alternate and not options:
        point = point + [-0.018 if point[0] > 0 else 0.018, 0.0]
    center = b.position[:2] + b.rotation[:2, :2] @ point
    return center, dict(detail, local_xy_mm=np.round(1000 * point, 2).tolist())
