"""Opt-in observed source coordinates for the variable-batch controller."""

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
from a3_batch_skills.rgbd import unproject
from observed_seams import split_span
from scipy import ndimage


def segments(views, box, spec, *, evidence=None):
    half = np.asarray(spec["cookie_half_size"])
    nominal = spec["source_floor_top_offset_m"] + 2 * half[2]
    allpoints = []
    for i, f in enumerate(views.frames):
        pts = (unproject(f) - box.position) @ box.rotation
        valid = (np.abs(pts[:, :, :2]) < box.inner_half_size).all(2)
        colored = (np.ptp(f.rgb, axis=2) > 40) & (f.rgb.max(2) > 45)
        if evidence is not None:
            from depth_surface import source_mask

            depth = source_mask(f, pts, box, spec)
            evidence["added_pixels"].append(int(np.sum(depth & ~colored)))
            # A proposal mask can hide the far shoulder in an oblique view.
            # Verify each proposed peak against that camera's original depth.
            evidence.setdefault("raw", []).append(
                pts[valid & (abs(pts[:, :, 2] - nominal) < 0.007)]
            )
            valid &= colored | depth
            evidence["clouds"].append(pts[valid & (abs(pts[:, :, 2] - nominal) < 0.007)])
        else:
            valid &= colored
        valid &= abs(pts[:, :, 2] - nominal) < 0.004
        part = pts[valid]
        if len(part) > 50:
            top = np.quantile(part[:, 2], 0.97)
            part = part[(part[:, 2] > top - 0.0018) & (part[:, 2] < top + 0.0008)]
            allpoints.append(np.c_[part, np.full(len(part), i)])
    if not allpoints or not any(len(p) for p in allpoints):
        return [], []
    cloud = np.concatenate(allpoints)
    step = 0.0007
    edges = np.arange(-box.inner_half_size[0], box.inner_half_size[0] + step, step)
    counts = np.histogram(cloud[:, 0], edges)[0]
    if not counts.any():
        return [], []
    occupied = counts >= max(3.0, np.quantile(counts[counts > 0], 0.65) * 0.08)
    # A missing top bin alone is not evidence of a gap.
    occupied = ndimage.binary_closing(occupied, structure=np.ones(2))
    found = []
    rejected = []
    for (s,) in ndimage.find_objects(ndimage.label(occupied)[0]):
        lo, hi = edges[s.start], edges[s.stop]
        pts = cloud[(cloud[:, 0] >= lo) & (cloud[:, 0] < hi)]
        if len(pts) < 55:
            continue
        x0, x1 = np.quantile(pts[:, 0], [0.005, 0.995])
        width = x1 - x0
        if width >= 1.09 * 2 * half[0]:
            parts = split_span(pts, lo, hi, half, views=views, box=box)
            if not parts and evidence is not None:
                from observed_gaps import resolve_dense

                parts, diagnostic = resolve_dense(
                    pts,
                    lo,
                    hi,
                    half,
                    views=views,
                    box=box,
                    history=evidence.get("previous_walls", ()),
                    record=evidence.setdefault("wrist_walls", []),
                )
                evidence["dense"].append(diagnostic)
            if parts:
                found.extend(dict(part, measured_seams=True) for part in parts)
                continue
        vote = []
        for camera in np.unique(pts[:, 3]):
            xx = pts[pts[:, 3] == camera, 0]
            if len(xx) < 40:
                continue
            a, b = np.quantile(xx, [0.005, 0.995])
            if 0.88 * 2 * half[0] < b - a < 1.09 * 2 * half[0]:
                vote.append((float(a + b) / 2, int(camera)))
        xs = np.array([v[0] for v in vote])
        data = {
            "lo_mm": x0 * 1e3,
            "hi_mm": x1 * 1e3,
            "width_mm": width * 1e3,
            "votes": vote,
            "samples": len(pts),
        }
        if not 0.90 * 2 * half[0] < width < 1.09 * 2 * half[0]:
            rejected.append(dict(data, reason="unresolved_span"))
            continue
        origins = [views.frames[c].world_from_optical[:3, 3] for _, c in vote]
        independent = any(
            np.linalg.norm(x - y) > 0.01 for j, x in enumerate(origins) for y in origins[:j]
        )
        if not independent or np.ptp(xs) > 0.002:
            rejected.append(dict(data, reason="insufficient_or_disagreeing_views"))
            continue
        found.append(dict(data, x_m=float(np.median(xs)), spread_mm=1e3 * np.ptp(xs)))
    return found, rejected


PENDING = "unresolved_column_rgbd_yz"
MEASURED = "observed_column_rgbd_xyz"


def refine_columns(packet, scene, spec, spans=None):
    """Retain every obstacle. Only return a measured coordinate for a supported column."""
    b = scene.source_box
    half = float(spec["cookie_half_size"][0])
    fits, rejected = spans if spans is not None else segments(packet.rgbd, b, spec)
    by_col = {}
    for obj in scene.source_cookies:
        if obj.column is not None:
            by_col.setdefault(int(obj.column), []).append(
                float((obj.position - b.position) @ b.rotation[:, 0])
            )
    hints = {k: float(np.median(v)) for k, v in by_col.items()}
    measured, unknown = {}, {}
    for k, x in hints.items():
        possible = [f for f in fits if abs(f["x_m"] - x) < 0.60 * half]
        if (len(possible) != 1 or possible[0].get("prior_support", k) != k
                or possible[0].get("outer_anchor",k)!=k):
            unknown[k] = "no_unique_measured_span"
            continue
        f = possible[0]
        if sum(abs(v - f["x_m"]) < 0.60 * half for v in hints.values()) != 1:
            unknown[k] = "ambiguous_assignment"
            continue
        measured[k] = f
    # Reject overlapping measured footprints. Unknown neighbors keep their
    # full nominal obstacle and the association tolerance around that obstacle.
    blocked = {}
    for k, f in measured.items():
        for j, x in hints.items():
            if k == j:
                continue
            if j in measured:
                if (
                    abs(f["x_m"] - measured[j]["x_m"])
                    < 0.5 * (f["width_mm"] + measured[j]["width_mm"]) * 0.001
                ):
                    blocked[k] = "overlap_with_measured_neighbor"
            elif abs(f["x_m"] - x) < half * 1.60 + 0.010:
                blocked[k] = "unresolved_neighbor_near_finger"
    unknown.update(blocked)
    for k in blocked:
        measured.pop(k)
    output = []
    for obj in scene.source_cookies:
        f = measured.get(obj.column)
        if f is None:
            output.append(replace(obj, position_model=PENDING))
        else:
            old = float((obj.position - b.position) @ b.rotation[:, 0])
            position = obj.position + (f["x_m"] - old) * b.rotation[:, 0]
            model = "conditional_outer_grasp_yz" if "outer_anchor" in f else MEASURED
            output.append(replace(obj, position=position, position_model=model))
    stats = {
        "corrections_mm": {
            str(k): round(1000 * (f["x_m"] - hints[k]), 4) for k, f in measured.items()
        },
        "columns": {
            str(k): {
                "x_mm": round(f["x_m"] * 1000, 4),
                "width_mm": None if "outer_anchor" in f else round(float(f["width_mm"]), 4),
                "conditional_anchor_range_mm": f.get("anchor_range_mm"),
                "disagreement_mm": round(float(f["spread_mm"]), 4),
            }
            for k, f in measured.items()
        },
        "unknown": {str(k): v for k, v in unknown.items()},
        "observed_spans": len(fits),
        "spans_from_seams": sum(bool(f.get("measured_seams")) for f in fits),
        "corroborated_columns": [int(k) for k, f in measured.items() if "prior_support" in f],
        "rejected_spans": len(rejected),
        "source_instances": len(output),
    }
    return replace(scene, source_cookies=tuple(output)), stats


def install(live, output, *, count_refiner=None, adaptive=False, width_interval=None):
    from a3_batch_skills.rgbd_localization import LocalizationFailure
    from source_reobserve import corroborate, focus, remember

    parent = live.ImageLoop
    path = Path(output) / "observed_source.jsonl"

    class MeasuredLoop(parent):
        adaptive_source = adaptive

        def observe_goal(self, packet, *, verify=False):
            if (
                not adaptive
                or verify
                or self.view_focus != "source_entry"
                or not getattr(self, "need_source_view", False)
                or not getattr(self, "view_request", None)
            ):
                return super().observe_goal(packet, verify=verify)
            choice = focus(
                packet,
                self.scene,
                self.spec,
                self.view_request["unknown"],
                self.view_request["dense"],
                self.view_attempt,
            )
            if choice is None:
                return super().observe_goal(packet, verify=verify)
            center, detail = choice
            self.source_view_centers = [center]
            try:
                pose = super().observe_goal(packet, verify=verify)
            except LocalizationFailure:
                detail["fallback"] = "unreachable_view"
            else:
                self.view_request["focus"] = detail
                return pose
            finally:
                self.source_view_centers = None
            self.view_request["focus"] = detail
            return super().observe_goal(packet, verify=verify)

        def emit(self, event, **kwargs):
            result = super().emit(event, **kwargs)
            if event in ("variable_held_confirmed", "variable_release_verified"):
                self.view_evidence = None
                self.previous_walls = ()
            if event in (
                "stage",
                "variable_held_confirmed",
                "variable_release_verified",
                "tray_quota_verified",
            ):
                row = {
                    "event": event,
                    "step": self.steps,
                    "phase": self.phase,
                    "verified": getattr(self,"verified_batches",len(self.completed)),
                }
                with (Path(output) / "observed_progress.jsonl").open("a", encoding="utf8") as f:
                    f.write(json.dumps(row) + "\n")
            return result

        def choose_pick(self, packet, scene):
            # Both decision and next-frame recheck come through this method.
            # VERIFY may contain only a target, so no work is done in scene_from.
            previous = self.pending
            refreshed = previous is not None
            evidence = {"clouds": [], "dense": [], "added_pixels": []} if adaptive else None
            if adaptive and getattr(self, "wall_batch", None) == len(self.completed):
                evidence["previous_walls"] = getattr(self, "previous_walls", ())
            spans = segments(packet.rgbd, scene.source_box, self.spec, evidence=evidence)
            if count_refiner is not None:
                scene, extra = count_refiner(
                    packet,
                    scene,
                    self.spec,
                    spans[0],
                    clouds=evidence["clouds"] if adaptive else None,
                    vote_clouds=evidence["raw"] if adaptive else None,
                )
            else:
                extra = None
            before = getattr(self,"verified_batches",len(self.completed))
            if adaptive:
                spans = corroborate(
                    packet, scene, getattr(self, "view_evidence", None), before, spans
                )
                if width_interval is not None and self.decision_views>0 and not spans[0]:
                    from outer_grasp import exposed_fits
                    anchors,details=exposed_fits(packet,scene,self.spec,evidence["clouds"],
                                                 spans[1],width_interval)
                    spans=(anchors,spans[1])
                    evidence["outer"]=details
                del evidence["clouds"]
                del evidence["raw"]
            scene, stats = refine_columns(packet, scene, self.spec, spans)
            self.scene = scene
            self.trays_seen = {
                name: replace(s, source_cookies=scene.source_cookies)
                for name, s in self.trays_seen.items()
            }
            if adaptive:
                self.view_request = {"unknown": stats["unknown"], "dense": evidence["dense"]}
                if extra is not None and not scene.source_cookies and spans[0]:
                    # A position with ambiguous count can guide observation
                    # without admitting any instance to the action menu.
                    pending = spans[0][min(getattr(self, "view_attempt", 0), len(spans[0]) - 1)]
                    self.view_request["dense"].append(
                        {
                            "needs_view": True,
                            "reason": "missing_count",
                            "focus_xy_m": [pending["x_m"], 0.0],
                        }
                    )
            result = super().choose_pick(packet, scene)
            if adaptive:
                stats.update(
                    conditional_anchors=evidence.get("outer"),
                    depth_only_pixels=evidence["added_pixels"],
                    dense=evidence["dense"],
                    view_focus=self.view_request.get("focus"),
                )
                if self.phase in ("VIEW", "VIEW_LIFT") and self.need_source_view:
                    self.view_evidence = remember(packet, scene, spans[0], before)
                    self.previous_walls = evidence.get("wrist_walls", ())
                    self.wall_batch = before
                elif self.phase != "LOCATE":
                    self.view_evidence = None
                    self.previous_walls = ()
                self.view_request = None
            goal = (self.goal if self.phase == "APPROACH" else None) if refreshed else self.pending
            entry = dict(
                time=packet.timestamp,
                stage="refresh" if refreshed else "decision",
                verified=before,
                phase=self.phase,
                **stats,
                count_refinement=extra,
            )
            if goal is not None:
                k = goal.source_column
                if str(k) not in stats["corrections_mm"]:
                    raise RuntimeError("An unresolved source column escaped the action filter")
                entry.update(
                    column=int(k),
                    n=len(goal.source_positions),
                    correction_mm=stats["corrections_mm"][str(k)],
                    source_center_m=goal.source_positions[[0, -1]].mean(0).tolist(),
                    entry_support=float(goal.source_clear_fraction),
                )
                if refreshed:
                    entry["command_tcp_m"] = np.asarray(self.pick[0]).tolist()
            with path.open("a", encoding="utf8") as f:
                f.write(json.dumps(entry, ensure_ascii=False, allow_nan=False) + "\n")
            print(
                "OBSERVED_SOURCE",
                json.dumps(entry, ensure_ascii=False, allow_nan=False),
                flush=True,
            )
            return result

    live.ImageLoop = MeasuredLoop
