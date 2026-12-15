"""Resolve coincident ink in stroke space, shared by the batch and layer tools."""

import json
from pathlib import Path

import cv2
import numpy as np
from bezier import samples
from drawing import Drawing
from overlap import _controls, remove_interval

PRIORITIES = ("new", "existing")


class Conflict(ValueError):
    def __init__(self, hits):
        self.hits = hits
        super().__init__(
            f"Overlapping ink: {hits[0]['new']} / {hits[0]['existing']}. Review or use --merge"
        )


def layer_names(events):
    """Map original paint events to the layers remaining at this checkpoint."""
    redirects = {}
    for e in reversed(events):
        if e["op"] == "merge":
            redirects[e["source"]] = redirects.get(e["layer"], e["layer"])
    return redirects


def _samples(mark, visible):
    c = _controls(mark)
    width = mark["width"]
    ts, xy, arc = samples(c)
    profile = mark.get("pressure") or [1, 1]
    radii = (
        width * 0.5 * np.interp(arc / arc[-1], np.linspace(0, 1, len(profile)), profile)
    )
    for a, b in visible:
        i, j = np.searchsorted(ts, [a, b])
        j = min(len(ts), j + 1)
        if j - i < 2:
            continue
        yield ts[i:j], xy[i:j].astype(np.float32), radii[i:j], arc[i:j]


def _conflicts(loser, winner, independent=False):
    """Yield colliding intervals; allow an open end to meet a tip or T."""
    t, p, r, length = loser
    _, q, s, along = winner
    pad = float(r.max() + s.max())
    if np.any(p.max(axis=0) + pad < q.min(axis=0)) or np.any(
        q.max(axis=0) + pad < p.min(axis=0)
    ):
        return
    distance, index = cv2.batchDistance(p, q, cv2.CV_32F, normType=cv2.NORM_L2, K=1)
    index = index[:, 0]
    distance = distance[:, 0]
    # Separate rough runs often meet at a shallow angle. Only sustained
    # centerline overdraw is a conflict there, never the touching cap alone.
    contact = distance < (0.3 if independent else np.maximum(0.2, r + s[index]))
    changes = np.flatnonzero(np.diff(np.r_[False, contact, False]))
    for start, end in changes.reshape(-1, 2):
        last = end - 1
        coverage = length[last] - length[start]
        travel = np.ptp(along[index[start:end]])
        if independent and (min(coverage, travel) < 1.5 or travel < 0.8 * coverage):
            continue
        at_end = (
            start == 0
            or end == len(t)
            or np.any(index[start:end] == 0)
            or np.any(index[start:end] == len(q) - 1)
        )
        # T joints and consecutive cuts meet locally. A parallel overdraw
        # continues along BOTH curves, even if the two tips coincide.
        entire = start == 0 and end == len(t) and travel >= 0.7 * coverage
        shared_tip = (
            start == 0
            and min(np.linalg.norm(p[0] - q[0]), np.linalg.norm(p[0] - q[-1])) < 0.01
        ) or (
            end == len(t)
            and min(np.linalg.norm(p[-1] - q[0]), np.linalg.norm(p[-1] - q[-1])) < 0.01
        )
        if independent and shared_tip and coverage <= 3:
            continue
        if shared_tip and not entire and coverage < 0.35 * (length[-1] - length[0]):
            continue
        if at_end and not entire and min(coverage, travel) <= max(2, 2 * pad):
            continue
        if end - start < 2 and distance[start] > 0.2:
            continue
        # Keep the caps in contact at a join. Using the outer footprint
        # as a cut would leave two antialiased half-pixels facing each other.
        if not entire:
            crossing = travel < 0.65 * coverage
            clearance = (0.78 if crossing else 0.58) * (
                r[start:end] + s[index[start:end]]
            )
            core = np.flatnonzero(distance[start:end] <= np.maximum(0.22, clearance))
            if len(core):
                start, last = start + core[0], start + core[-1]
            elif crossing:
                continue
        a = float(t[max(0, start - 1)])
        b = float(t[min(len(t) - 1, last + 1)])
        yield a, b, p[(start + last) // 2].tolist()


class InkMerge:
    def __init__(self, art):
        self.art = art
        self.samples = {}
        self.bounds = {}
        self.marks = {}
        self.intervals = {}
        self.names = layer_names(art.events)
        for event in art.events:
            self.record(event)

    def record(self, event):
        if "pen_id" in event:
            self.marks[event["pen_id"]] = event
        for change in event.get("trims", []):
            key = change["back"]
            self.intervals[key] = change["visible"]
            self.samples.pop(key, None)
            if change.get("from_motion"):
                # New intervals refer to the complete saved sweep. Keep the
                # nominal path in the replay event unchanged.
                mark = self.marks[key]
                self.marks[key] = dict(mark, path=mark["motion"]["path"])
                self.bounds.pop(key, None)

    def _bounds(self, mark):
        key = mark["pen_id"]
        if key not in self.bounds:
            spans = _controls(mark).reshape(-1, 2)
            pad = mark["width"] * 0.5 + 0.2
            self.bounds[key] = (
                *map(float, spans.min(axis=0) - pad),
                *map(float, spans.max(axis=0) + pad),
            )
        return self.bounds[key]

    def _visible(self, mark):
        key = mark["pen_id"]
        if key not in self.samples:
            self.samples[key] = list(_samples(mark, self.intervals.get(key, [[0, 1]])))
        return self.samples[key]

    def attached(self, mark, point, layer):
        """A T on another contour has no shared endpoint in the anchor table."""
        for key, other in self.marks.items():
            if (
                key == mark["pen_id"]
                or self.names.get(other["layer"], other["layer"]) != layer
            ):
                continue
            x, y, r, b = self._bounds(other)
            if not (x <= point[0] <= r and y <= point[1] <= b):
                continue
            for _, xy, radii, _ in self._visible(other):
                if np.any(np.linalg.norm(xy - point, axis=1) <= np.maximum(0.3, radii)):
                    return True
        return False

    def resolve(self, incoming, existing, priority, trigger, apply):
        if priority not in PRIORITIES:
            raise ValueError("Choose priority 'new' or 'existing'")
        hits = []
        removed = {}
        winners, losers = (
            (incoming, existing) if priority == "new" else (existing, incoming)
        )
        for loser in losers:
            key = loser["pen_id"]
            x, y, r, b = self._bounds(loser)
            for winner in winners:
                x0, y0, x1, y1 = self._bounds(winner)
                if r < x0 or b < y0 or x > x1 or y > y1:
                    continue
                new_runs = winner.get("rough_lines") or [winner.get("rough_line")]
                old_runs = loser.get("rough_lines") or [loser.get("rough_line")]
                independent = (
                    None not in new_runs
                    and None not in old_runs
                    and set(old_runs).isdisjoint(new_runs)
                )
                for p in self._visible(loser):
                    for q in self._visible(winner):
                        for a, b, at in _conflicts(p, q, independent):
                            old, new = (
                                (key, winner["pen_id"])
                                if priority == "new"
                                else (winner["pen_id"], key)
                            )
                            hits.append(
                                {
                                    "existing": old,
                                    "new": new,
                                    "keep": winner["pen_id"],
                                    "at": at,
                                    "interval": [a, b],
                                }
                            )
                            removed.setdefault(key, []).append((a, b))
        if hits and not apply:
            raise Conflict(hits)
        for key, ranges in removed.items():
            # Union collisions with multiple strokes before editing the loser.
            union = []
            for a, b in sorted(ranges):
                if union and a <= union[-1][1]:
                    union[-1][1] = max(union[-1][1], b)
                else:
                    union.append([a, b])
            for a, b in union:
                remove_interval(self.art, trigger, self.marks[key], a, b)
                trigger["trims"][-1]["auto"] = True
        self.record(trigger)
        return hits

    def stroke(self, event, apply, pending=(), *, lift=None):
        # Explicit trims are resolved first, at the same pen lift.
        self.record(event)
        if lift is not None:
            # Both sides of a joined tip become final at the second lift.
            self.record(lift)
        # Pairs scheduled for a layer merge are resolved once, using that
        # decision. Explicit occlusion trims have already selected the winner.
        covered = {c["back"] for c in event.get("trims", [])}
        if lift is not None:
            covered.add(lift["pen_id"])
            covered.update(
                c["back"]
                for c in lift.get("trims", [])
                if c.get("retrim", {}).get("on") == event["pen_id"]
            )
        existing = [
            e
            for e in self.marks.values()
            if e is not event
            and e["pen_id"] not in covered
            and frozenset((self.names.get(e["layer"], e["layer"]), event["layer"]))
            not in pending
        ]
        return self.resolve([event], existing, event["priority"], lift or event, apply)

    def layers(self, source, target, priority):
        if priority not in PRIORITIES:
            raise ValueError("Choose priority 'new' or 'existing'")
        if source == target:
            raise ValueError("Choose different ink layers")
        selected = {source, target}
        state = {}
        groups = {source: [], target: []}
        for e in self.art.events:
            name = self.names.get(e.get("layer"), e.get("layer"))
            if e.get("clip") in selected:
                raise ValueError("Merge line layers before adding clipped paint")
            if name not in selected:
                continue
            if e["op"] == "layer" and e["layer"] == name:
                state[name] = e.copy()
            elif e["op"] == "set" and e["layer"] == name:
                state[name].update(e)
            elif e["op"] in ("paint", "guide", "soften"):
                if "pen_id" not in e:
                    raise ValueError("Only point-batch ink can be combined")
                groups[name].append(e)
        if set(state) != selected or not groups[source]:
            raise ValueError(
                "Select an existing target and a nonempty source ink layer"
            )
        if any(
            e["clip"] or not e["visible"] or e["opacity"] != 1 or e["mode"] != "normal"
            for e in state.values()
        ):
            raise ValueError(
                "Merge visible, normal ink layers at full layer opacity before shading"
            )
        trigger = {
            "op": "merge",
            "source": source,
            "layer": target,
            "priority": priority,
        }
        self.art.events.append(trigger)
        hits = self.resolve(groups[source], groups[target], priority, trigger, True)
        self.names = layer_names(self.art.events)
        self.art._retire(source)
        return hits


def merge_file(args):
    if args.out.suffix != ".json" or args.source.resolve() == args.out.resolve():
        raise ValueError("Choose a new .json output file")
    art = Drawing.load(args.source)
    hits = InkMerge(art).layers(args.incoming, args.into, args.priority)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    art.save(args.out)
    print(json.dumps({"output": str(args.out), "merged": hits}, ensure_ascii=False))


def register(sub):
    cmd = sub.add_parser("merge", help="merge part inks into one editable layer")
    cmd.add_argument("source", type=Path)
    cmd.add_argument("--from", dest="incoming", required=True)
    cmd.add_argument("--into", required=True)
    cmd.add_argument("--priority", choices=PRIORITIES, required=True)
    cmd.add_argument("-o", "--out", type=Path, required=True)
