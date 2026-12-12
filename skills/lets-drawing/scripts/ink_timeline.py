"""Resolve provisional ink backwards from the recorded pen lifts for movie playback."""

import numpy as np
import skia
from bezier import samples
from brush import brush, centerline, stroke_path
from overlap import _controls, _pieces

FULL = (0.0, 1.0)


def _partition(visible, future):
    """Split currently visible spans into those kept at every later lift and the rest."""
    solid, pending = [], []
    for start, end in visible:
        cursor = start
        for left, right in future:
            a, b = max(start, left), min(end, right)
            if b <= a:
                continue
            if a > cursor:
                pending.append((cursor, a))
            solid.append((a, b))
            cursor = b
        if cursor < end:
            pending.append((cursor, end))
    return solid, pending


def _windows(index, mark, cuts):
    # A joined tip is already stored as a full sweep. Other trims originally
    # address the shorter path until retrim switches to motion coordinates.
    motion = mark.get("motion")
    domain = (
        tuple(motion["visible"]) if motion and mark["path"] != motion["path"] else FULL
    )
    states = {index: ([domain], domain)}
    for step, cut in cuts:
        left, right = FULL if cut.get("from_motion") else domain
        visible = [
            (left + a * (right - left), left + b * (right - left))
            for a, b in cut["visible"]
        ]
        states[step] = (visible, (left, right))
    return states


class PenPreview:
    def __init__(self, index, mark, cuts, scale):
        states = _windows(index, mark, cuts)
        self.states = []
        kept = [FULL]
        # Multiple cuts at one lift have only one observable outcome.
        for step in sorted(states, reverse=True):
            visible, domain = states[step]
            kept, pending = _partition(visible, kept)
            self.states.append((step, kept, pending, domain))
        self.sweep = _partition([FULL], kept)
        self.curve = _controls(mark.get("motion", mark))
        self.nominal = _controls(mark) if mark.get("pressure") else None
        self.ts, _, self.lengths = samples(self.curve)
        self.ink = brush(mark)
        self.width = mark["width"]
        self.pressure = mark.get("pressure")
        width = max(self.width, 2.0 / scale)
        self.orange = brush(dict(mark, color="#ff7900", width=width, pressure=None))
        self.orange.setPathEffect(
            skia.DashPathEffect.Make([width * 0.15, width * 2.4], 0)
        )

    def paths(self, step, progress):
        if progress is None:
            _, solid, pending, domain = next(
                state for state in self.states if state[0] <= step
            )
            if not pending:
                return None  # Use the exact recorded geometry once settled.
        else:
            domain = self.states[-1][3]
            stop = np.interp(progress * self.lengths[-1], self.lengths, self.ts)
            solid, pending = (
                [(a, min(b, stop)) for a, b in spans if a < stop]
                for spans in self.sweep
            )
        # Start a fresh dot pattern at each cut, independent of the moving tip.
        parts = [
            (centerline(piece), self.orange)
            for piece in _pieces(self.curve, None, pending)
        ]
        ink = skia.Path()
        curve = self.curve
        if self.pressure and domain != FULL:
            # Pressure is defined on the authored path, excluding its run-in/out.
            left, right = domain
            solid = [
                ((a - left) / (right - left), (b - left) / (right - left))
                for a, b in solid
            ]
            curve = self.nominal
        for piece in _pieces(curve, self.pressure, solid):
            ink.addPath(stroke_path(dict(piece, width=self.width), centerline(piece)))
        return [*parts, (ink, self.ink)]


def pen_previews(events, scale):
    cuts = {}
    for step, event in enumerate(events):
        for cut in event.get("trims", []):
            cuts.setdefault(cut["back"], []).append((step, cut))
    return {
        index: PenPreview(index, mark, cuts.get(mark["pen_id"], []), scale)
        for index, mark in enumerate(events)
        if "pen_id" in mark and ("motion" in mark or mark["pen_id"] in cuts)
    }
