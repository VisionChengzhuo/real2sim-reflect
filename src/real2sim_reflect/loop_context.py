"""Fold repeated failure context as the observations arrive, never the action log.

The caller supplies a comparison of the two student-visible camera pairs at
two zero-based observation indices. None, a veto or a missing view keeps the
block. Index i+1 is the observation *after* action i. No later index is read.
"""

import math
from copy import deepcopy
from dataclasses import dataclass

from PIL import Image, ImageChops, ImageStat

from .io import check
from .protocol import state
from .teacher_skill import RETRYABLE, CycleDetector, _row, _same_start, _same_transition


def translation_shortfall(row, after):
    """Reproduce the recorded translation shortfall signal. A stop alone is insufficient."""
    delta = row["action"]["arm"]
    progress = sum((after["arm"][k] - row["state"]["arm"][k]) * delta[k] for k in "xyz")
    length = math.sqrt(sum(delta[k] ** 2 for k in "xyz"))
    return row["outcome"] == "stopped" and length >= 4 and progress < 0.45 * length**2


def thumbnail(image):
    return image.convert("RGB").resize((128, 128), Image.Resampling.BOX)


def difference(a, b):
    """Mean absolute RGB difference and worst tile in each view, scaled 0..255."""
    check(len(a) == len(b) == 2, "front and wrist required")
    scores = []
    for left, right in zip(a, b, strict=True):
        check(left.mode == right.mode == "RGB" and left.size == right.size == (128, 128), "view shape")
        diff = ImageChops.difference(left, right)
        mean = sum(ImageStat.Stat(diff).mean) / 3
        tile = diff.resize((8, 8), Image.Resampling.BOX)
        peak = max(sum(tile.getpixel((x, y))) / 3 for x in range(8) for y in range(8))
        scores.append((round(mean, 4), round(peak, 4)))
    return scores


@dataclass(frozen=True)
class VisualMatch:
    """Conservative veto on visible change. This is never a success detector."""

    mean_limit: float = 3.0
    tile_limit: float = 16.0

    def accepts(self, scores):
        return (
            scores is not None
            and len(scores) == 2
            and all(0 <= mean <= self.mean_limit and 0 <= tile <= self.tile_limit for mean, tile in scores)
        )


class RollingContext:
    """Separate the read-only executed history and a compact context of references.

    Keep one representative cycle and its most recent boundary. A later repeat
    must still match the *first* block to prevent gradual drift. The original
    audit rows remain accessible to the reviewer. A budget interruption, any
    reflection, or an unverified transition always stays visible.
    """

    def __init__(self, compare, *, gate=VisualMatch(), max_period=6):
        self.compare = compare
        self.gate = gate
        self.detector = CycleDetector(max_period)
        self.after = None
        self.rows = []
        self.kept = []
        self.events = []
        self.anchor = None
        self.boundary = 0
        self.last = 0
        self.protected = set()

    def _match(self, reference, start, period):
        if self.compare is None or any(reference <= i < start + period for i in self.protected):
            return False
        return all(
            self.gate.accepts(self.compare(reference + offset, start + offset))
            for offset in range(period + 1)
        )

    def push(self, row, after, *, critical=False):
        """Process one executed action and its new observation. Return the decision now."""
        item = _row(row)
        check(type(critical) is bool, "invalid critical flag")
        check(self.after is None or self.after == item["state"], "discontinuous state")
        candidate = self.detector.push(item, after)
        self.after = state(after)
        if critical or item["reflection"]:
            self.protected.add(len(self.rows))
        self.kept.append(len(self.rows))
        self.rows.append(item)
        end = len(self.rows)

        # Validate each new repetition against the first one, including the
        # corresponding next observation, before folding the preceding endpoint.
        if self.anchor is not None:
            left, k = self.anchor
            ref = left + (end - 1 - left) % k
            if not item["reflection"] and _same_transition(self.rows[ref], item):
                if end < self.last + k:
                    return None
                if _same_start(self.rows[left]["state"], self.after) and self._match(left, self.last, k):
                    return self._fold(left, k, end, self.last - 1)
            self.anchor = None
        if candidate is None or candidate["start"] < self.boundary:
            return None
        left, k = candidate["start"], candidate["period"]
        if not self._match(left, left + k, k):
            return None
        return self._fold(left, k, end, left + k)

    def _fold(self, left, k, end, first_omitted):
        self.anchor = left, k
        self.last = self.boundary = end
        removed = [i for i in self.kept if first_omitted <= i < end - 1]
        self.kept = [i for i in self.kept if i < first_omitted] + [end - 1]
        event = {"after": end, "start": left, "period": k, "omitted": removed}
        self.events.append(event)
        return deepcopy(event)

    def current(self):
        """Return only the visible prefix. Index gaps refer to the immutable action log."""
        return deepcopy(
            {
                "executed": len(self.rows),
                "retained": self.kept,
                "rows": [self.rows[i] for i in self.kept],
                "latest_state": self.after,
                "events": self.events,
                "omitted": len(self.rows) - len(self.kept),
            }
        )

    def finish(self, status):
        check(status in RETRYABLE and self.rows, "not an executed, retryable failure")
        last = self.rows[-1]["outcome"]
        check(last != "done", "success cannot supply failure memory")
        check(last != "budget" or status == "recovery_native_budget", "budget mismatch")
        return {
            "status": status,
            "executed": len(self.rows),
            "retained": list(self.kept),
            "events": deepcopy(self.events),
            "omitted": len(self.rows) - len(self.kept),
        }


class ObservedAttempt:
    """Feed one real tier in order. No caller-supplied future comparisons.

    A missing camera is a veto. The full-resolution images stay with their
    owner. The observer uses the two thumbnails only while a block can match.
    """

    def __init__(self, initial_views, *, gate=VisualMatch(), max_period=6):
        self._frames = {0: self._pair(initial_views)}
        self.context = RollingContext(self._compare, gate=gate, max_period=max_period)

    @staticmethod
    def _pair(views):
        if views is None or len(views) != 2 or any(image is None for image in views):
            return None
        return tuple(thumbnail(image) for image in views)

    def _compare(self, i, j):
        a, b = self._frames.get(i), self._frames.get(j)
        return difference(a, b) if a and b else None

    def observe(self, step, after, views, *, critical=False):
        """Call once, after an action executes. The returned event never requests an action."""
        end = len(self.context.rows) + 1
        self._frames[end] = self._pair(views)
        event = self.context.push(step, after, critical=critical)
        # Keep both candidate windows and the first still-matching cycle.
        minimum = end - 2 * self.context.detector.period
        for i in tuple(self._frames):
            if i >= minimum:
                continue
            if self.context.anchor is not None:
                start, period = self.context.anchor
                if start <= i <= start + period:
                    continue
            del self._frames[i]
        return event

    def snapshot(self):
        return self.context.current()

    def failed(self, attempt):
        """Bind a finished failure to its full action history before exporting the compact view."""
        check(attempt["success"] is False, "successful tier")
        check(self.context.rows == [_row(step) for step in attempt["steps"]], "history changed")
        summary = self.context.finish(attempt["status"])
        return dict(self.snapshot(), status=summary["status"])
