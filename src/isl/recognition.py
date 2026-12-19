"""Interactive recognition policy. The frozen evaluation modules remain reproducible."""

from collections import deque
from dataclasses import dataclass

import numpy as np

from . import C
from .features import features
from .predict import gate
from .segment import visible, trim

POLICY = "interactive-v2"
RETRY_SECONDS = 2.5
WRIST_GRACE = 0.55


@dataclass(frozen=True)
class Decision:
    word: str | None
    reason: str


def views(frames):
    """Include two nested intervals to reduce the influence of entry and exit."""
    event = trim(frames)
    result = [features(event)]
    for fraction in (0.10, 0.20):
        n = int(len(event) * fraction)
        if n and len(event) - 2 * n >= 5:
            result.append(features(event[n:-n]))
    return result


def decide(labels, thresholds, scores, qualities):
    if qualities[0] < C["quality"]:
        return Decision(None, "loss")
    best = gate(scores[0], qualities[0], *thresholds)
    if best >= 0:
        return Decision(labels[best], "full")
    # Rescue only if both inner windows pass the unchanged gate independently,
    # agree with the full-event leader, and the mean clears the same gate.
    leader = int(np.argmax(scores[0]))
    if (
        len(scores) == 3
        and gate(scores[0], qualities[0], 0.5, thresholds[1]) == leader
        and all(
            gate(p, q, *thresholds) == leader for p, q in zip(scores[1:], qualities[1:])
        )
        and gate(np.mean(scores, axis=0), min(qualities), *thresholds) == leader
    ):
        return Decision(labels[leader], "agreement")
    return Decision(None, "ambiguous")


def classify(model, event):
    if len(event) < 4:
        return Decision(None, "brief")
    samples = views(event)
    tensors, qualities = zip(*samples)
    if qualities[0] < C["quality"]:
        return Decision(None, "loss")
    return decide(
        model.labels, model.b["gate"], model.scores(np.stack(tensors)), qualities
    )


def shoulders(f):
    _, _, pose, mask = f
    if not mask[2] or pose[11:13, 3].min() < 0.4:
        return None
    width = float(np.linalg.norm(pose[11, :2] - pose[12, :2]))
    return width if width > 0.03 else None


def raised_wrist(f):
    """Use pose only to wait through brief hand loss, never to invent hand points."""
    width = shoulders(f)
    if width is None or f[3][:2].any():
        return False
    p = f[2]
    return bool(
        ((p[15:17, 3] > 0.4) & (p[15:17, 1] < p[11:13, 1].mean() + 1.25 * width)).any()
    )


def framing(f):
    width = shoulders(f)
    if width is None:
        return "Face the camera and keep both shoulders in view."
    if width < 0.21:
        return "Move a little closer so your fingers are easier to track."
    if width > 0.48:
        return "Move back slightly to leave room for both hands."
    if f[3][:2].any():
        xy = f[1][f[3][:2], :, :2]
        if (xy < 0.01).any() or (xy > 0.99).any():
            return "Keep fingertips inside the picture."
    return ""


class InteractiveStream:
    """One decision per sign. Require sustained hand evidence before replacing a result."""

    def __init__(self, model):
        self.model = model
        self.buffer = deque(maxlen=180)
        self.previous = self.start = self.last = self.result_at = None
        self.rearm = False
        self.wrist_at = None
        self.count = 0
        self.status = "Waiting"
        self.word = None
        self.reason = ""

    def _finish(self, t, decision):
        self.word, self.reason = decision.word, decision.reason
        self.status = "Recognised" if self.word else "Uncertain"
        self.result_at = t

    def step(self, f):
        t = f[0]
        if self.previous is not None:
            if t <= self.previous:
                raise ValueError("Nonmonotonic stream")
            # Scoring is synchronous. A slow decision can skip several capture
            # frames. Retain only the just-completed outcome during this gap.
            elapsed = t - self.previous
            just_scored = self.result_at == self.previous and elapsed <= 1.5
            if elapsed > C["loss"] and not just_scored:
                self.__init__(self.model)
        self.previous = t
        if self.status == "Uncertain" and t - self.result_at >= RETRY_SECONDS:
            self.status, self.reason = "Waiting", ""
        seen = visible(f)
        if self.rearm:
            if seen:
                self.last = t
            if t - self.last < C["loss"]:
                return
            self.rearm = False
        if self.start is None:
            if not seen:
                return
            self.start = t
        self.buffer.append(f)
        if seen:
            self.count += 1
            self.last = t
        complete = self.count >= 4 and self.last - self.start >= 0.24
        if self.count >= 2:
            self.status = "Collecting" if complete else "Tracking"
            self.word = None
            self.reason = ""
        # One low-visibility pose sample should not end an otherwise stable sign.
        if seen:
            self.wrist_at = None
        elif raised_wrist(f):
            self.wrist_at = t
        wrist_recent = self.wrist_at is not None and t - self.wrist_at <= 0.16
        gap = WRIST_GRACE if wrist_recent else C["quiet"]
        if t - self.last < gap and t - self.start < C["maximum"]:
            return
        event = None
        if complete:
            captured = trim(list(self.buffer))
            if hasattr(self.model, "recognise"):
                outcome = self.model.recognise(captured)
            elif hasattr(self.model, "scores"):
                outcome = classify(self.model, captured)
            else:
                word = self.model.predict(captured)
                outcome = Decision(word, "full" if word else "ambiguous")
            self._finish(t, outcome)
            event = (self.start, self.last, t, self.word)
        elif self.count >= 2:
            self._finish(t, Decision(None, "brief"))
        # A single spurious detection never causes a retry or a lockout.
        self.rearm = self.count >= 2 and t - self.last < C["loss"]
        self.start = None
        self.count = 0
        self.buffer.clear()
        return event
