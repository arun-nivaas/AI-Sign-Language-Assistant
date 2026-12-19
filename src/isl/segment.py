from collections import deque
import numpy as np
from . import C


def visible(frame):
    _, h, p, m = frame
    if not m[:2].any():
        return False
    width = np.linalg.norm(p[11, :2] - p[12, :2])
    if not m[2] or width < 0.03 or min(p[11:13, 3]) < 0.4:
        return True
    return bool((h[m[:2], 0, 1] < p[11:13, 1].mean() + 1.55 * width).any())


def trim(f):
    indices = [i for i, v in enumerate(f) if visible(v)]
    return f[indices[0] : indices[-1] + 1] if len(indices) >= 2 else f


class Segment:
    def __init__(self):
        self.buffer = deque(maxlen=180)
        self.state = "Waiting"
        self.prev = self.start = self.last = None

    def push(self, f):
        t = f[0]
        if self.prev is not None:
            if t <= self.prev:
                raise ValueError("Nonmonotonic stream")
            if t - self.prev > C["loss"]:
                self.__init__()
        self.prev = t
        seen = visible(f)
        if self.state == "Rearm":
            if seen:
                self.last = t
            elif t - self.last >= C["loss"]:
                self.__init__()
            return
        self.buffer.append(f)
        if self.start is None:
            while t - self.buffer[0][0] > C["preroll"]:
                self.buffer.popleft()
            if seen:
                self.start = t
                self.state = "Tracking"
            else:
                return
        if seen:
            self.last = t
        if self.last - self.start >= 0.24:
            self.state = "Collecting"
        if t - self.last >= C["quiet"] or t - self.start >= C["maximum"]:
            complete = (
                self.state == "Collecting" and sum(map(visible, self.buffer)) >= 4
            )
            event = trim(list(self.buffer)) if complete else []
            self.buffer.clear()
            self.state = "Rearm"
            return event
