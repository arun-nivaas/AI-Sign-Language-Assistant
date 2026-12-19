"""Local capture, transient preview and automatic recognition for one session."""

from collections import deque
from threading import Event, Lock, Thread
from time import monotonic

import cv2
import numpy as np

from . import C
from .recognition import InteractiveStream, framing
from .tracking import Tracker


def open_local(index):
    cap = cv2.VideoCapture(index)
    if cap.isOpened():
        # Match the public videos where supported. Respect the driver's actual format.
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    return cap


def render(bgr, mirror, landmarks=None):
    """Draw only on the preview copy. Never feed a flipped or annotated frame to ML."""
    h, w = bgr.shape[:2]
    image = (
        cv2.resize(bgr, (800, round(800 * h / w)), interpolation=cv2.INTER_AREA)
        if w > 800
        else bgr.copy()
    )
    h, w = image.shape[:2]
    if landmarks is not None:
        hands, mask = landmarks
        for hand, visible, color in zip(hands, mask, [(55, 230, 255), (220, 252, 42)]):
            if not visible:
                continue
            points = np.round(hand[:, :2] * [w, h]).astype(np.int32)
            for chain in (
                [0, 1, 2, 3, 4],
                [0, 5, 6, 7, 8],
                [5, 9, 10, 11, 12],
                [9, 13, 14, 15, 16],
                [13, 17, 18, 19, 20],
                [17, 0],
            ):
                cv2.polylines(image, [points[chain]], False, color, 2, cv2.LINE_AA)
            for pt in points:
                cv2.circle(image, tuple(pt), 3, (28, 34, 50), -1, cv2.LINE_AA)
                cv2.circle(image, tuple(pt), 2, color, -1, cv2.LINE_AA)
    return cv2.flip(image, 1) if mirror else image


class Camera:
    """One capture owner. Each consumer samples the latest frame independently."""

    def __init__(self, model, open_camera=None, tracker=None, *, index=0):
        self.frames = deque(maxlen=1)
        self.lock = Lock()
        self.stop = Event()
        self.updated = self.started = monotonic()
        self.view = ("Waiting", None, 0)
        self.error = None
        self.guidance = ("", "", False)
        self.tracked = None
        self.capture = Thread(
            target=self._capture, args=(open_camera or open_local, index), daemon=True
        )
        self.infer = Thread(
            target=self._infer,
            args=(model, tracker or getattr(model, "tracker", Tracker)),
            daemon=True,
        )
        self.capture.start()
        self.infer.start()

    def _end(self, error=None):
        with self.lock:
            if not self.stop.is_set():
                self.error = error
            self.stop.set()
            self.frames.clear()
            self.tracked = None
            self.guidance = ("", "", False)
            self.view = ("Unavailable", None, 0)

    def _capture(self, open_camera, index):
        cap = None
        try:
            cap = open_camera(index)
            if not cap.isOpened():
                camera_name = "the camera" if index == 0 else f"camera {index}"
                self._end(
                    f"Could not open {camera_name}. Close other camera apps and check camera permissions."
                )
                return
            while not self.stop.is_set():
                ok, bgr = cap.read()
                now = monotonic()
                if now - self.updated > 5:
                    self._end("Camera paused after inactivity. Restart when ready.")
                    return
                if not ok or bgr is None or getattr(bgr, "size", 1) == 0:
                    self._end(
                        "Camera stopped sending frames. Reconnect it and restart."
                    )
                    return
                with self.lock:
                    if not self.stop.is_set():
                        self.frames.append((bgr, now))
        except Exception:
            self._end(
                "Camera access failed. Check the camera connection and system permissions."
            )
        finally:
            self._end()
            if cap is not None:
                cap.release()

    def _infer(self, model, tracker):
        try:
            stream = InteractiveStream(model)
            with tracker() as tr:
                due = monotonic()
                previous = None
                while not self.stop.wait(max(0.002, due - monotonic())):
                    now = monotonic()
                    due = now + 1 / C["fps"]
                    with self.lock:
                        latest = self.frames[-1] if self.frames else None
                    if now - self.updated > 5:
                        self._end("Camera paused after inactivity. Restart when ready.")
                        return
                    if now - (latest[1] if latest else self.started) > 4:
                        self._end(
                            "No new video frames. Reconnect the camera or try another device."
                        )
                        return
                    if latest is None or latest[1] == previous:
                        continue
                    bgr, t = latest
                    previous = t
                    f = tr(bgr, t)
                    stream.step(f)
                    with self.lock:
                        if not self.stop.is_set():
                            self.tracked = (bgr, t, (f[1], f[3][:2]))
                            self.guidance = (stream.reason, framing(f), stream.rearm)
                            self.view = (
                                stream.status,
                                stream.word,
                                int(f[3][:2].sum()),
                            )
        except Exception:
            self._end(
                "Recognition failed. Stop the camera and verify the local tracker and model files."
            )
        finally:
            self._end()

    def poll(self):
        with self.lock:
            self.updated = monotonic()
            return self.view

    def panel(self):
        with self.lock:
            self.updated = monotonic()
            return (*self.view, *self.guidance)

    def preview(self, *, mirror=True, outlines=False):
        with self.lock:
            if self.stop.is_set() or not self.frames:
                return None
            frame, t = self.frames[-1]
            points = None
            if outlines and self.tracked is not None and t - self.tracked[1] < 0.25:
                frame, _, points = self.tracked
        return render(frame, mirror, points)

    def close(self):
        self._end()
        self.capture.join(timeout=2)
        self.infer.join(timeout=2)
