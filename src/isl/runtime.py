"""Keep TensorFlow and MediaPipe outside the Streamlit rerun process."""

from contextlib import nullcontext
from multiprocessing import get_context
from threading import Lock
from pathlib import Path

import cv2

from .predict import Model
from .recognition import classify
from .tracking import Tracker


def _serve(requests, responses):
    """Private anonymous pipes only. Do not retain inputs between requests."""
    try:
        model = Model()
        with Tracker() as tracker:
            responses.send((model.labels, model.path.name))
            while True:
                op, args = requests.recv()
                if op == "stop":
                    return
                try:
                    if op == "track":
                        responses.send(tracker(*args))
                    elif op == "recognise":
                        responses.send(classify(model, *args))
                    elif op == "predict":
                        responses.send(model.predict(*args))
                    else:
                        return
                finally:
                    del args
    except (EOFError, BrokenPipeError):
        return
    except Exception:
        # Keep exception details (which can include input arrays) out of logs.
        return
    finally:
        requests.close()
        responses.close()


class LocalRuntime:
    """One session-scoped image-mode tracker and validated Keras bundle."""

    def __init__(self):
        context = get_context("spawn")
        receive, self.requests = context.Pipe(duplex=False)
        self.responses, send = context.Pipe(duplex=False)
        self.lock = Lock()
        self.process = context.Process(target=_serve, args=(receive, send), daemon=True)
        self.process.start()
        receive.close()
        send.close()
        try:
            self.labels, name = self._receive(60)
            self.path = Path(name)
        except Exception:
            self.close()
            raise

    def _receive(self, timeout):
        if not self.responses.poll(timeout):
            raise TimeoutError("Local recognition worker timed out")
        return self.responses.recv()

    def _call(self, op, *args):
        with self.lock:
            try:
                self.requests.send((op, args))
                return self._receive(5)
            except (OSError, EOFError, TimeoutError):
                self._shutdown()
                raise RuntimeError("Local recognition worker unavailable") from None

    def track(self, frame, t):
        # Same resize as Tracker. Send only the pixels it will actually use.
        h, w = frame.shape[:2]
        if w > 640:
            frame = cv2.resize(
                frame, (640, round(640 * h / w)), interpolation=cv2.INTER_AREA
            )
        return self._call("track", frame, t)

    def tracker(self):
        return nullcontext(self.track)

    def recognise(self, event):
        return self._call("recognise", event)

    def predict(self, event):
        return self._call("predict", event)

    def _shutdown(self):
        self.requests.close()
        self.responses.close()
        self.process.join(timeout=1)
        if self.process.is_alive():
            self.process.terminate()
            self.process.join(timeout=2)

    def close(self):
        with self.lock:
            self._shutdown()
