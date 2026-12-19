"""Run the UI capture path at wall-clock speed using only validation footage."""

from concurrent.futures import ThreadPoolExecutor
from time import monotonic, sleep
import cv2
import numpy as np
from isl import V, R, L, dump
from isl.splits import split
from isl.runtime import LocalRuntime
from isl.camera import Camera
from isl.evaluate import summary


def decode_file(x):
    cap = cv2.VideoCapture(str(V / x["path"]))
    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        frames = []
        while True:
            ok, image = cap.read()
            if not ok:
                break
            h, w = image.shape[:2]
            if w > 640:
                image = cv2.resize(
                    image, (640, round(h * 640 / w)), interpolation=cv2.INTER_AREA
                )
            frames.append(image)
        assert frames
        return frames, fps
    finally:
        cap.release()


class ValidationCapture:
    def __init__(self, items, pool):
        self.items = items
        self.pool = pool
        self.index = -1
        self.next = pool.submit(decode_file, items[0])
        self.done = False
        self.stream = self.feed()

    def isOpened(self):
        return True

    def read(self):
        return next(self.stream)

    def release(self):
        self.stream.close()

    def feed(self):
        for i, x in enumerate(self.items):
            frames, fps = self.next.result()
            if i + 1 < len(self.items):
                self.next = self.pool.submit(decode_file, self.items[i + 1])
            self.index = i
            start = monotonic()
            for k, im in enumerate(frames):
                sleep(max(0, start + k / fps - monotonic()))
                yield True, im
            blank = np.zeros_like(frames[-1])
            for k in range(30):
                sleep(1 / 30)
                yield True, blank
        self.done = True
        while True:
            sleep(1 / 30)
            yield True, blank


def run():
    items = [x for x in split() if x["split"] == "val"]
    model = LocalRuntime()
    results = [
        dict(path=x["path"], actual=x["label"], pred=None, outputs=[]) for x in items
    ]
    try:
        with ThreadPoolExecutor(1) as pool:
            source = ValidationCapture(items, pool)
            cam = Camera(model, open_camera=lambda index: source)
            previous = None
            try:
                while not source.done:
                    state, word, _ = cam.poll()
                    if state == "Unavailable":
                        raise RuntimeError(cam.error)
                    if word and word != previous:
                        row = results[source.index]
                        row["outputs"].append(word)
                        row["pred"] = row["outputs"][0]
                    previous = word
                    sleep(0.02)
            finally:
                cam.close()
    finally:
        model.close()
    data = dict(
        version=model.path.name,
        first_output=summary(list(L), results),
        extra=sum(max(0, len(x["outputs"]) - 1) for x in results),
        rows=results,
    )
    dump(R / "realtime_retry_validation.json", data)
    print(data["first_output"], data["extra"])


if __name__ == "__main__":
    run()
