import numpy as np
import json
from . import ROOT, C, L, sha
from .features import features, ORDER, representation
from .segment import Segment, trim


def tf_setup():
    import tensorflow as tf

    for d in tf.config.list_physical_devices("GPU"):
        try:
            tf.config.experimental.set_memory_growth(d, True)
        except RuntimeError:
            pass
    return tf


def gate(probs, q, threshold, margin):
    i = int(np.argmax(probs))
    delta = probs[i] - np.partition(probs, -2)[-2]
    return (
        i
        if q >= C["quality"] and probs[i] >= threshold and delta >= margin and delta > 0
        else -1
    )


def signature():
    import mediapipe as mp

    return dict(
        schema=ORDER,
        derived86="elevated detected hand xyz, five tip lengths, four adjacent spans, five finger lengths, four thumb distances, wrist xy, count, absolute separation",
        pairing="highest interval IoU >= 0.30, greedy then reference and event order, no class information",
        protocol=sha(ROOT / "src/isl/evaluate.py"),
        settings=C,
        tracker=mp.__version__,
        assets=sha(ROOT / "config/assets.sha256"),
        labels=sha(ROOT / "config/labels.json"),
        samples=24,
        sampling="linear time, max gap 210 ms, unmirrored RGB",
        code={
            n: sha(ROOT / f"src/isl/{n}.py")
            for n in ["tracking", "features", "segment", "predict"]
        },
    )


class Model:
    def __init__(self, path=None):
        tf = tf_setup()
        if path is None:
            active = json.loads((ROOT / "models/active.json").read_text())
            path = ROOT / "models/runs" / active["id"]
            if sha(path / "bundle.json") != active["hash"]:
                raise ValueError("Bundle changed")
        for line in (ROOT / "config/assets.sha256").read_text().splitlines():
            checksum, name = line.split()
            if sha(ROOT / name) != checksum:
                raise ValueError("Incompatible tracker")
        self.path = path
        b = self.b = json.loads((path / "bundle.json").read_text())
        self.labels = b["labels"]
        if (
            b["signature"] != signature()
            or b["lock"] != sha(ROOT / "uv.lock")
            or self.labels != [k for k in L if k in self.labels]
            or any(sha(path / n) != s for n, s in b["hashes"].items())
        ):
            raise ValueError("Incompatible model bundle")
        scale = np.load(path / "scale.npz", allow_pickle=False)
        self.mean, self.std = scale["mean"], scale["std"]
        self.net = tf.keras.models.load_model(path / "model.keras", compile=False)
        if self.net.output_shape[-1] != len(self.labels) or self.net.input_shape[
            1:
        ] != (24, len(self.mean)):
            raise ValueError("Output or input mismatch")

    def scores(self, X):
        return self.net(
            ((representation(X, len(self.mean)) - self.mean) / self.std).clip(-5, 5),
            training=False,
        ).numpy()

    def predict(self, frames):
        if len(frames) < 4:
            return None
        x, q = features(trim(frames))
        i = gate(self.scores(x[None])[0], q, *self.b["gate"])
        return self.labels[i] if i >= 0 else None


class Stream:
    def __init__(self, model):
        self.model = model
        self.seg = Segment()
        self.status = "Waiting"
        self.word = None

    def step(self, f):
        event = self.seg.push(f)
        if event is not None:
            self.status = "Scoring"
            self.word = self.model.predict(event)
            self.status = "Recognised" if self.word else "Uncertain"
            return (event[0][0], event[-1][0], f[0], self.word) if event else None
        if self.seg.state in ("Tracking", "Collecting"):
            self.word = None
            self.status = self.seg.state
        elif self.seg.state == "Waiting" and self.status not in (
            "Recognised",
            "Uncertain",
        ):
            self.status = "Waiting"
