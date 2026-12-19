import time
import socket
import numpy as np
import pytest
from isl import L, label
from isl.features import features, representation
from isl.predict import Stream, gate
from isl.segment import Segment
from isl.camera import Camera
from isl.evaluate import pair, summary
from isl.splits import split


def frame(t, seen=True):
    h = np.zeros((2, 21, 3))
    p = np.zeros((33, 4))
    if seen:
        h[1, 1, 1] = 0.3
    return t, h, p, np.array([False, seen, False])


def test_contract():
    assert all(label(v) == k for k, v in L.items())
    assert L[label(" THANKyou ")] == "Thank You"
    for word in ["Waiter", "Watermelon", "Paint"]:
        assert label(word) not in L
    a = split()
    for phase, n in zip(["train", "val", "test"], [10, 2, 3]):
        b = [x for x in a if x["split"] == phase]
        assert len({x["signer"] for x in b}) == n
        for k in L:
            assert sum(x["label"] == k for x in b) == n


def test_features():
    for seen in [True, False]:
        x, q = features([frame(t, seen) for t in [0, 0.03, 0.08, 0.18, 0.31, 0.4]])
        assert x.shape == (24, 140) and np.isfinite(x).all()
        assert np.all(x[:, 128:] == 0)
        assert representation(x[None], 86).shape == (1, 24, 86)
        assert q == int(seen)
    with pytest.raises(ValueError):
        features([frame(0), frame(0)])
    assert features([frame(0), frame(2)])[1] < 0.1


def test_velocity():
    f = []
    for i in range(24):
        t, h, p, m = frame(i * 0.06, i != 8)
        m[2] = True
        p[11:13, 3] = 1
        p[11, 0] = 0.4
        h[1, :, 0] = t
        f.append((t, h, p, m))
    x, _ = features(f)
    assert not x[8:10, -4:].any()
    assert np.isfinite(x).all()


@pytest.mark.parametrize(
    "sequence,count",
    [
        ("0" * 60, 0),
        ("1" * 90 + "0" * 8, 1),
        (("1" * 8 + "0" * 8) * 2, 2),
        ("11" + "0" * 10, 0),
    ],
)
def test_events(sequence, count):
    class Net:
        def predict(self, f):
            return "yes" if f else None

    s = Stream(Net())
    out = []
    for i, c in enumerate(sequence):
        event = s.step(frame(i * 0.08, c == "1"))
        if event:
            out.append(event)
    assert len(out) == count


def test_loss_and_reset():
    s = Segment()
    s.push(frame(0))
    s.push(frame(1, False))
    assert s.state == "Waiting"
    with pytest.raises(ValueError):
        s.push(frame(1))


def test_gate():
    for p, q, i in [
        ([0.5, 0.5], 1, -1),
        ([0.85, 0.15], 0.1, -1),
        ([0.6, 0.4], 1, -1),
        ([0.999, 0.001], 1, 0),
    ]:
        assert gate(np.array(p), q, 0.7, 0.1) == i


def test_pairing():
    refs = [(0, 1), (2, 3)]
    matches, extra = pair(refs, [(0, 1, 1, "no"), (0, 0.9, 1, "yes")])
    assert matches[0][3] == "no" and len(extra) == 1
    a = summary(
        ["yes", "no"],
        [
            dict(actual="yes", pred="no"),
            dict(actual="no", pred=None),
            dict(actual="x", pred="yes"),
        ],
    )
    assert a["wrong"] == 1 and a["retry"] == 1 and a["unknown_rate"] == 1


class Fake:
    def __init__(self, ok=True):
        self.ok = ok
        self.closed = False

    def isOpened(self):
        return self.ok

    def read(self):
        time.sleep(0.005)
        return True, np.zeros((4, 4, 3), np.uint8)

    def release(self):
        self.closed = True


class Tracker:
    def __enter__(self):
        return self

    def __exit__(self, *args):
        pass

    def __call__(self, im, t):
        return frame(t, False)


def test_camera(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(socket.socket, "connect", lambda *a: pytest.fail("network"))
    for ok in [False, True, True]:
        cap = Fake(ok)
        s = Camera(None, lambda _: cap, Tracker)
        time.sleep(0.14)
        assert s.poll()[0] == ("Waiting" if ok else "Unavailable")
        s.close()
        assert (
            cap.closed
            and not s.frames
            and not s.infer.is_alive()
            and not s.capture.is_alive()
        )
    assert not list(tmp_path.iterdir())


def test_hand_crossing_and_hold():
    f = []
    for i in range(24):
        t, h, p, m = frame(i * 0.06)
        m[:] = True
        p[11:13, 3] = 1
        p[11, 0] = 0.5
        h[0, 1, 1] = 0.2
        h[0, :, 0] = i / 24
        h[1, :, 0] = 1 - i / 24
        f.append((t, h, p, m))
    x, q = features(f)
    assert q == 1 and x[0, 134] < 0 < x[-1, 134]
    assert np.isfinite(x).all()


def test_corrupt(tmp_path, monkeypatch):
    from isl import sources, sha

    monkeypatch.setattr(sources, "V", tmp_path)
    p = tmp_path / "invalid.mp4"
    p.write_bytes(b"<html>")
    x = dict(path=p.name, bytes=p.stat().st_size, sha256=sha(p))
    assert not sources.valid(x)
    x["path"] = "changed.mp4"
    assert not sources.valid(x)


def test_independent_reconnects():
    a, b = Fake(), Fake()
    one = Camera(None, lambda _: a, Tracker)
    two = Camera(None, lambda _: b, Tracker)
    try:
        time.sleep(0.12)
        one.close()
        assert a.closed and not b.closed and two.poll()[0] == "Waiting"
    finally:
        two.close()
    assert b.closed


def test_stale_word():
    class Net:
        def predict(self, f):
            return "no" if f else None

    s = Stream(Net())
    for i in range(18):
        s.step(frame(i * 0.08, i < 9))
    assert s.word == "no"
    s.step(frame(1.44))
    assert s.word is None
    for i in range(19, 26):
        s.step(frame(i * 0.08, False))
    assert s.status == "Uncertain" and s.word is None


def test_preview_is_display_only():
    from isl.camera import render

    im = np.zeros((120, 180, 3), np.uint8)
    im[:, :30] = [22, 74, 95]
    original = im.copy()
    h = np.zeros((2, 21, 3))
    h[0, :, 0] = np.linspace(0.3, 0.8, 21)
    h[0, :, 1] = 0.5
    np.testing.assert_array_equal(render(im, True), original[:, ::-1])
    annotated = render(im, False, (h, [True, False]))
    assert np.any(annotated != original)
    np.testing.assert_array_equal(im, original)
    np.testing.assert_array_equal(
        render(im, True, (h, [True, False])), annotated[:, ::-1]
    )


def test_preview_while_inference_busy():
    from threading import Event

    done = Event()

    class Slow(Tracker):
        def __call__(self, im, t):
            done.wait(1)
            return frame(t, False)

    class Moving(Fake):
        n = 0

        def read(self):
            self.n += 1
            time.sleep(0.01)
            return True, np.full((20, 20, 3), self.n % 255, np.uint8)

    capture = Moving()
    indices = []

    def factory(i):
        indices.append(i)
        return capture

    camera = Camera(None, factory, Slow, index=2)
    try:
        time.sleep(0.12)
        first = camera.preview()
        time.sleep(0.1)
        second = camera.preview()
        assert indices == [2] and first is not None and second is not None
        assert not np.array_equal(first, second) and len(camera.frames) == 1
    finally:
        done.set()
        camera.close()
    assert (
        camera.preview() is None
        and not camera.frames
        and camera.tracked is None
        and capture.closed
    )


def test_preview_error_cleanup():
    class Lost(Fake):
        def read(self):
            return False, None

    for cap, message in [
        (Fake(False), "Could not open camera 3"),
        (Lost(), "stopped sending frames"),
    ]:
        cam = Camera(None, lambda _: cap, Tracker, index=3)
        assert cam.stop.wait(1)
        cam.close()
        assert message in cam.error and cam.preview() is None and cam.poll()[1] is None
        assert cap.closed


def test_offline_voice_clips():
    import io
    import wave
    from isl.ui import voice_clip

    for word in L:
        with wave.open(io.BytesIO(voice_clip(word))) as clip:
            assert clip.getnchannels() == 1
            assert clip.getnframes() > clip.getframerate() // 4
            assert any(clip.readframes(clip.getnframes()))
