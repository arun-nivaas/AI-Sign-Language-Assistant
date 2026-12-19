import json
import shutil
import pytest
import numpy as np
from isl import ROOT, V
from isl.sources import valid, supplement
from isl.splits import split
from isl.tracking import Tracker, decode, read, cache
from isl.features import features
from isl.predict import Model

pytestmark = pytest.mark.integration


def test_include():
    assert len(supplement()["labels"]) == 91


def test_videos():
    missing = [x["path"] for x in split() if not valid(x)]
    assert not missing, missing


def test_parity():
    x = next((x for x in split() if x["split"] == "train" and cache(x).exists()), None)
    if not x:
        pytest.skip("No prepared train clip")
    with Tracker() as tracker:
        f = [tracker(im, t) for im, t in decode(V / x["path"])]
    ref = read(x)
    np.testing.assert_allclose(features(f)[0], features(ref)[0], atol=1e-4)
    if (ROOT / "models/active.json").exists():
        model = Model()
        assert model.predict(f) == model.predict(ref)


def test_bundle(tmp_path):
    if not (ROOT / "models/active.json").exists():
        pytest.skip("No frozen release")
    m = Model()
    d = tmp_path / "model"
    shutil.copytree(m.path, d)
    p = d / "bundle.json"
    b = json.loads(p.read_text())
    b["labels"].reverse()
    p.write_text(json.dumps(b))
    with pytest.raises(ValueError):
        Model(d)
    shutil.copyfile(m.path / "bundle.json", p)
    (d / "scale.npz").write_bytes(b"bad")
    with pytest.raises(ValueError):
        Model(d)


def test_app():
    from streamlit.testing.v1 import AppTest

    a = AppTest.from_file(str(ROOT / "app.py"), default_timeout=50).run()
    assert not a.exception
    if (ROOT / "models/active.json").exists():
        assert a.button[0].label == "Enable camera"
        assert not a.radio and not a.get("video")
        assert not a.selectbox
        assert "cam" not in a.session_state
    else:
        assert a.get("bidi_component")


def test_privacy(monkeypatch, tmp_path):
    import socket, builtins, io, time
    from isl.camera import Camera

    if not (ROOT / "models/active.json").exists():
        pytest.skip("No frozen model")
    m = Model()
    x = next(x for x in split() if x["split"] == "train")
    f = read(x)

    class Replay:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            pass

        def __call__(self, i, t):
            return (t, *f[i][1:])

    class Cap:
        i = 0
        closed = False

        def isOpened(self):
            return True

        def read(self):
            time.sleep(0.08)
            self.i += 1
            return True, min(self.i, len(f) - 1)

        def release(self):
            self.closed = True

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(socket.socket, "connect", lambda *a: pytest.fail("network"))
    writes = []

    def guard(fn):
        def wrapped(file, mode="r", *args, **kw):
            if any(c in mode for c in "wax+"):
                writes.append(str(file))
            return fn(file, mode, *args, **kw)

        return wrapped

    monkeypatch.setattr(builtins, "open", guard(builtins.open))
    monkeypatch.setattr(io, "open", guard(io.open))
    cap = Cap()
    cam = Camera(m, lambda _: cap, Replay)
    try:
        deadline = time.monotonic() + 9
        while time.monotonic() < deadline:
            state = cam.poll()[0]
            if state in ("Recognised", "Uncertain"):
                break
            time.sleep(0.05)
        assert state in ("Recognised", "Uncertain")
    finally:
        cam.close()
    assert cap.closed and not writes and not list(tmp_path.iterdir())


def test_camera_settings():
    from streamlit.testing.v1 import AppTest

    if not (ROOT / "models/active.json").exists():
        pytest.skip("No frozen release")
    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60).run()
    assert not app.text_input and not app.text_area
    assert [button.label for button in app.button] == ["Enable camera"]
    app.toggle(key="mirror").set_value(False).run()
    app.toggle(key="outlines").set_value(True).run()
    assert not app.exception and "cam" not in app.session_state
    assert not app.toggle(key="mirror").value and app.toggle(key="outlines").value


def test_local_runtime_parity():
    from isl.runtime import LocalRuntime
    from isl.segment import trim

    x = next(x for x in split() if x["split"] == "val" and x["label"] == "hello")
    runtime = LocalRuntime()
    try:
        with runtime.tracker() as track:
            frames = [track(im, t) for im, t in decode(V / x["path"])]
        expected = read(x)
        np.testing.assert_allclose(
            features(trim(frames))[0], features(trim(expected))[0], atol=1e-4
        )
        assert runtime.predict(frames) == Model().predict(expected)
    finally:
        runtime.close()
    assert not runtime.process.is_alive()


def test_archived_examples():
    from isl import L, R, sha
    import csv

    with (R / "guide_sources.csv").open() as f:
        examples = list(csv.DictReader(f))
    assert set(x["file"] for x in examples) == {key + ".webm" for key in L}
    for x in examples:
        assert sha(ROOT / "assets/examples" / x["file"]) == x["sha256"]
        assert int(x["frames"]) > 5


def test_source_only_startup(monkeypatch, tmp_path):
    """A source deployment must render without loading the native camera stack."""
    import sys
    from streamlit.testing.v1 import AppTest

    monkeypatch.setitem(sys.modules, "cv2", None)
    from isl import ui

    monkeypatch.setattr(ui, "ROOT", tmp_path)
    app = AppTest.from_file(str(ROOT / "app.py")).run()
    assert not app.exception
    assert app.get("bidi_component") and not app.warning
    assert not app.button
