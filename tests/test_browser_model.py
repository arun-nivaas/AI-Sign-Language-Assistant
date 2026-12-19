"""Compare browser preprocessing and all six exported votes with the frozen release."""
import json
import shutil
import subprocess

import numpy as np
import pytest

from isl import ROOT
from isl.features import features, representation
from isl.predict import Model
from isl.segment import trim
from isl.splits import split
from isl.tracking import read


@pytest.mark.integration
def test_browser_model():
    directory = ROOT / "src/isl/browser"
    model = json.loads((directory / "model.json").read_text())
    if not shutil.which("node") or not (ROOT / "models/active.json").exists():
        pytest.skip("Requires Node and the frozen model")
    net = Model()
    assert net.path.name == model["source"]
    model["votes"] = [json.loads((directory / f"vote{i}.json").read_text()) for i in range(6)]
    clips = [trim(read(x)) for x in split() if x["split"] == "val"]
    samples = np.stack([features(clip)[0] for clip in clips])
    payload = [
        [dict(t=float(t), hands=[hand.tolist() if ok else None for hand, ok in zip(h, m)],
              shoulders=p[11:13, [0, 1, 3]].tolist() if m[2] else None)
         for t, h, p, m in clip] for clip in clips
    ]
    js = (directory / "model.js").read_text() + (directory / "features.js").read_text()
    js += """
    const [model, clips] = JSON.parse(require('fs').readFileSync(0, 'utf8'));
    const score = classifier(model), rows = clips.map(features);
    console.log(JSON.stringify([rows,rows.map(score)]));
    """
    out = subprocess.check_output(["node", "-e", js], text=True, input=json.dumps([model, payload]))
    rows, scores = json.loads(out)
    np.testing.assert_allclose(rows, representation(samples, 86), atol=1e-5)
    np.testing.assert_allclose(scores, net.scores(samples), atol=1e-5)
