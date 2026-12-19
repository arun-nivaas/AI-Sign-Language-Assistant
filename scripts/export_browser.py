"""Export the active six-member, 86-feature ensemble for browser inference."""

import base64
import io
import json
import zipfile

import h5py
import numpy as np

from isl import ROOT, L, sha

OUT = ROOT / "src/isl/browser"


def encode(values):
    return base64.b64encode(np.asarray(values, dtype="<f4").tobytes()).decode()


def export():
    active = json.loads((ROOT / "models/active.json").read_text())
    folder = ROOT / "models/runs" / active["id"]
    assert sha(folder / "bundle.json") == active["hash"]
    bundle = json.loads((folder / "bundle.json").read_text())
    for filename, digest in bundle["hashes"].items():
        assert sha(folder / filename) == digest
    scale = np.load(folder / "scale.npz")
    assert scale["mean"].size == 86 and bundle["labels"] == list(L)
    meta = dict(source=active["id"], labels=L, gate=bundle["gate"],
                mean=encode(scale["mean"]), std=encode(scale["std"]))
    with zipfile.ZipFile(folder / "model.keras") as archive:
        weights = archive.read("model.weights.h5")
    with h5py.File(io.BytesIO(weights)) as net:
        for i in range(6):
            name = "functional" + (f"_{i}" if i else "")
            layers = net[f"layers/{name}/layers"]

            def params(layer):
                group = layers[layer + "/vars"]
                return [encode(group[str(k)]) for k in range(len(group))]

            vote = {"output": params("dense_1" if i < 2 else "dense")}
            if i < 2:
                vote["pool"] = params("dense")
            elif i < 4:
                vote["gru"] = params("gru/cell")
            else:
                vote["conv"] = params("conv1d")
                for direction in ("forward", "backward"):
                    vote[direction] = params(f"bidirectional/{direction}_layer/cell")
            (OUT / f"vote{i}.json").write_text(json.dumps(vote))
    (OUT / "model.json").write_text(json.dumps(meta, indent=2))


if __name__ == "__main__":
    export()
