from pathlib import Path
import os
import json
import hashlib

ROOT = Path(__file__).resolve().parents[2]
R = ROOT / "reports"
M = ROOT / "data/manifests"
V = ROOT / "data/external/isl500"
L = json.loads((ROOT / "config/labels.json").read_text())
REV = "bf1fc5a65ce5ccccdd25eba01f55558db2ccbf32"
for k, v in dict(
    HF_HUB_DISABLE_TELEMETRY="1",
    HF_HUB_DISABLE_XET="1",
    HF_HUB_DOWNLOAD_TIMEOUT="90",
    TF_CPP_MIN_LOG_LEVEL="3",
    TF_NUM_INTRAOP_THREADS="3",
    TF_NUM_INTEROP_THREADS="2",
    MPLCONFIGDIR=str(ROOT / ".cache/mpl"),
).items():
    os.environ.setdefault(k, v)


def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def dump(p, x):
    p.write_text(json.dumps(x, indent=2))


def label(s):
    return "".join(s.lower().split())


import tomllib

C = tomllib.loads((ROOT / "config/settings.toml").read_text())
