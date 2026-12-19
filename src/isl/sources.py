from concurrent.futures import ThreadPoolExecutor
import time
from . import M, V, R, REV, sha, label, ROOT, L
from .splits import groups, write, split, rows

REPO = "ISL500/ISL-DATA"


def targets():
    """Rebuild a missing starter index only from the academic release."""
    path = M / "isl500_targets.csv"
    if path.exists():
        return
    from huggingface_hub import HfApi

    api = HfApi(token=False)
    found = []
    for signer in sorted(groups):
        # list_repo_tree paginates internally.
        for entry in api.list_repo_tree(
            REPO, f"Videos/{signer}", revision=REV, repo_type="dataset"
        ):
            name = entry.path.split("/")[-1]
            key = label(name.split("__")[0])
            if name.endswith(".mp4") and key in L:
                found.append(
                    dict(
                        path=entry.path,
                        label=key,
                        signer=signer,
                        bytes=entry.size,
                        sha256=entry.lfs.sha256,
                    )
                )
    if len(found) != 180 or sum(x["bytes"] for x in found) != 2945183592:
        raise ValueError("Pinned source does not match the starter inventory")
    M.mkdir(parents=True, exist_ok=True)
    write(path, sorted(found, key=lambda x: x["path"]))


def negatives():
    from huggingface_hub import HfApi

    p = M / "isl500_negatives.csv"
    if p.exists():
        return
    a = []
    for phase, words in zip(
        ("train", "val", "test"),
        (
            "accept bad call change clean cold comb cry",
            "drink eat deaf beautiful better book breathe careful",
            "evening cure bath before close dance adult accident",
        ),
    ):
        for s in [s for s, g in groups.items() if g == phase][:3]:
            by = {}
            for f in HfApi(token=False).list_repo_tree(
                REPO, f"Videos/{s}", revision=REV, repo_type="dataset"
            ):
                key = label(f.path.split("/")[-1].split("__")[0])
                if key in words.split():
                    by.setdefault(
                        key,
                        dict(
                            path=f.path,
                            label=key,
                            signer=s,
                            bytes=f.size,
                            sha256=f.lfs.sha256,
                        ),
                    )
            a.extend(by.values())
    assert len(a) >= 35
    write(p, a)


def valid(x):
    p = V / x["path"]
    if not p.is_file() or p.stat().st_size != int(x["bytes"]) or sha(p) != x["sha256"]:
        return False
    import cv2

    c = cv2.VideoCapture(str(p))
    try:
        return c.read()[0]
    finally:
        c.release()


def fetch(kind):
    from huggingface_hub import hf_hub_download

    targets()
    if kind == "negatives":
        negatives()
    split()

    def get(x):
        path = x["path"]
        if valid(x):
            return
        if (V / path).exists():
            return path + " invalid existing file"
        for delay in [1, 3, 9]:
            try:
                hf_hub_download(
                    REPO,
                    path,
                    repo_type="dataset",
                    revision=REV,
                    token=False,
                    local_dir=V,
                )
                if valid(x):
                    print("verified", path, flush=True)
                    return
                return path + " integrity failure"
            except Exception as e:
                error = type(e).__name__ + str(
                    getattr(getattr(e, "response", None), "status_code", "")
                )
                print(path, error, flush=True)
                time.sleep(delay)
        return path + " " + error

    with ThreadPoolExecutor(5) as pool:
        errors = list(filter(None, pool.map(get, rows(kind))))
    (R / f"{kind}_errors.txt").write_text("\n".join(errors))
    if errors:
        raise RuntimeError(f"{len(errors)} failures, retry fetch --{kind}")


def supplement():
    import numpy as np
    import csv
    from collections import Counter

    d = ROOT / "data/external/include"
    with (d / "clips.csv").open() as f:
        a = list(csv.DictReader(f))
    z = np.load(d / "include_5words_24f.npz", allow_pickle=False)
    assert (
        len(a) == 91
        and z["hands"].shape == (91, 24, 2, 21, 3)
        and z["pose"].shape == (91, 24, 33, 4)
        and z["present"].shape == (91, 24, 3)
    )
    for k in ["hands", "pose", "seconds"]:
        assert np.isfinite(z[k]).all()
    for k, c in [("labels", "label"), ("split", "split"), ("source", "source")]:
        assert list(z[k]) == [x[c] for x in a]
    assert Counter(z["split"]) == dict(train=65, val=8, test=18)
    assert Counter(z["labels"]) == dict(
        hello=21, thankyou=21, doctor=14, goodmorning=21, medicine=14
    )
    assert len(set(z["source"])) == 91
    return z


def audit():
    from collections import Counter

    targets()
    a = split()
    missing = [x["path"] for x in a if not valid(x)]
    (R / "missing.txt").write_text("\n".join(missing))
    msg = f"""# Public data inventory
ISL500/ISL-DATA at {REV}, research and academic use only per repository README.
{len(a)} unique manifest hashes, {len(a) - len(missing)} verified files (size, SHA-256, first decoded frame). See missing.txt and splits.csv.
Seed 42. Target bytes 2945183592. Negative bytes {sum(int(x["bytes"]) for x in a[180:])}.
Class counts by partition {dict(Counter((x["split"], x["label"]) for x in a))}.
Filename matches only. Sign variants remain unverified. No real idle source included.
"""
    if (ROOT / "data/external/include/clips.csv").exists():
        z = supplement()
        msg += f"\nINCLUDE separate, 91 distinct records, 65/8/18. Missing left/right/pose observations {(~z['present']).sum((0, 1)).tolist()}. Frames without hands {(~z['present'][:, :, :2].any(2)).sum()}. Community extraction, ten extension discrepancies, identities unknown."
    (R / "data_audit.md").write_text(msg)
    print(msg)


def duplicates():
    """Screen distinct hashes for nearly identical video frames before fitting."""
    import cv2
    import numpy as np
    from . import dump

    path = R / "fingerprints.json"
    import json

    store = json.loads(path.read_text()) if path.exists() else {}
    items = []
    for x in split():
        key = x["sha256"]
        if key not in store:
            if not valid(x):
                continue
            cap = cv2.VideoCapture(str(V / x["path"]))
            bits = []
            try:
                for frac in [0.27, 0.45, 0.6]:
                    cap.set(
                        cv2.CAP_PROP_POS_FRAMES,
                        int(frac * cap.get(cv2.CAP_PROP_FRAME_COUNT)),
                    )
                    ok, im = cap.read()
                    if not ok:
                        raise ValueError(x["path"])
                    gray = cv2.resize(
                        cv2.cvtColor(im, cv2.COLOR_BGR2GRAY),
                        (17, 16),
                        interpolation=cv2.INTER_AREA,
                    )
                    bits.extend((gray[:, 1:] > gray[:, :-1]).ravel())
                store[key] = np.packbits(bits).tobytes().hex()
            finally:
                cap.release()
            dump(path, store)
        items.append((x, int(store[key], 16)))
    collisions = [
        (x["path"], y["path"])
        for i, (x, a) in enumerate(items)
        for y, b in items[:i]
        if x["split"] != y["split"] and (a ^ b).bit_count() < 24
    ]
    dump(R / "duplicates.json", dict(checked=len(items), suspects=collisions))
    if collisions:
        raise ValueError("Inspect cross-split near duplicates")
