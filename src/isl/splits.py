import random
import csv
from . import M, R, L, REV, label

people = [f"User{i:03}" for i in range(1, 16)]
random.Random(42).shuffle(people)
groups = dict(zip(people, ["train"] * 10 + ["val"] * 2 + ["test"] * 3))


def rows(kind="targets"):
    with (M / f"isl500_{kind}.csv").open() as f:
        return list(csv.DictReader(f))


def write(p, a):
    with p.open("w") as f:
        w = csv.DictWriter(f, a[0])
        w.writeheader()
        w.writerows(a)


def split():
    a = rows()
    assert len(a) == 180 and sum(int(x["bytes"]) for x in a) == 2945183592
    assert len(set((x["signer"], x["label"]) for x in a if x["label"] in L)) == 180
    if (M / "isl500_negatives.csv").exists():
        a += rows("negatives")
    seen = set()
    unknown = {}
    for x in a:
        s = x["signer"]
        name = x["path"].split("/")[-1]
        word, *rest, clip = name.split("__")
        session = rest[0] if rest else "unknown"
        assert (
            x["path"] == f"Videos/{s}/{name}"
            and label(word) == x["label"]
            and clip.endswith(".mp4")
        )
        assert x["sha256"] not in seen and len(bytes.fromhex(x["sha256"])) == 32
        seen.add(x["sha256"])
        x.update(split=groups[s], group=s, session=session, revision=REV)
        if x["label"] not in L:
            assert unknown.setdefault(x["label"], groups[s]) == groups[s]
    write(R / "splits.csv", a)
    return a
