"""Make small offline examples from pinned ISL500 validation MP4s only."""

import cv2
from isl import ROOT, L, R, V, sha
from isl.splits import rows, write
from isl.sources import valid
from isl.tracking import decode


def build():
    folder = ROOT / "assets" / "examples"
    folder.mkdir(exist_ok=True, parents=True)
    records = []
    for x in rows():
        if x["signer"] != "User005" or x["label"] not in L:
            continue
        if not valid(x):
            raise ValueError("Unverified video")
        path = folder / (x["label"] + ".webm")
        writer = cv2.VideoWriter(
            str(path), cv2.VideoWriter_fourcc(*"VP80"), 12, (640, 360)
        )
        if not writer.isOpened():
            raise RuntimeError("VP8 encoder unavailable")
        count = 0
        try:
            for im, t in decode(V / x["path"]):
                writer.write(cv2.resize(im, (640, 360), interpolation=cv2.INTER_AREA))
                count += 1
        finally:
            writer.release()
        cap = cv2.VideoCapture(str(path))
        decoded = 0
        while cap.read()[0]:
            decoded += 1
        cap.release()
        if decoded != count or decoded < 4:
            raise ValueError(path.name)
        records.append(
            dict(
                source=x["path"],
                source_sha=x["sha256"],
                file=path.name,
                frames=count,
                sha256=sha(path),
            )
        )
    assert len(records) == len(L)
    write(R / "guide_sources.csv", records)


if __name__ == "__main__":
    build()
