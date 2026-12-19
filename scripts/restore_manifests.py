"""Restore the two local CSV indexes from the published split report, offline."""

import csv

from isl import L, M, R, REV


def main():
    with (R / "splits.csv").open(newline="") as source:
        rows = list(csv.DictReader(source))
    if len(rows) != 244 or any(row["revision"] != REV for row in rows):
        raise ValueError("Expected the complete pinned ISL500 split report")
    M.mkdir(parents=True, exist_ok=True)
    for kind, known in (("targets", True), ("negatives", False)):
        path = M / f"isl500_{kind}.csv"
        if path.exists():
            continue
        with path.open("x", newline="") as output:
            writer = csv.DictWriter(
                output, ["path", "label", "signer", "bytes", "sha256"],
                extrasaction="ignore",
            )
            writer.writeheader()
            writer.writerows(row for row in rows if (row["label"] in L) == known)


if __name__ == "__main__":
    main()
