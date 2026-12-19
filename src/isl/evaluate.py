import time
import json
import numpy as np
from sklearn.metrics import f1_score
from . import ROOT, R, sha, dump
from .predict import Model, Stream
from .train import BASE, dataset
from .splits import write
from .segment import trim


def overlap(a, b):
    return max(0, min(a[1], b[1]) - max(a[0], b[0])) / max(
        1e-8, max(a[1], b[1]) - min(a[0], b[0])
    )


def pair(refs, events):
    matches = {}
    used = set()
    for cost, i, j in sorted(
        (-overlap(a, b), i, j) for i, a in enumerate(refs) for j, b in enumerate(events)
    ):
        if -cost < 0.3:
            break
        if i not in matches and j not in used:
            matches[i] = events[j]
            used.add(j)
    return matches, [b for j, b in enumerate(events) if j not in used]


def summary(labels, rows):
    known = [x for x in rows if x["actual"] in labels]
    other = [x for x in rows if x["actual"] not in labels]
    c = sum(x["actual"] == x["pred"] for x in known)
    a = sum(x["pred"] is not None for x in known)
    u = sum(x["pred"] is not None for x in other)
    return dict(
        correct=c,
        wrong=a - c,
        retry=len(known) - a,
        total=len(known),
        accepted=a,
        accepted_accuracy=c / a if a else None,
        first_attempt=c / len(known) if known else None,
        false_accept=u,
        unknown=len(other),
        unknown_rate=u / len(other) if other else None,
    )


def automatic(model, clips, speed=1, gap=False):
    stream = Stream(model)
    events = []
    refs = []
    offset = 0
    frames = 0
    start = time.monotonic()
    for x, f in clips:
        active = trim(f)
        refs.append(
            (
                offset + (active[0][0] - f[0][0]) / speed,
                offset + (active[-1][0] - f[0][0]) / speed,
            )
        )
        for i, (t, h, p, m) in enumerate(f):
            if gap and i % 9 == 5:
                continue
            stamp = offset + (t - f[0][0]) / speed
            event = stream.step((stamp, h, p, m))
            frames += 1
            if event:
                events.append(event)
        for k in range(1, 8):
            event = stream.step(
                (
                    stamp + k * 0.083,
                    np.zeros_like(h),
                    np.zeros_like(p),
                    np.zeros_like(m),
                )
            )
            if event:
                events.append(event)
        offset = stamp + 0.67
    elapsed = time.monotonic() - start
    matches, extra = pair(refs, events)
    rows = [
        dict(
            path=x["path"],
            signer=x["signer"],
            actual=x["label"],
            pred=matches[i][3] if i in matches else None,
            matched=i in matches,
        )
        for i, (x, f) in enumerate(clips)
    ]
    # Count any overlapping accepted extra on an unfamiliar attempt
    # conservatively, including cases rejected by the IoU pairing rule.
    for i, r in enumerate(rows):
        if r["actual"] not in model.labels and r["pred"] is None:
            r["pred"] = next(
                (e[3] for e in events if e[3] and overlap(refs[i], e) > 0), None
            )
    lag = [float(b[2] - refs[i][1]) for i, b in matches.items() if b[3]]
    return dict(
        **summary(model.labels, rows),
        unmatched=len(refs) - len(matches),
        rejected=sum(b[3] is None for b in events),
        extra=sum(b[3] is not None for b in extra),
        duplicates=sum(
            b[3] is not None and any(overlap(refs[i], b) > 0 for i in matches)
            for b in extra
        ),
        premature=sum(x < 0 for x in lag),
        latency_s_p50_p95=np.percentile(lag, [50, 95]).tolist() if lag else None,
        cached_frames=frames,
        reference_intervals=refs,
        emissions=events,
        simulated_blank_frames=7 * len(clips),
        cached_fps=frames / elapsed,
        rows=rows,
    )


def run(cmd, part, source="isl500"):
    if (cmd, part) not in [("replay", "val"), ("evaluate", "test")]:
        raise ValueError("Use replay val or frozen evaluate test")
    if part == "val":
        info = json.loads((BASE / f"{source}_candidate.json").read_text())
        model = Model(BASE / "runs" / info["id"])
    else:
        model = Model()
        if model.b["source"] != source:
            raise ValueError("Wrong frozen source")
        if (model.path / "test.json").exists():
            raise ValueError("Already evaluated. See test.json")
    labels, clips = dataset(source, [part])
    if (
        sha(
            R / "splits.csv"
            if source == "isl500"
            else ROOT / "data/external/include/clips.csv"
        )
        != model.b["split_sha"]
        or sha(ROOT / "uv.lock") != model.b["lock"]
    ):
        raise ValueError("Split or dependencies changed")
    if source == "isl500":
        from .tracking import Tracker, decode, V

        start = time.monotonic()
        with Tracker() as tr:
            clips = [
                (x, [tr(im, t) for im, t in decode(V / x["path"])]) for x, _ in clips
            ]
        fps = sum(len(f) for x, f in clips) / (time.monotonic() - start)
    else:
        fps = None
    rows = [
        dict(
            path=x["path"], signer=x["signer"], actual=x["label"], pred=model.predict(f)
        )
        for x, f in clips
    ]
    known = [x for x in rows if x["actual"] in labels]
    matrix = [
        {
            "actual": k,
            **{
                j: sum(r["actual"] == k and (r["pred"] or "reject") == j for r in known)
                for j in labels + ["reject"]
            },
        }
        for k in labels
    ]
    report = dict(
        source=source,
        version=model.path.name,
        model_hash=sha(model.path / "model.keras"),
        split_hash=model.b["split_sha"],
        isolated=summary(labels, rows),
        macro_f1=f1_score(
            [x["actual"] for x in known],
            [x["pred"] or "reject" for x in known],
            labels=labels,
            average="macro",
            zero_division=0,
        ),
        by_signer={
            s: summary(labels, [x for x in rows if x["signer"] == s])
            for s in sorted(set(x["signer"] for x in rows))
        },
        by_word={
            k: summary(labels, [x for x in rows if x["actual"] == k]) for k in labels
        },
        tracker_fps=fps,
        dropped=0,
        automatic=automatic(model, clips),
        isolated_rows=rows,
    )
    report["repetition"] = automatic(model, clips[:1] * 2)
    if part == "val":
        if source == "isl500":
            from .tracking import Tracker, decode, V
            import cv2

            with Tracker() as tr:
                dim = [
                    (
                        x,
                        [
                            tr(cv2.convertScaleAbs(im, alpha=0.65), t)
                            for im, t in decode(V / x["path"])
                        ],
                    )
                    for x, _ in clips[:3]
                ]
            report["dim_validation_subset"] = automatic(model, dim)
        report["fast"] = automatic(model, clips, 1.2)
        report["slow"] = automatic(model, clips, 0.8)
        report["loss"] = automatic(model, clips, gap=True)
    print(
        report["isolated"],
        {
            k: v
            for k, v in report["automatic"].items()
            if k not in ("rows", "reference_intervals", "emissions")
        },
    )
    dump(model.path / f"{part}.json", report)
    prefix = ("" if source == "isl500" else "include_") + (
        "val_" if part == "val" else ""
    )
    dump(R / f"{prefix}metrics.json", report)
    write(R / f"{prefix}confusion.csv", matrix)
