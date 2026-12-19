"""Reproduce interactive policy comparisons on public validation inputs only."""

from collections import Counter

import numpy as np

from isl import R, dump
from isl.evaluate import pair, summary
from isl.predict import Model, Stream, gate
from isl.recognition import POLICY, Decision, InteractiveStream, decide, views
from isl.segment import trim
from isl.train import dataset


def compare(model, clips, policy, loss=False):
    # Batch model calls after online segmentation. Neither stream uses predictions
    # to set event boundaries. Never supply source identities to the recogniser.
    collected = []

    class Recorder:
        def predict(self, event):
            if not event:
                return None
            collected.append(views(event))
            return str(len(collected) - 1)

        def recognise(self, event):
            return Decision(self.predict(event), "collected")

    stream = policy(Recorder())
    refs = []
    events = []
    offset = 0
    partial = 0
    for x, f in clips:
        active = trim(f)
        refs.append((offset + active[0][0] - f[0][0], offset + active[-1][0] - f[0][0]))
        for k, (t, h, p, m) in enumerate(f):
            if loss and k % 9 == 5:
                continue
            stamp = offset + t - f[0][0]
            obs = (stamp, h, p, m)
            old = stream.status
            out = stream.step(obs)
            if out:
                events.append(out)
            elif stream.status == "Uncertain" and old != "Uncertain":
                partial += 1
        for k in range(1, 9):
            old = stream.status
            out = stream.step(
                (
                    stamp + 0.083 * k,
                    np.zeros_like(h),
                    np.zeros_like(p),
                    np.zeros_like(m),
                )
            )
            if out:
                events.append(out)
            elif stream.status == "Uncertain" and old != "Uncertain":
                partial += 1
        offset = stamp + 0.75
    flat = np.stack([x for item in collected for x, q in item])
    pred = model.scores(flat)
    decisions = []
    index = 0
    for group in collected:
        ps = pred[index : index + len(group)]
        q = [v for x, v in group]
        index += len(group)
        if policy == Stream:
            i = gate(ps[0], q[0], *model.b["gate"])
            decisions.append(
                Decision(
                    model.labels[i] if i >= 0 else None,
                    "full" if i >= 0 else "rejected",
                )
            )
        else:
            decisions.append(decide(model.labels, model.b["gate"], ps, q))
    # Pair by times alone before looking up the decision for each event.
    matches, extra = pair(refs, events)
    paired = {i: decisions[int(event[3])] for i, event in matches.items()}
    rows = [
        {
            "path": x["path"],
            "actual": x["label"],
            "pred": paired[i].word if i in paired else None,
            "reason": paired[i].reason if i in paired else "missed",
        }
        for i, (x, f) in enumerate(clips)
    ]
    return dict(
        **summary(model.labels, rows),
        partial_prompts=partial,
        decisions=dict(Counter(d.reason for d in decisions)),
        extra=sum(decisions[int(e[3])].word is not None for e in extra),
        rows=rows,
    )


if __name__ == "__main__":
    model = Model()
    report = {"version": model.path.name, "policy": POLICY}
    for source in ("isl500", "include"):
        clips = dataset(source, ["val"])[1]
        for drop in [False, True] if source == "isl500" else [False]:
            for policy in [Stream, InteractiveStream]:
                name = f"{source}_{'gaps' if drop else 'normal'}_{policy.__name__}"
                r = compare(model, clips, policy, drop)
                report[name] = r
                print(name, {k: v for k, v in r.items() if k != "rows"}, flush=True)
    dump(R / "retry_validation.json", report)
