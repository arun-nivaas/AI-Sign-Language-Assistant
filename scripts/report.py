"""Render saved public results without rerunning the holdout."""

import json, csv
from collections import Counter
from isl import R, L
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def load(stem):
    return json.loads((R / (stem + ".json")).read_text())


def comparison():
    rows = load("isl500_comparison")
    text = [
        "# Validation comparison",
        "",
        "Each row uses 24 known attempts and 16 distractors in each view. Raw hits ignore rejection. Automatic counts here use paired validation events. See val_metrics.json for the final full stream including any extra outputs.",
        "",
        "| Model | Width | Seed | Training hits | Raw hits | Isolated hits | Automatic hits | Wrong | False accepts | Utility |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        a = r["automatic"]
        text.append(
            f"| {r['kind']} | {r['features']} | {r['seed'] or 'all'} | {r['train_correct']}/{r['train']} | {r['val_correct']} | {r['correct']} | {a['correct']} | {a['wrong']} | {a['false_accept']} | {r['utility']:.3f} |"
        )
    text.extend(
        [
            "",
            "Width 128 uses hand shape and masks. Width 140 adds shoulder-relative position, separation and velocity. Width 86 uses the higher detected hand, its wrist and finger geometry, hand count and separation. The CNN trials also used uniform targets on 24 non-target training clips. Architecture and training objective both changed for those runs.",
        ]
    )
    (R / "comparison.md").write_text("\n".join(text))


def confusion(name):
    with (R / (name + "confusion.csv")).open() as f:
        a = np.array([list(map(int, row[1:])) for row in list(csv.reader(f))[1:]])
    fig, ax = plt.subplots(figsize=(11, 8))
    ax.imshow(a, cmap="Blues", vmin=0, vmax=a.sum(1).max())
    ax.set_xticks(range(13), [*L.values(), "Reject"], rotation=40, ha="right")
    ax.set_yticks(range(12), L.values())
    ax.set(
        xlabel="Output",
        ylabel="Reference",
        title=("Validation" if name else "Held-out signers")
        + " · isolated ISL500 recordings",
    )
    for (i, j), n in np.ndenumerate(a):
        if n:
            ax.text(
                j,
                i,
                str(n),
                ha="center",
                va="center",
                color="white" if n > a.max() * 0.6 else "#142c44",
            )
    fig.tight_layout()
    fig.savefig(R / (name + "confusion.png"), dpi=150)
    plt.close(fig)


def errors():
    report = load("metrics")
    lines = ["# Held-out automatic errors", ""]
    for title, predicate in [
        (
            "Wrong words",
            lambda x: x["actual"] in L and x["pred"] and x["pred"] != x["actual"],
        ),
        ("Retry or miss", lambda x: x["actual"] in L and not x["pred"]),
        ("False acceptance", lambda x: x["actual"] not in L and x["pred"]),
    ]:
        pairs = Counter(
            (r["actual"], r["pred"])
            for r in report["automatic"]["rows"]
            if predicate(r)
        )
        lines.extend(["## " + title, ""])
        lines.extend(
            [
                f"- {a} → {b or 'no accepted match'} ({n})"
                for (a, b), n in pairs.most_common()
            ]
            or ["None observed."]
        )
    (R / "errors.md").write_text("\n".join(lines))


if __name__ == "__main__":
    comparison()
    for prefix in ["val_", ""]:
        if (R / (prefix + "confusion.csv")).exists():
            confusion(prefix)
    if (R / "metrics.json").exists():
        errors()
