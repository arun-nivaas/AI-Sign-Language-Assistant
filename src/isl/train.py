import json
import time
import numpy as np
from . import ROOT, L, R, C, sha, dump
from .features import features, representation
from .predict import Model, signature, tf_setup, gate
from .segment import trim
from .sources import supplement
from .splits import split
from .tracking import read, cache

BASE = ROOT / "models"


def dataset(source, parts):
    if source == "include":
        z = supplement()
        labels = [k for k in L if k in z["labels"]]
        clips = [
            (
                dict(
                    label=str(z["labels"][i]),
                    split=str(g),
                    path=str(z["source"][i]),
                    signer="unknown",
                ),
                list(zip(*(z[k][i] for k in ("seconds", "hands", "pose", "present")))),
            )
            for i, g in enumerate(z["split"])
            if g in parts
        ]
    else:
        labels = list(L)
        rows = split()
        if len(rows) == 180 or any(
            not cache(x).exists()
            or sha(ROOT / "data/external/isl500" / x["path"]) != x["sha256"]
            for x in rows
            if x["split"] in parts
        ):
            raise RuntimeError("Incomplete inputs. Fetch both manifests and prepare.")
        clips = [(x, read(x)) for x in rows if x["split"] in parts]
    return labels, clips


def arrays(clips, labels, part):
    rows = [(x, f) for x, f in clips if x["split"] == part]
    X, q = zip(*(features(trim(f)) for x, f in rows))
    y = [labels.index(x["label"]) if x["label"] in labels else -1 for x, f in rows]
    return np.stack(X), np.array(q), np.array(y)


def fit(tf, kind, n, k):
    K = tf.keras
    layers = K.layers
    x = K.Input((24, n))
    if kind == "pool":
        z = layers.Concatenate()(
            [layers.GlobalAveragePooling1D()(x), layers.GlobalMaxPooling1D()(x)]
        )
        z = layers.Dense(
            32, activation="relu", kernel_regularizer=K.regularizers.l2(0.005)
        )(z)
    elif kind == "gru":
        z = layers.GRU(32)(x)
    else:
        z = layers.Bidirectional(layers.LSTM(16))(
            layers.Conv1D(24, 3, activation="relu")(x)
        )
    out = layers.Dense(k, activation="softmax")(layers.Dropout(0.25)(z))
    model = K.Model(x, out)
    model.compile(
        K.optimizers.Adam(0.003),
        loss="categorical_crossentropy",
        jit_compile=False,
    )
    return model


def calibrate(p, q, y):
    known = y >= 0
    options = []
    for th in [0.25, 0.4, 0.55, 0.7, 0.85, 0.95]:
        for margin in [0.05, 0.15, 0.3]:
            pred = np.array([gate(a, b, th, margin) for a, b in zip(p, q)])
            correct = int(((pred == y) & known).sum())
            wrong = int(((pred >= 0) & known & (pred != y)).sum())
            fa = int(((pred >= 0) & ~known).sum())
            utility = (correct - 1.5 * wrong) / known.sum() - fa / max(
                1, (~known).sum()
            )
            options.append(
                dict(
                    utility=float(utility),
                    gate=[th, margin],
                    correct=correct,
                    wrong=wrong,
                    false_accept=fa if (~known).any() else None,
                )
            )
    return max(options, key=lambda o: o["utility"]), options


def compare(source, models):
    tf = tf_setup()
    labels, clips = dataset(source, ["train", "val"])
    train, quality, y = arrays(clips, labels, "train")
    val, q, v = arrays(clips, labels, "val")
    keep = (y >= 0) & (quality >= C["quality"])
    if set(y[keep]) != set(range(len(labels))):
        raise ValueError("Missing usable training class")
    known = v >= 0
    results = []
    # Fit the decision policy on completed validation events as well as
    # isolated inputs. The detector has no access to labels or boundaries.
    from .evaluate import automatic

    class Collect:
        def __init__(self):
            self.events = []
            self.labels = labels

        def predict(self, frames):
            if len(frames) < 4:
                return None
            self.events.append(features(trim(frames)))
            return str(len(self.events) - 1)

    collector = Collect()
    stream = automatic(collector, [(x, f) for x, f in clips if x["split"] == "val"])
    events = [
        collector.events[int(r["pred"])]
        if r["pred"] is not None
        else (np.zeros_like(val[0]), 0.0)
        for r in stream["rows"]
    ]
    event_x, event_q = map(np.array, zip(*events))
    if len(models) > 1:
        models = models + ["ensemble"]
    for kind in models:
        for n in [86, 140] if kind in ("cnn", "ensemble") else [128, 140, 86]:
            for seed in [0] if kind == "ensemble" else [42, 73]:
                tf.keras.backend.clear_session()
                tf.keras.utils.set_random_seed(seed)
                rng = np.random.default_rng(seed)
                a = representation(train[keep], n)
                b = y[keep]
                mean = a.mean((0, 1))
                std = a.std((0, 1)).clip(0.05)
                a = ((a - mean) / std).clip(-5, 5)
                d = ((representation(val, n) - mean) / std).clip(-5, 5)
                members = []
                if kind == "ensemble":
                    inp = tf.keras.Input((24, n))
                    votes = []
                    for row in results:
                        if row["features"] != n or row["kind"] == "ensemble":
                            continue
                        members.append(row["id"])
                        sub = tf.keras.models.load_model(
                            BASE / "runs" / row["id"] / "model.keras", compile=False
                        )
                        sub.name = f"vote_{len(votes)}"
                        votes.append(sub(inp, training=False))
                    net = tf.keras.Model(inp, tf.keras.layers.Average()(votes))
                    at = -1
                    best = -np.log(net(d).numpy()[known, v[known]].clip(1e-7)).mean()
                else:
                    net = fit(tf, kind, n, len(labels))
                    targets = np.eye(len(labels), dtype="f")[b]
                    inputs = a
                    if kind == "cnn":
                        # Train-only unknowns receive a uniform target to discourage overconfidence.
                        unknown = representation(train[y < 0], n)
                        inputs = np.concatenate(
                            [a, ((unknown - mean) / std).clip(-5, 5)]
                        )
                        targets = np.concatenate(
                            [
                                targets,
                                np.full(
                                    (len(unknown), len(labels)),
                                    1 / len(labels),
                                    dtype="f",
                                ),
                            ]
                        )
                    best = np.inf
                    infer = tf.function(net)
                    for epoch in range(55):
                        for ids in np.array_split(
                            rng.permutation(len(inputs)), int(np.ceil(len(inputs) / 8))
                        ):
                            batch = inputs[ids]
                            if epoch % 2:
                                # Small coherent temporal crop. Preserve direction and hand order.
                                idx = (
                                    np.linspace(
                                        rng.integers(0, 3), 23 - rng.integers(0, 3), 24
                                    )
                                    .round()
                                    .astype(int)
                                )
                                batch = batch[:, idx, :]
                            net.train_on_batch(batch, targets[ids])
                        probs = infer(d, training=False).numpy()
                        loss = -np.log(probs[known, v[known]].clip(1e-7)).mean()
                        if loss < best:
                            best = loss
                            weights = net.get_weights()
                            at = epoch
                        if epoch - at >= 8:
                            break
                    net.set_weights(weights)
                p = net(d, training=False).numpy()
                event_p = net(
                    ((representation(event_x, n) - mean) / std).clip(-5, 5),
                    training=False,
                ).numpy()
                candidate, grid = calibrate(
                    np.concatenate([p, event_p]),
                    np.concatenate([q, event_q]),
                    np.tile(v, 2),
                )

                def counts(scores, quality):
                    ids = np.array(
                        [
                            gate(a, b, *candidate["gate"])
                            for a, b in zip(scores, quality)
                        ]
                    )
                    return dict(
                        correct=int(((ids == v) & known).sum()),
                        wrong=int(((ids >= 0) & (ids != v) & known).sum()),
                        false_accept=int(((ids >= 0) & ~known).sum())
                        if (~known).any()
                        else None,
                    )

                candidate = {key: candidate[key] for key in ("utility", "gate")}
                candidate.update(counts(p, q), automatic=counts(event_p, event_q))
                name = f"{source}-{kind}-{n}-{seed}-{time.time_ns()}"
                path = BASE / "runs" / name
                path.mkdir(parents=True)
                net.save(path / "model.keras")
                np.savez(path / "scale.npz", mean=mean, std=std)
                metrics = dict(
                    id=name,
                    kind=kind,
                    members=members,
                    features=n,
                    seed=seed,
                    epoch=at + 1,
                    train_correct=int((net(a).numpy().argmax(1) == b).sum()),
                    train=len(b),
                    val_correct=int((p[known].argmax(1) == v[known]).sum()),
                    val=int(known.sum()),
                    negatives=int((~known).sum()),
                    loss=float(best),
                    **candidate,
                )
                dump(
                    path / "bundle.json",
                    dict(
                        signature=signature(),
                        labels=labels,
                        source=source,
                        gate=candidate["gate"],
                        metrics=metrics,
                        grid=grid,
                        split_sha=sha(
                            R / "splits.csv"
                            if source != "include"
                            else ROOT / "data/external/include/clips.csv"
                        ),
                        lock=sha(ROOT / "uv.lock"),
                        hashes={f: sha(path / f) for f in ["model.keras", "scale.npz"]},
                    ),
                )
                check = Model(path)
                np.testing.assert_allclose(check.scores(val), p, atol=1e-5)
                results.append(metrics)
                print(metrics, flush=True)
                dump(R / f"{source}_comparison.json", results)
    best = max(results, key=lambda r: (r["utility"], r["val_correct"], -r["loss"]))
    dump(BASE / f"{source}_candidate.json", best)


def run(cmd, kind, source="isl500"):
    if cmd == "train":
        if source == "isl500":
            from .sources import duplicates

            duplicates()
        compare(
            source,
            ["pool"]
            if kind == "pool"
            else ["pool", kind]
            if kind == "gru"
            else ["pool", "gru", "cnn"],
        )
    else:
        info = json.loads((BASE / f"{source}_candidate.json").read_text())
        model = Model(BASE / "runs" / info["id"])
        if cmd == "validate":
            labels, clips = dataset(source, ["val"])
            x, q, y = arrays(clips, labels, "val")
            pred = model.scores(x)
            candidate = np.array(
                [gate(p, w, *model.b["gate"]) for p, w in zip(pred, q)]
            )
            if int(((candidate == y) & (y >= 0)).sum()) != info["correct"]:
                raise ValueError("Validation reproduction failed")
        print(info)
        if cmd == "freeze":
            pointer = dict(id=info["id"], hash=sha(model.path / "bundle.json"))
            target = BASE / "active.json"
            if target.exists() and json.loads(target.read_text()) != pointer:
                dump(BASE / "previous.json", json.loads(target.read_text()))
            dump(target, pointer)
