"""Secondary transfer check using all distinct INCLUDE source rows."""

import numpy as np
from isl import dump, R
from isl.predict import Model, gate
from isl.train import dataset
from isl.features import features
from isl.segment import trim
from isl.evaluate import summary

m = Model()
if m.b["source"] != "isl500":
    raise ValueError("Freeze the primary model first")
labels, clips = dataset("include", ["train", "val", "test"])
features24, quality = zip(*(features(trim(f)) for x, f in clips))
rows = []
for (x, f), p, q in zip(clips, m.scores(np.stack(features24)), quality):
    i = gate(p, q, *m.b["gate"])
    rows.append(
        dict(path=x["path"], actual=x["label"], pred=m.labels[i] if i >= 0 else None)
    )
result = summary(labels, rows)
print(result)
dump(R / "cross_source.json", dict(result=result, rows=rows, version=m.path.name))
