import argparse

p = argparse.ArgumentParser()
p.add_argument(
    "cmd", choices="audit fetch prepare train validate replay freeze evaluate".split()
)
p.add_argument("--targets", action="store_true")
p.add_argument("--negatives", action="store_true")
p.add_argument("--model", default="gru", choices=["gru", "pool", "cnn"])
p.add_argument("--split", default="val", choices=["val", "test"])
p.add_argument("--source", choices=["include", "isl500"], default="isl500")
a = p.parse_args()
if a.cmd == "fetch":
    from .sources import fetch

    fetch("negatives" if a.negatives else "targets")
elif a.cmd == "audit":
    from .sources import audit

    audit()
elif a.cmd == "prepare":
    from .tracking import prepare

    prepare()
elif a.cmd in ("train", "validate", "freeze"):
    from .train import run

    run(a.cmd, a.model, a.source)
else:
    from .evaluate import run

    run(a.cmd, a.split, a.source)
