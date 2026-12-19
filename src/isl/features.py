import numpy as np

ORDER = "126 local wrist-relative xyz / max radius per hand, left/right detected, 4 wrist xy in shoulder widths, 2 anchored flags, 2 relative xy, 4 wrist velocity widths/s"


def features(frames):
    t, h, p, m = map(np.asarray, zip(*frames))
    if len(t) < 2 or not np.isfinite(t).all() or (np.diff(t) <= 0).any():
        raise ValueError("Invalid frame timing")
    q = np.linspace(t[0], t[-1], 24)
    j = np.searchsorted(t, q).clip(1, len(t) - 1)
    i = j - 1
    alpha = (q - t[i]) / (t[j] - t[i])

    def sample(a):
        w = alpha.reshape((-1,) + (1,) * (a.ndim - 1))
        return (1 - w) * a[i] + w * a[j]

    mask = (m[i] | (alpha[:, None] > 0.99999)) & (m[j] | (alpha[:, None] < 0.00001))
    mask[(t[j] - t[i] > 0.21) & (alpha > 0.001) & (alpha < 0.999)] = False
    # When a single detection changes slot, interpolating it with a missing
    # wrist introduces a false origin. Use the nearest real observation.
    switch = (
        (m[i, :2].sum(1) == 1)
        & (m[j, :2].sum(1) == 1)
        & (m[i, 0] != m[j, 0])
        & (t[j] - t[i] <= 0.15)
    )
    nearest = np.where(alpha < 0.5, i, j)
    raw_hands = h
    h = sample(h)
    h[switch] = raw_hands[nearest[switch]]
    mask[switch, :2] = m[nearest[switch], :2]
    p = sample(p)[:, 11:13]
    local = h - h[:, :, :1]
    scale = np.linalg.norm(local, axis=-1).max(2)
    ok = mask[:, :2] & (scale > 1e-5)
    shape = local / np.maximum(scale[:, :, None, None], 1e-5)
    shape[~ok] = 0
    width = np.linalg.norm(p[:, 0, :2] - p[:, 1, :2], axis=-1)
    anchor = ok & (mask[:, 2] & (p[:, :, 3].min(1) > 0.4) & (width > 0.03))[:, None]
    xy = (h[:, :, 0, :2] - p[:, :, :2].mean(1, keepdims=True)) / np.maximum(
        width[:, None, None], 0.03
    )
    xy[~anchor] = 0
    sep = (xy[:, 0] - xy[:, 1]) * anchor.all(1)[:, None]
    vel = np.zeros_like(xy)
    vel[1:] = np.diff(xy, axis=0) / np.diff(q)[:, None, None]
    vel[1:][~(anchor[1:] & anchor[:-1])] = 0
    vel[1:][switch[1:] | switch[:-1]] = 0
    for k in range(1, 24):
        if q[k] - q[k - 1] > 0.25:
            vel[k] = 0
        else:
            vel[k, ~m[(t > q[k - 1]) & (t < q[k]), :2].all(0)] = 0
    x = np.column_stack(
        [
            shape.reshape(24, -1),
            ok,
            xy.reshape(24, -1),
            anchor,
            sep,
            vel.reshape(24, -1).clip(-6, 6),
        ]
    )
    if not np.isfinite(x).all():
        raise ValueError("Nonfinite features")
    return x.astype("f"), float(ok.any(1).mean())


def representation(X, mode):
    """Retain anatomical inputs and optionally derive a slot-independent descriptor."""
    if mode not in (86, 128, 140):
        raise ValueError("Unknown feature width")
    if mode in (128, 140):
        return X[:, :, :mode]
    shape = X[:, :, :126].reshape(*X.shape[:2], 2, 21, 3)
    ok = X[:, :, 126:128]
    xy = X[:, :, 128:132].reshape(*X.shape[:2], 2, 2)
    slot = np.argmin(xy[:, :, :, 1] + (1 - ok) * 20, axis=2)
    index = (*np.indices(slot.shape), slot)
    hand = shape[index]
    tips = hand[:, :, [4, 8, 12, 16, 20]]
    lengths = np.linalg.norm(tips, axis=-1)
    spans = np.linalg.norm(tips[:, :, 1:] - tips[:, :, :-1], axis=-1)
    palm = hand[:, :, [2, 5, 9, 13, 17]]
    curls = np.linalg.norm(tips - palm, axis=-1)
    thumb = np.linalg.norm(tips[:, :, 1:] - tips[:, :, :1], axis=-1)
    wrist = xy[index]
    return np.concatenate(
        [
            hand.reshape(*X.shape[:2], 63),
            lengths,
            spans,
            curls,
            thumb,
            wrist,
            ok.sum(2, keepdims=True),
            abs(X[:, :, 134:136]),
        ],
        axis=-1,
    )
