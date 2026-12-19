import cv2
import numpy as np
from . import C, ROOT, sha, V
from .splits import split
from contextlib import ExitStack


def points(hand):
    return np.array([(p.x, p.y, p.z) for p in hand], np.float32)


class Tracker(ExitStack):
    def __init__(self):
        super().__init__()
        import mediapipe as mp

        self.mp = mp
        for line in (ROOT / "config/assets.sha256").read_text().splitlines():
            h, p = line.split()
            if sha(ROOT / p) != h:
                raise ValueError("Incompatible tracker assets")
        vision = mp.tasks.vision

        def base(name):
            return mp.tasks.BaseOptions(
                model_asset_path=str(ROOT / f"assets/{name}.task")
            )

        self.pose = self.enter_context(
            vision.PoseLandmarker.create_from_options(
                vision.PoseLandmarkerOptions(base_options=base("pose_landmarker_lite"))
            )
        )
        self.hands = self.enter_context(
            vision.HandLandmarker.create_from_options(
                vision.HandLandmarkerOptions(
                    base_options=base("hand_landmarker"),
                    num_hands=2,
                    min_hand_detection_confidence=0.4,
                )
            )
        )

    def __call__(self, bgr, t):
        h, w = bgr.shape[:2]
        if w > 640:
            bgr = cv2.resize(
                bgr, (640, round(640 * h / w)), interpolation=cv2.INTER_AREA
            )
        im = self.mp.Image(
            image_format=self.mp.ImageFormat.SRGB,
            data=cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB),
        )
        poses = self.pose.detect(im).pose_landmarks
        p = np.zeros((33, 4), np.float32)
        if poses:
            p[:, :3] = points(poses[0])
            p[:, 3] = [x.visibility for x in poses[0]]
        r = self.hands.detect(im)
        hands = np.zeros((2, 21, 3), np.float32)
        for a, b in zip(r.hand_landmarks, r.handedness):
            # MediaPipe handedness assumes a mirrored selfie.
            i = int(b[0].category_name == "Left")
            hand = points(a)
            if min(p[15:17, 3]) > 0.45:
                dist = np.linalg.norm(p[15:17, :2] - hand[0, :2], axis=1)
                if abs(dist[0] - dist[1]) > 0.035:
                    i = int(dist.argmin())
            if hands[i].any():
                i = 1 - i
            hands[i] = hand
        return t, hands, p, np.array([*hands.any((1, 2)), bool(poses)])


def decode(path):
    cap = cv2.VideoCapture(str(path))
    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if fps <= 0 or not cap.isOpened():
            raise ValueError(path)
        due = 0
        i = 0
        prev = -1
        while cap.grab():
            t = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000
            if t <= prev:
                t = i / fps
            prev = t
            i += 1
            if t + 1e-6 < due:
                continue
            ok, bgr = cap.retrieve()
            if not ok:
                raise ValueError(path)
            yield bgr, t
            due += 1 / C["fps"]
        if i < 2 or i < count * 0.6:
            raise ValueError(f"Truncated {path}")
    finally:
        cap.release()


def cache(x):
    return ROOT / "data/processed" / C["schema"] / (x["sha256"] + ".npz")


def read(x):
    with np.load(cache(x), allow_pickle=False) as z:
        if str(z["source"]) != x["path"]:
            raise ValueError("Cache source changed")
        return list(zip(*(z[k] for k in ("time", "hands", "pose", "present"))))


def extract(x, tracker):
    p = cache(x)
    p.parent.mkdir(exist_ok=True, parents=True)
    if not p.exists():
        frames = [tracker(im, t) for im, t in decode(V / x["path"])]
        t, h, b, m = zip(*frames)
        np.savez_compressed(p, time=t, hands=h, pose=b, present=m, source=x["path"])
    return read(x)


def prepare():
    from .sources import valid
    from .features import features
    from .segment import trim

    a = split()
    with Tracker() as tracker:
        for x in sorted(a, key=lambda x: x["split"] != "train"):
            if not valid(x):
                continue
            f = extract(x, tracker)
            print(x["path"], len(f), features(trim(f))[1], flush=True)
    missing = [x["path"] for x in a if not cache(x).exists()]
    if missing:
        raise RuntimeError(f"{len(missing)} missing clips. Run audit and fetch.")
