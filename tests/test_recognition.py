import numpy as np
import pytest
from isl.recognition import InteractiveStream, Decision, decide, framing


def result(probs, quality=(1.0, 1.0, 1.0)):
    return decide(
        ["yes", "no"], (0.7, 0.05), np.array([[p, 1 - p] for p in probs]), quality
    )


def test_inner_window_confirmation():
    assert result([0.60, 0.88, 0.91]) == Decision("yes", "agreement")
    assert result([0.80, 0.25, 0.31]) == Decision("yes", "full")
    assert result([0.60, 0.88, 0.91], (0.1, 1, 1)).reason == "loss"
    assert result([0.60, 0.88, 0.91], (1, 0.1, 1)).word is None


@pytest.mark.parametrize(
    "scores",
    [
        [0.65, 0.88, 0.49],
        [0.50, 0.99, 0.99],
        [0.49, 0.86, 0.94],
        [0.56, 0.71, 0.71],
        [0.60, 0.20, 0.21],
    ],
)
def test_no_rescue_of_ties_disagreement_or_weak_evidence(scores):
    assert result(scores).word is None


def frame(i, visible=True, wrist=False):
    hands = np.zeros((2, 21, 3))
    hands[0, :, :2] = 0.55
    pose = np.zeros((33, 4))
    pose[11:13, :2] = [[0.35, 0.4], [0.65, 0.4]]
    pose[11:13, 3] = 1
    pose[15, 1] = 0.5 if wrist else 0.99
    pose[15, 3] = 1
    return i * 0.08, hands, pose, np.array([visible, False, True])


class Predictor:
    def __init__(self):
        self.calls = []

    def recognise(self, f):
        self.calls.append(len(f))
        return Decision("yes", "full")


def replay(pattern):
    predictor = Predictor()
    stream = InteractiveStream(predictor)
    for i, c in enumerate(pattern):
        stream.step(frame(i, c == "1", c == "w"))
    return stream, predictor.calls


def test_blip_and_retry_expiry():
    assert replay("100000")[0].status == "Waiting"
    assert replay("1111110000001000000")[0].word == "yes"
    s, _ = replay("1100000")
    assert s.status == "Uncertain" and s.reason == "brief"
    for i in range(7, 50):
        s.step(frame(i, False))
    assert s.status == "Waiting" and s.word is None


def test_tracking_gap_bridged_only_when_wrist_stays_raised():
    s, calls = replay("111111www0w111111000000")
    assert s.word == "yes" and calls == [17]
    assert replay("11111100000111111000000")[1] == [6, 6]
    assert replay("1" * 100 + "000000")[1] == [39]


def test_framing_only_advisory():
    f = frame(0)
    assert not framing(f)
    f[2][12, 0] = 0.45
    assert "closer" in framing(f)
    f[2][12, 0] = 0.9
    assert "back" in framing(f)
    f[3][2] = False
    assert "shoulders" in framing(f)


def test_slow_score_is_visible_but_real_capture_loss_resets():
    stream, _ = replay("1111110000")
    assert stream.word == "yes" and stream.result_at == stream.previous
    stream.step(frame(15, False))
    assert stream.word == "yes"
    stream.step(frame(25, False))
    assert stream.word is None and stream.status == "Waiting"
