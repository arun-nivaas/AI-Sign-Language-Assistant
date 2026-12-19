"""Test-only Streamlit entry point. Never opens a video device."""

from time import monotonic, sleep
import cv2
import streamlit as st
from isl import V
from isl.splits import rows
from isl import camera, ui


class PublicCapture:
    def __init__(self, index):
        path = next(
            x["path"]
            for x in rows()
            if x["signer"] == "User005" and x["label"] == "hello"
        )
        self.file = cv2.VideoCapture(str(V / path))
        self.period = 1 / self.file.get(cv2.CAP_PROP_FPS)
        self.next = monotonic()

    def read(self):
        sleep(max(0, self.next - monotonic()))
        self.next += self.period
        ok, im = self.file.read()
        if not ok:
            self.file.set(cv2.CAP_PROP_POS_FRAMES, 0)
            return self.file.read()
        return ok, im

    def isOpened(self):
        return self.file.isOpened()

    def release(self):
        self.file.release()


if __name__ == "__main__":
    camera.open_local = PublicCapture
    st.caption("TEST ONLY · Public ISL500 video · Camera hardware disabled")
    ui.main()
