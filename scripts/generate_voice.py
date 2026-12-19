"""Regenerate the bundled English prompts with the local Flite SLT voice."""

import ctypes as ct
from pathlib import Path

from isl import L


def main():
    flite = ct.CDLL("libflite.so.1")
    slt = ct.CDLL("libflite_cmu_us_slt.so.1")
    flite.flite_init()
    slt.register_cmu_us_slt.argtypes = [ct.c_char_p]
    slt.register_cmu_us_slt.restype = ct.c_void_p
    voice = slt.register_cmu_us_slt(None)
    if not voice:
        raise RuntimeError("Could not load the Flite SLT voice")
    flite.flite_text_to_speech.argtypes = [ct.c_char_p, ct.c_void_p, ct.c_char_p]
    flite.flite_text_to_speech.restype = ct.c_float
    folder = Path(__file__).resolve().parents[1] / "src/isl/voice"
    folder.mkdir(exist_ok=True)
    for key, label in L.items():
        path = folder / f"{key}.wav"
        if flite.flite_text_to_speech(label.encode(), voice, bytes(path)) <= 0:
            raise RuntimeError(f"Failed to generate {path}")


if __name__ == "__main__":
    main()
