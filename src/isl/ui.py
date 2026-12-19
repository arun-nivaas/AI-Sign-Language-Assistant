import base64
import json
from functools import cache
from pathlib import Path

import streamlit as st
from . import ROOT, L


APP_TITLE = "AI Sign Language Assistant"


def clear():
    cam = st.session_state.pop("cam", None)
    if cam:
        cam.close()


@st.cache_resource(
    scope="session",
    on_release=lambda runtime: runtime.close(),
    validate=lambda runtime: runtime.process.is_alive(),
    show_spinner="Loading offline recognition…",
)
def load(version):
    from .runtime import LocalRuntime

    return LocalRuntime()


def start(model):
    from .camera import Camera

    clear()
    st.session_state.cam = Camera(model, index=0)


def display_preview(image):
    import cv2

    # Inline only. No media URL, file, st.image cache or externally loaded asset.
    ok, data = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 82])
    if not ok:
        st.error("Unable to display the camera frame.")
        return
    encoded = base64.b64encode(data).decode("ascii")
    st.html(
        f'<img alt="Local camera preview" style="display:block;width:100%;max-height:55vh;object-fit:contain;background:#101820;border-radius:12px" src="data:image/jpeg;base64,{encoded}">'
    )


def retry_message(reason):
    if reason == "brief":
        return (
            "Only a brief movement detected",
            "Keep the whole sign in view for about one to two seconds.",
        )
    if reason == "loss":
        return (
            "Hand tracking was interrupted",
            "Keep your fingers in view and use light from in front of you. Turn on Hand outlines to check tracking.",
        )
    return (
        "No clear match",
        "Lower your hands and repeat one supported sign. Keep the full movement in view.",
    )


@cache
def voice_clip(word):
    path = Path(__file__).with_name("voice") / f"{word}.wav"
    return path.read_bytes()


@st.fragment(run_every=0.08)
def live():
    cam = st.session_state.get("cam")
    if cam is None:
        return
    status, word, hands, reason, hint, rearm = cam.panel()
    if status == "Unavailable":
        st.error(cam.error or "Camera unavailable.")
        st.write("Select Stop camera, then enable it again to retry.")
        return
    image = cam.preview(
        mirror=st.session_state.mirror, outlines=st.session_state.outlines
    )
    if image is None:
        st.info("Opening the local camera…")
        return
    video, result = st.columns([2, 1], gap="medium")
    with video:
        display_preview(image)
    with result:
        st.caption(
            f"LOCAL CAMERA  ·  {hands} {'hand' if hands == 1 else 'hands'} detected"
            + (" · Outlines on" if st.session_state.outlines else "")
        )
        if word:
            st.subheader("Recognised")
            st.title(L[word], anchor=False)
            if st.session_state.voice:
                try:
                    st.audio(voice_clip(word), autoplay=True, alt=L[word])
                except OSError:
                    st.caption("Voice unavailable for this word.")
            st.write(
                "Lower your hands to reset." if rearm else "Ready for the next sign."
            )
        elif status == "Uncertain":
            title, advice = retry_message(reason)
            st.subheader(title)
            st.write(advice)
        elif rearm:
            st.subheader("Lower your hands")
            st.write("Pause for half a second to start a new sign.")
        elif status in ("Tracking", "Collecting"):
            st.subheader("Tracking" if status == "Tracking" else "Reading sign")
            st.write("Finish the sign, then lower your hands.")
        else:
            st.subheader("Ready")
            st.write("Start with hands down. Make one sign, then lower your hands.")
        if hint and not word:
            st.info(hint)


def camera_panel(model):
    running = "cam" in st.session_state
    if not running:
        st.html(f"""
            <div class="viewfinder">
                <span class="status">Camera off</span>
                {HAND}
                <strong>Ready to sign?</strong>
                <span>Enable your camera and make one sign at a time.</span>
            </div>
        """)
    if running:
        st.button("Stop camera", on_click=clear, type="primary", width="stretch")
    else:
        st.button(
            "Enable camera",
            on_click=start,
            args=(model,),
            type="primary",
            width="stretch",
        )
    with st.container(horizontal=True, gap="medium"):
        st.toggle("Mirror view", value=True, key="mirror")
        st.toggle("Hand outlines", value=False, key="outlines")
        st.toggle("Voice output", value=True, key="voice")
    if running:
        live()
    st.caption(":material/lock: Video stays on this computer. Nothing is recorded.")


_HAND_SVG = """
<svg xmlns="http://www.w3.org/2000/svg" color="#d9d2ff" viewBox="0 0 120 120" fill="none" stroke="currentColor" stroke-width="3"
     stroke-linejoin="round" stroke-linecap="round" aria-hidden="true">
    <path opacity=".7" d="M8 29V14Q8 8 14 8H29M91 8H106Q112 8 112 14V29
        M8 91V106Q8 112 14 112H29M91 112H106Q112 112 112 106V91"/>
    <path fill="currentColor" fill-opacity=".13"
        d="M42 65V32a6 6 0 0 1 12 0v21-32a6 6 0 0 1 12 0v32-26a6 6 0 0 1 12 0v30-16
        a6 6 0 0 1 12 0v32c0 39-39 40-52 16L23 64c-4-8 5-13 11-7Z"/>
    <path d="M42 65Q56 68 55 82" />
</svg>
"""
_HAND_DATA = base64.b64encode(_HAND_SVG.encode()).decode("ascii")
HAND = f'<img alt="" src="data:image/svg+xml;base64,{_HAND_DATA}">'


BROWSER = Path(__file__).with_name("browser")


@cache
def browser_component(camera_js):
    def read(name):
        return (BROWSER / name).read_text()

    return st.components.v2.component(
        "isl_camera",
        html=read("camera.html").replace("HAND_ICON", HAND),
        css=read("camera.css"),
        js="\n".join([read("model.js"), read("features.js"), read("recognition.js"), camera_js]),
    )


@cache
def browser_data():
    model = json.loads((BROWSER / "model.json").read_text())
    model["votes"] = [json.loads((BROWSER / f"vote{i}.json").read_text()) for i in range(6)]
    clips = {
        key: "data:audio/wav;base64," + base64.b64encode(voice_clip(key)).decode()
        for key in model["labels"]
    }
    return {"model": model, "clips": clips}


def main():
    st.set_page_config(page_title=APP_TITLE, layout="wide")
    st.html(Path(__file__).with_name("ui.css"))
    active = ROOT / "models/active.json"
    installed = active.is_file() and all(
        (ROOT / path).is_file()
        for path in ("assets/hand_landmarker.task", "assets/pose_landmarker_lite.task")
    )
    status = "Offline mode" if installed else "Browser mode"
    st.html(f"""
        <div class="masthead">
            <div class="mark">{HAND}</div>
            <div>
                <h1>{APP_TITLE}</h1>
                <span>See your signs become words on screen.</span>
            </div>
            <span class="status">{status}</span>
        </div>
    """)
    if not installed:
        with st.container(key="preview"):
            camera = browser_component((BROWSER / "camera.js").read_text())
            camera(key="browser_camera", data=browser_data())
            st.caption(
                ":material/lock: Video stays in your browser. Tracking files load from "
                "jsDelivr and Google when you enable the camera."
            )
        st.caption("AI can make mistakes. Confirm each word with the signer.")
        return
    try:
        model = load(active.read_text())
    except (ImportError, OSError):
        st.error(
            "Recognition could not start. Check the Python environment, the Linux "
            "libraries in packages.txt, and access to the model files."
        )
        return
    except Exception:
        st.warning(
            "Model unavailable. Verify assets, train and freeze a compatible model first."
        )
        return
    with st.container(key="preview"):
        camera_panel(model)
    st.caption("AI can make mistakes. Confirm each word with the signer.")
