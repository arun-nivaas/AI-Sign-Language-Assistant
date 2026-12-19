# AI Sign Language Assistant

Experimental local recognition of isolated Indian Sign Language words. Use for academic demonstrations only. Check every result with the signer. Never rely on this for interpreting medical or emergency communication. See [the readiness report](reports/readiness.md) before use.

## Before running a fresh checkout

This repository contains the source code and offline voice clips. Camera recognition runs on the computer hosting Streamlit. The dataset, trained model, and MediaPipe binaries stay outside Git.

1. Install Python 3.11 and uv, then run `uv sync --locked` in the project directory.
2. Place the two MediaPipe files listed under [Sources and terms](#sources-and-terms) in `assets/`. Verify them with `sha256sum -c config/assets.sha256`.
3. Restore `models/active.json` and the corresponding `models/runs/<id>/` directory from your local release. Without a compatible model the app displays a warning. Training and integration tests also require local data. Run `uv run python scripts/restore_manifests.py` before running the unit tests or fetching data to rebuild missing CSV indexes from the split report.

## Streamlit Community Cloud

Use Python 3.11, branch `main`, and entry point `app.py`. Streamlit installs OpenCV's native Linux dependencies from the root `packages.txt`. Keep the locked OpenCV package because MediaPipe also depends on it.

The public checkout shows setup instructions without loading OpenCV when the recognition files are absent. Live capture uses the Streamlit server's webcam. Run locally for webcam access. No webcam frames are sent to a cloud server.

## Run locally

From the project root on this laptop, use the installed environment with no network.

```bash
uv run --offline --no-sync streamlit run app.py --server.address 127.0.0.1 --server.port 8510 --browser.gatherUsageStats false
```

Open http://127.0.0.1:8510 on the same laptop. If another tab is using the webcam, choose **Stop camera** there first.

The app opens with the camera off.

1. Choose **Enable camera** to open the default webcam. The preview should move next to the recognition status. The Python app requests the local device directly through OpenCV, so there is no browser camera prompt.
2. Face the camera with your shoulders and hands visible. **Mirror view** affects only the preview. **Hand outlines** shows the landmarks when tracking succeeds.
3. Start with your hands lowered. Make one supported sign over about one to two seconds. Lower your hands for at least half a second and wait for the result. No per-sign button is required. Confirm the result with the signer.
4. Recognised words appear in green. **Voice output** plays each word aloud in English by default. Turn it off for silent recognition. If your browser blocks automatic playback, allow sound for the local app.
5. **Stop camera** removes the preview and clears the recognition result. Stop the server with Ctrl+C.

If the preview does not start, check the message, close other camera apps, check Linux camera access and reconnect the webcam before trying again. Run from a normal local terminal with camera access. A restricted development sandbox or remote server may not see your webcam.

The app includes offline speech clips for all 12 words. To regenerate them after changing the labels, run `uv run python scripts/generate_voice.py` on Linux with the Flite SLT voice installed. Playback requires no speech service.

### If a sign keeps getting rejected

| Display | What to try |
|---|---|
| Ready throughout the sign | Turn on **Hand outlines**. Check that fingers and shoulders fit in the frame and the outlines follow your fingers. |
| Only a brief movement detected | Start with hands down and make the entire movement in view. |
| Hand tracking was interrupted | Use light from in front of you and keep your fingertips inside the picture. |
| No clear match | Lower your hands and repeat one supported sign with the full movement in view. The model may miss a valid variation. |
| Lower your hands | Bring both hands down until the app is ready for a new sign. |

The model weights and original command-line evaluation remain frozen. See [retry checks](reports/retry_checks.md) for validation results and limitations.

The current frame is rendered in the local browser over loopback. A separate local process runs MediaPipe and the frozen Keras model over private memory pipes. The single-frame queue and latest tracked observation are transient. No recording, live data files, external inference, analytics or cloud speech. Do not expose the app through a public URL or proxy. Stop before leaving. A missing browser heartbeat stops capture after about five seconds.

## Install and reproduce

Python 3.11, uv, Linux x86-64. Reserve at least 10 GB for CPU installation, sources, derived data and temporary downloads. The optional GPU packages require additional space. A fresh machine needs internet for installation and public downloads. Keep the supplied manifests, INCLUDE pair, assets and model directories locally. All commands run from the project root.

```bash
uv sync --locked
uv run python -m isl audit
uv run python -m isl fetch --targets
uv run python -m isl fetch --negatives
uv run python -m isl audit
uv run python -m isl prepare
uv run python -m isl train --model cnn
uv run python -m isl validate
uv run python -m isl replay --split val
uv run pytest -q
uv run pytest -q -m integration
```

The fetch commands reuse checksum-matched videos. Inspect reports/missing.txt and reports/*_errors.txt for missing or damaged content. Preserve corrupt originals separately before retrying. Never change source files to fit a class. The fixed manifest and pinned revision define the release. Bump the settings schema for any tracker, input scale or sampling change before preparing again.

The cnn command compares regularised pooling, a 32-unit GRU, Conv1D–BiLSTM and probability averages. The gru command omits Conv1D–BiLSTM. Two seeds, batches up to eight, early stopping, training-only scaling and coherent temporal crops. CNN training also encourages low confidence on train-only distractors. No mirroring or reversal. Candidate selection uses correct minus 1.5 times wrong, divided by known attempts, minus the unknown false acceptance fraction across isolated and automatic validation views. Ties use ungated validation hits then loss. See reports/isl500_comparison.json and each bundle's gate grid. The two views contain the same recordings.

To enable CUDA after installing a compatible driver use `uv sync --locked --extra gpu`, then `uv run --no-sync python -m isl train --model cnn`. TensorFlow requests incremental GPU memory allocation. The CPU path works without CUDA. Use `CUDA_VISIBLE_DEVICES=-1` to force CPU. GPU operation and 4 GB fit remain unverified.

## Releases and tests

```bash
uv run python -m isl freeze
uv run python -m isl evaluate --split test
```

Freeze only after reviewing validation. Freeze changes models/active.json and preserves the last distinct pointer as models/previous.json. Stop Streamlit before switching. To roll back copy the old pointer with `cp models/previous.json models/active.json` and relaunch. The first fallback is a five-word INCLUDE experiment with weak rejection. Check the loaded vocabulary. Each run stores its own metrics. The evaluate command refuses to score the same frozen run twice. After examining test failures, use new untouched signers for any fresh unbiased claim.

Run offline checks with `uv run --offline --no-sync pytest -q` and `uv run --offline --no-sync pytest -q -m integration`. No tests open a physical camera. Integration reads public files and uses Streamlit AppTest. To exercise the starter separately append `--source include` to train and validate. This source cannot demonstrate signer independence.

## Sources and terms

- [ISL500/ISL-DATA](https://huggingface.co/datasets/ISL500/ISL-DATA/tree/bf1fc5a65ce5ccccdd25eba01f55558db2ccbf32) is for research and academic use only. See reports/splits.csv for revision, session, signer and SHA-256. Unknown session means the name lacks that field.
- Sridhar et al., [INCLUDE, 2020](https://doi.org/10.1145/3394171.3413528), [AI4Bharat](https://github.com/AI4Bharat/INCLUDE), [community landmarks](https://huggingface.co/datasets/kingjulioxD/include-landmarks). Starter matching used unique stems and folders. Ten extensions differ. Variants and identities are unverified.
- Local Google MediaPipe assets [Hand Landmarker](https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task) and [Pose Landmarker Lite](https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task). Cached binaries matched Google's content MD5. Verify locally with `sha256sum -c config/assets.sha256`. Keep the original filenames in assets/. See [MediaPipe](https://github.com/google-ai-edge/mediapipe) for upstream licensing. No third-party distribution rights are assumed.
