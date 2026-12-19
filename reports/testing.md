# Software verification

Linux x86-64, Intel Core i7-11800H, 16 logical CPUs. Python 3.11.18, uv 0.13.13. Full runtime in environment.txt. CUDA unavailable in this execution environment. Physical camera never opened. TensorFlow trained and evaluated on CPU.

| Check | Command from project root | Evidence |
|---|---|---|
| P0 dependencies | uv sync --locked | exit 0, sync.log |
| P1 inventory and integrity | uv run --offline python -m isl audit | exit 0, inventory.log, data_audit.md |
| P1 public transfer | python -m isl fetch --targets and python -m isl fetch --negatives with the uv-installed Python 3.11 client | exit 0 both, targets.log and negatives.log, empty error files |
| P2 extraction | uv run --offline python -m isl prepare | exit 0, prepare_final.log, quality.csv |
| P2 fallback | uv run --offline python -m isl train --source include --model pool | exit 0, include311.log |
| P3 pilot UI and mocks | uv run --offline pytest -q -m integration -k 'app or parity or privacy or bundle' | exit 0, pilot_checks.log |
| P4 training | uv run --offline python -m isl train --model cnn | exit 0, fit.log and comparison.md |
| P4 reload | uv run --offline python -m isl validate | exit 0, validate.log |
| Local startup | uv run --offline streamlit run app.py --server.address 127.0.0.1 --browser.gatherUsageStats false --server.port 8517 | HTTP health returned ok. Stopped server. startup.log |
| Offline unit suite | uv run --offline pytest -q | exit 0, 15 passed, 7 integration tests deselected. unit.log |

P0 pilot dependency downloads were replaced with cached wheel installs and a locked sync. An early Hub lock timeout was resolved using the installed client. An early partial prepare stopped on missing downloads. The first long tracker job was interrupted and resumed from per-source caches. The five-word Python 3.14 exploratory runs in include_fit.log were superseded by 3.11 results. No pilot model was used to initialise primary training.

## Coverage

T01–04 cover digest, decode and corruption checks, exact alias handling, source partitioning, duplicate screening and starter consistency. T05–09 include public decode to tracker versus the saved output, synthetic timing and missing observations, crossing, rearm, rejection and one-to-one matching. T10 exercises score reproduction during fitting and incompatible order and scaler detection. T11–13 cover concurrent mocked sessions, resource release and denial, no outbound socket connections or observed Python file writes during mock inference, and camera-off UI checks. The checks cannot certify every native library or browser behaviour. T14 is inapplicable because this workspace had no static mode. No idle rate was inferred from blank input.

## Validation replay

The command `uv run --offline python -m isl replay --split val` exited 0. The selected model recognised 21/24 known attempts without any paired wrong words. Three missed or rejected attempts involved Good Morning, Wait and Help. Drink mapped to Water and Better mapped to Please, for 2/16 unknown false accepts. There was one extra duplicate. An additional constructed repetition of the first clip produced two correct matches. Each reference recording contributes only once to the main metrics.

At 0.8× and 1.2×, 21/24 correct at each speed. Dropping every ninth observation produced 20/24. In each stress variant there were no paired wrong words and two unknown false accepts. A 65% brightness transform before tracking on the first three validation clips produced 2/3 correct. These synthetic variants provide limited robustness evidence. Details appear in val_metrics.json.

`uv run --offline python -m isl freeze` exited 0. The previous pointer references the five-word fallback and is retained for technical rollback only. The 12-word candidate remains experimental.

The final integration command `uv run --offline pytest -q -m integration` exited 0 with 7 passed and 15 deselected. See integration.log. The test suite includes playback of a real validation clip, text correction and reply clearing. The public test subset is never classified by pytest.

The separate transfer command `uv run --offline python scripts/cross_source.py` exited 0. The frozen primary model correctly recognised only 12/91 INCLUDE inputs, made one wrong prediction and rejected 78. This is a serious transfer limitation. The five labels were Hello, Thank You, Doctor, Good Morning and Medicine. Signer identities are unknown. The INCLUDE-only pilot was trained separately and the primary model never fitted these records.

In a diagnostic on train and validation clips for those five words the two hand slots were valid on average in 86.9% and 89.6% of INCLUDE samples versus 50.1% and 48.6% of primary samples after trimming. The corresponding any-hand rates were 97.2% and 94.7%. See source_diagnostics.json, ordered as any hand, left, right, anchored left and anchored right. Differences in tracking, resting hand visibility, framing, sign variants and timing may all affect transfer. A useful next experiment is to process additional licensed public raw clips through the identical tracker and compare resting-hand suppression with the current feature set on new signer groups.

## Frozen evaluation

`uv run --offline python -m isl evaluate --split test` ran once and exited 0. See test_eval.log, metrics.json and readiness.md. `uv run --offline python scripts/report.py` exited 0 and regenerated the plots from stored counts. hashes.txt contains active pointer, lock, settings, label and split digests. The model SHA-256 is f434e8f022e7e0431d9e4bb491c192b38fcead13c637cbe2e81173b9765c74e7. Split SHA-256 is 2dcc97f310ee847d4b8680a800e80112c14eb2391fd8c6eed2e24601b3335020.

## Camera preview follow-up

The initial release displayed hand count and recognised text without a live image. Older startup and capture mocks missed this defect. The revised preview reads the latest frame independently of the inference worker. The camera remains behind Enable camera. The image is encoded in memory for the local browser session. No recorder, shared image URL or preview file is used. The preview is mirrored by default and the recognition input stays unmirrored.

Early browser tests exposed very slow preview updates and missed signs while TensorFlow ran in the Streamlit process. Moving the tracker and Keras into a session-scoped process separates inference from the Streamlit script cleanup that calls Keras clear_session after reruns. Worker messages use local anonymous pipes. Camera errors and setup errors have separate on-screen messages. On stop, the frame queue, last overlay and result are cleared.

| Check | Evidence |
|---|---|
| uv run --offline --no-sync pytest -q | Exit 0. 18 passed, 8 integration tests deselected in preview_unit.log. Includes mirroring, non-mutating overlay, moving frames under blocked inference, unavailable device, camera selection and cleanup. |
| uv run --offline --no-sync pytest -q -m integration | Exit 0. 8 passed, 18 deselected in preview_integration.log. Includes the local worker's public validation tensor and prediction parity with cached landmarks. |
| node tests/preview_browser.cjs | Exit 0. Headless Chrome, Node 22 and loopback Streamlit using tests/preview_fixture.py. The fixture substituted a public User005 Hello video for camera capture. 64 distinct sampled image fragments out of 65 polls. Tracking, automatic Hello, hand outline toggle, stop, removal of the image, restart and stop passed. This count is not an FPS measurement. See browser_check.log. |
| sha256sum -c reports/hashes.txt | All release checksums matched. No change to model weights, recognition thresholds, reserved data or original results. |
| Local startup | The updated server returned ok at 127.0.0.1:8501/_stcore/health. The Linux integrated webcam is listed as device 0, with user read and write permission. No physical device was opened. |

Live webcam operation and accuracy remain unmeasured. Hardware permissions alone cannot establish whether the device is available, producing good frames, or already in use.

### Wall-clock validation using the new camera path

`uv run --offline --no-sync python scripts/realtime_validation.py` exited 0. See realtime_validation.json. All 40 public validation videos were played into a mock camera at the source frame rate with approximately one second of simulated blank observations after each clip. The real latest-frame queue, MediaPipe, event detector, frozen ensemble and rejection policy ran continuously. This check counts the first visible word per clip and pause, sampled every 20 ms. It differs from the original offline IoU evaluation. CPU scheduling can affect sampling. No new independent accuracy estimate was obtained.

22/24 known signs correct (91.7%), one Good Morning classified as Help and one Help without an accepted output. Drink mapped to Water and Better to Please, yielding 2/16 false accepts (12.5%). No extra observed outputs. The reserved automatic score remains 29/36 with 6/24 false accepts. The separate INCLUDE check remains 12/91 correct. Keep the app experimental.

## Interactive recognition follow-up

See [retry checks](retry_checks.md) for the current camera and public replay behavior, simulated tracking gaps, the timed public-video test and browser checks. The historical metrics above describe the earlier policies.
