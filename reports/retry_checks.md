# Reducing unnecessary retries in the live preview

The camera and public replay use **interactive-v2** with the existing 12-word Keras ensemble. The app starts with the camera off. No physical camera was used, and no webcam frames were saved. Live accuracy remains unmeasured.

## Diagnosis and changes

- A momentary hand detection could replace a useful result with a retry. The app now ignores single detections. It explains brief movement, interrupted tracking and ambiguous classifications separately. Uncertainty clears after 2.5 seconds.
- Five missing hand observations split a Good Morning validation clip. A recently detected raised wrist can extend the wait for hand tracking from 0.25 to 0.55 seconds. It supplies no fabricated hand points.
- Entry and exit movements reduced the full-event scores for Wait and Help. The original full-event decision still takes priority. When it fails, a recovery requires a leading score of at least 0.50, margin of at least 0.05 and tracking quality of at least 0.42. Two additional intervals cut 10% and 20% from each end. Both must agree with the leader and each must pass the original 0.70 score, 0.05 margin and 0.42 quality checks. Their average with the full event must pass as well. These overlapping views count as one attempt.
- A slow inference call could cause the next frame to clear a result. A completed decision now survives a first post-score delay up to 1.5 seconds. A genuine gap during a sign still discards the incomplete event.
- **Hand outlines** and framing hints help explain what the tracker sees. **Sign guide** plays one silent public example per word with the camera off. [Source hashes and frame counts](guide_sources.csv) identify the 12 ISL500 User005 validation clips. Variants may differ.

## Development comparison

[Paired validation results](retry_validation.json) use continuous streams of cached landmarks with simulated pauses. Both policies received the same observations. The stress case skips every ninth observation. Events and references are paired by time using the frozen evaluation procedure. These clips informed development and cannot establish accuracy for a new signer.

| Data | Correct before → after | Known retries before → after | Wrong known words before → after | Unknowns accepted before → after |
|---|---|---|---|---|
| ISL500, 24 known | 21 → 24 | 3 → 0 | 0 → 0 | 2/16 → 2/16 |
| ISL500, same 24 with gaps | 20 → 22 | 4 → 2 | 0 → 0 | 2/16 → 2/16 |
| INCLUDE, 8 known | 1 → 1 | 7 → 7 | 0 → 0 | No unknowns |

The normal stream recovered Good Morning, Wait and Help. Both ISL500 streams had one fewer unpaired event. Two brief-motion prompts still occurred across each revised stream. Yes and Medicine were missed under simulated gaps. Drink was accepted as Water and Better as Please. A small, unchanged false acceptance count does not establish equivalent rejection on new inputs.

### Timed camera simulation

The timed test decodes all 40 ISL500 validation videos at source speed through a simulated capture device, with about one second of blank frames between clips. It uses the actual queue, MediaPipe worker, Keras model and app decision code. It polls the first visible word per clip and pause every 20 ms. Sampling depends on CPU scheduling. It does not exercise device access or natural idle motion.

The [prior run](realtime_validation.json) had 22/24 correct, one wrong word and one retry. A [development run](realtime_retry_pilot.json) before the final margin and display timing checks had 23/24 correct and one retry. Both accepted 2/16 unknowns. These repeated runs share the same recordings.

The [final timed run](realtime_retry_validation.json) recognised 24/24 known words, with zero wrong known words, zero retries and zero extra observed outputs. It accepted 2/16 unknowns (12.5%), confusing Drink with Water and Better with Please. It rejected 14/16. This exceeds the 5% false acceptance target. The timed check counts first observed outputs, so it cannot rule out brief messages during a clip.

## Software checks

Python 3.11 on Linux, CPU. See [environment](environment.txt), [release hashes](hashes.txt) and [model pointer](../models/active.json). Commands run at the project root using the installed environment.

| Check | Evidence |
|---|---|
| `uv run --offline --no-sync pytest -q` | Exit 0, [28 passed](retry_unit.log) |
| `uv run --offline --no-sync pytest -q -m integration` | Exit 0, [9 passed](retry_integration.log) |
| `node tests/preview_browser.cjs` | [Chrome passed](retry_browser.log) with a public Hello fixture, moving frames, automatic recognition, outlines, stop, restart, preview removal and guide playback |
| `sha256sum -c reports/hashes.txt` | Six checks matched |
| Local startup | The health endpoint returned ok on 127.0.0.1 port 8510 |
| Paired development check | Exit 0, [results](retry_validation.log). Reproduced every earlier prediction after adding per-event reasons. Wait and Help used the agreement check. |
| Timed simulation | Exit 0, [final log](realtime_retry_validation.log) |

Reproduce the public development checks with the following commands. The timed check takes several minutes. Each writes its own validation report.

```bash
uv run --offline --no-sync python scripts/validate_retries.py
uv run --offline --no-sync python scripts/realtime_validation.py
```

## Limits

The [original independent test](readiness.md) measured the previous policy at 29/36 correct on constructed automatic streams with 6/24 false accepts. The [confusion matrix](confusion.png) and [model comparison](comparison.md) belong to that release. The weights and frozen evaluation code were preserved. No fresh independent signer test is available for interactive-v2. Transfer to INCLUDE remains poor. Keep human confirmation and the text fallback. The next evaluation needs additional public signers, variant labels and realistic idle footage with no overlap with development data.
