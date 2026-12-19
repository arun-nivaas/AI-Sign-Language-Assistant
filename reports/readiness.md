# Experimental release · Academic demo only

**Automatic recognition missed the release targets.** Use clearly labelled public replay and confirm every word. Software tests passed. Evidence for reliable recognition of unfamiliar users is insufficient. No live accuracy, real idle false-positive rate or GPU latency was measured.

## Frozen test results

Three held-out ISL500 signers, User001, User002 and User011, each supplied one recording per target word and eight unfamiliar words. All 60 source clips were evaluable. There were no missing or corrupt files. The 36 positive recordings appear once per experiment. The two experiments share footage.

| Measure | Isolated clips | Automatic constructed stream |
|---|---|---|
| First attempt correct | 31/36 (86.11%) | 29/36 (80.56%) |
| Wrong known word | 0/36 | 0/36 |
| Miss or retry | 5/36 (13.89%) | 7/36 (19.44%) |
| Accuracy among accepted known attempts | 31/31 | 29/29 |
| Unknowns falsely accepted | 6/24 (25%) | 6/24 (25%) |
| Unknowns without a target output | 18/24 (75%) | 18/24 (75%) |

Isolated macro F1 over the 12 classes was 0.9167. Isolated correct counts per signer were 12/12, 10/12 and 9/12 respectively. Each word has only three independent test recordings. A single example changes pooled accuracy by 2.78 percentage points. The zero wrong-word count excludes unknowns. The six false accepts make unattended interpretation unreliable.

[Confusion matrix](confusion.png) · [Counts](confusion.csv) · [All metrics](metrics.json) · [Errors](errors.md) · [Validation comparison](comparison.md) · [Tests](testing.md)

## Automatic timing and errors

The recogniser saw original decoded video samples in timestamp order at a nominal 12 Hz with seven simulated blank observations between clips and after the last. It did not reset at label boundaries. The pairing rule greedily matches maximum overlap at IoU ≥0.30, then reference and event order without using class. Reference spans were estimated from the first and last visible raised hand in each recording. The detector uses a related visibility heuristic, so boundary evidence is partly dependent and lacks human timing annotations.

There were 27 rejected events, zero unmatched references, zero extra emissions, zero duplicates and zero premature accepted results. Multiple rejected events can occur within one reference. A separate repeated-clip check produced 2/2 correct and adds no independent evidence. Median and p95 output delays were 270 and 338 ms in video time, excluding compute and UI overhead. Raw decode plus tracking processed 3,016 sampled frames at 21.18 frames/s on CPU, with zero additional drops after sampling. Cached event replay ran at 244.23 frames/s. These are offline stage measurements. Other software checks overlapped part of the run.

The provisional goals were ≥90% correct, ≤5% wrong and ≤5% unknown false acceptance. Only the paired wrong-word goal passed. Good Morning lost two successes between isolated and automatic evaluation. Evening mapped to Please for all three signers. Accident mapped to Help, Bath to Water and Close to Thank You once each. Next, annotate boundaries on new public development videos, gather more public lookalike negatives and compare a learned rejection model with the current gate. Use fresh untouched signers to evaluate any change.

## Model and limitations

The selected ensemble averages two seeds each of pooled dense, GRU and Conv1D–BiLSTM networks. Its 86 inputs describe the higher hand, fingertip geometry, hand count, shoulder-relative wrist and separation. The decision gate requires quality ≥0.42, confidence ≥0.70 and margin ≥0.05. The training-only scaler and label order are in the bundle. There were 118/118 correct ungated training positives, two quality exclusions and 24 further training negatives for the CNN. Validation gave 24/24 raw, 22/24 gated isolated and 21/24 automatic. Both gated views falsely accepted 2/16 unknowns. Selecting among 18 runs on two validation signers introduces selection uncertainty.

All 12 tested words are Hello, Thank You, Please, Help, Yes, No, Water, Doctor, Wait, Good Morning, Pain and Medicine. This system requires isolated gestures with release between signs. It cannot translate continuous signing. The secondary INCLUDE transfer check scored just 12/91 overall with one wrong and 78 retries. Public sources differ in hand visibility and sampling. Neither result warrants a claim of broad real-world reliability.

## Live display update

The camera panel now includes an in-memory moving preview, optional hand outlines and display-only mirroring. See [follow-up verification](testing.md#camera-preview-follow-up) for the Chrome test and timed mock camera check. These engineering changes leave the frozen accuracy results unchanged.
