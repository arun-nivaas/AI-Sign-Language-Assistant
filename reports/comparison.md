# Validation comparison

Each row uses 24 known attempts and 16 distractors in each view. Raw hits ignore rejection. Automatic counts here use paired validation events. See val_metrics.json for the final full stream including any extra outputs.

| Model | Width | Seed | Training hits | Raw hits | Isolated hits | Automatic hits | Wrong | False accepts | Utility |
|---|---|---|---|---|---|---|---|---|---|
| pool | 128 | 42 | 116/118 | 22 | 19 | 19 | 1 | 7 | 0.292 |
| pool | 128 | 73 | 116/118 | 22 | 14 | 13 | 0 | 5 | 0.250 |
| pool | 140 | 42 | 113/118 | 21 | 14 | 14 | 0 | 4 | 0.333 |
| pool | 140 | 73 | 118/118 | 23 | 18 | 18 | 0 | 6 | 0.375 |
| pool | 86 | 42 | 118/118 | 22 | 14 | 14 | 0 | 1 | 0.521 |
| pool | 86 | 73 | 118/118 | 22 | 19 | 18 | 0 | 1 | 0.708 |
| gru | 128 | 42 | 118/118 | 16 | 4 | 4 | 0 | 0 | 0.167 |
| gru | 128 | 73 | 114/118 | 15 | 9 | 8 | 1 | 3 | 0.104 |
| gru | 140 | 42 | 118/118 | 18 | 11 | 11 | 1 | 5 | 0.083 |
| gru | 140 | 73 | 118/118 | 19 | 13 | 13 | 1 | 5 | 0.167 |
| gru | 86 | 42 | 110/118 | 24 | 24 | 24 | 0 | 7 | 0.562 |
| gru | 86 | 73 | 118/118 | 24 | 20 | 20 | 0 | 6 | 0.458 |
| cnn | 86 | 42 | 118/118 | 24 | 23 | 22 | 1 | 6 | 0.531 |
| cnn | 86 | 73 | 118/118 | 24 | 18 | 17 | 0 | 2 | 0.604 |
| cnn | 140 | 42 | 117/118 | 22 | 19 | 18 | 1 | 5 | 0.396 |
| cnn | 140 | 73 | 118/118 | 21 | 18 | 17 | 2 | 4 | 0.385 |
| ensemble | 86 | all | 118/118 | 24 | 22 | 21 | 0 | 2 | 0.771 |
| ensemble | 140 | all | 118/118 | 23 | 18 | 17 | 1 | 3 | 0.479 |

Width 128 uses hand shape and masks. Width 140 adds shoulder-relative position, separation and velocity. Width 86 uses the higher detected hand, its wrist and finger geometry, hand count and separation. The CNN trials also used uniform targets on 24 non-target training clips. Architecture and training objective both changed for those runs.