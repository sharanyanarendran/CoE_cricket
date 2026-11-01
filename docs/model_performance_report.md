# Shot Recognition — Model Performance Report

All numbers below were measured by `ai/shot_recognition/train.py` on this machine; none are estimated.
Test split = grouped (near-duplicate-cluster) hold-out; player identity is not available in the dataset.

| run | model | val macro-F1 | test acc | test macro-F1 | test top-3 | best epoch |
|---|---|---|---|---|---|---|
| cnn_lstm_resnet18 | cnn_lstm | 0.711 | 0.715 | 0.710 | 0.926 | 10 |
| frame_cnn_resnet18 | frame_cnn | 0.722 | 0.763 | 0.749 | 0.952 | 12 |

Selected by validation macro-F1: **frame_cnn_resnet18**.

## Per-class test F1 (selected model)

| class | F1 | support |
|---|---|---|
| cover | 0.762 | 27 |
| defense | 0.909 | 27 |
| flick | 0.735 | 27 |
| hook | 0.786 | 27 |
| late_cut | 0.733 | 27 |
| lofted | 0.793 | 27 |
| pull | 0.627 | 27 |
| square_cut | 0.378 | 27 |
| straight | 0.929 | 27 |
| sweep | 0.836 | 27 |

Confusion matrix: `ai/shot_recognition/models/frame_cnn_resnet18/confusion_matrix.png`

## Caveats

- CNN-LSTM is an experiment; it is selected only if it wins on validation.
- Dataset provides no player ids; real-world accuracy on unseen players/venues is unmeasured until club footage is added.