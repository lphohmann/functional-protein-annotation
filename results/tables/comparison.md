| Model | Split | Trainable params | Epochs | Val macro-F1 | Test macro-F1 | 95% interval over classes | Test acc | GPUs | GPU-h |
|---|---|---|---|---|---|---|---|---|---|
| ESM-2 8M frozen + linear | cluster | 18,297 | 30 | 0.823 | 0.816 | [0.779, 0.852] | 0.880 | 1 | 0.07 |
| ESM-2 8M + LoRA | cluster | 79,737 | 5 | 0.827 | 0.834 | [0.793, 0.871] | 0.901 | 2 | 0.46 |
| ResNet-152 (scratch) | cluster | 38,525,625 | 15 | 0.912 | 0.922 | [0.906, 0.937] | 0.951 | 2 | 0.55 |
| ResNet-152 (scratch) | random | 38,525,625 | 15 | 0.955 | 0.954 | [0.943, 0.964] | 0.966 | 2 | 0.56 |

The interval resamples the 57 classes: it shows how much the average depends on which classes are hard. It does not include seed-to-seed variation (one seed per run) or test-sample noise within a class.
