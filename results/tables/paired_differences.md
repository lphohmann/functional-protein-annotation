| Comparison | Mean F1 difference | 95% interval (resampling classes) | Classes where first is better |
|---|---|---|---|
| ResNet - ESM LoRA (cluster) | +0.088 | [+0.056, +0.124] | 48 / 57 |
| ResNet - ESM frozen (cluster) | +0.106 | [+0.076, +0.137] | 50 / 57 |
| ESM LoRA - ESM frozen (cluster) | +0.018 | [-0.001, +0.036] | 35 / 57 |
| ResNet random split - ResNet cluster split | +0.032 | [+0.022, +0.044] | 51 / 57 |

Positive = the first model is better. If the interval excludes 0, the advantage is consistent across classes, not driven by a few. It is still one seed per model.
