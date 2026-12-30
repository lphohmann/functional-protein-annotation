| Run | rare (510-1,310 seqs) | medium (1,490-4,660 seqs) | common (5,580-87,350 seqs) |
|---|---|---|---|
| ESM-2 8M frozen + linear (cluster) | 0.781 | 0.782 | 0.885 |
| ESM-2 8M + LoRA (cluster) | 0.777 | 0.818 | 0.907 |
| ResNet-152 (scratch) (cluster) | 0.898 | 0.918 | 0.949 |
| ResNet-152 (scratch) (random) | 0.945 | 0.952 | 0.966 |

Mean per-class test F1 within three groups of 19 classes each, ordered by class size (about 10 x the random-split test count).
