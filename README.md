# Functional protein annotation

Classifying microbial proteins into KEGG Orthology (KO) functional classes from their amino-acid sequence, and measuring how much of a good score is real.

I compare a 1D ResNet-152 trained from scratch with the protein language model ESM-2 (8M parameters), used frozen and fine-tuned with LoRA. The evaluation uses a similarity-aware train/test split (MMseqs2 clusters), so test proteins have no close relative in the training data. Training is plain PyTorch with multi-GPU DistributedDataParallel (DDP), written without a training framework, and run on Kaggle's free 2x T4 GPUs.

Protein function classifiers are usually evaluated on random train/test splits, which put close relatives of every test protein into the training data. This project measures how much that matters, and what the models can do when it is removed.

The ResNet-152 is a reimplementation, in plain PyTorch, of the model from an [earlier project on the same task](https://github.com/lphohmann/Deep-Learning-based-functional-annotation-of-microbial-proteins), where the ResNet models were trained on the Tetralith cluster at the National Supercomputer Centre (NSC) in Linköping. The commit history of this repository before the last commit is that earlier project. All experiments reported here were run on Kaggle's free GPUs.

## Results

Test macro-F1 on the cluster split (57 classes, at most 1,500 training sequences per class, one training run per model):

| Model | Trainable parameters | Epochs | Test macro-F1 | Test accuracy |
|---|---|---|---|---|
| ESM-2 8M, frozen, linear classifier | 18 thousand | 30 | 0.816 | 0.880 |
| ESM-2 8M + LoRA | 80 thousand | 5 | 0.834 | 0.901 |
| ResNet-152, from scratch | 38.5 million | 15 | **0.922** | 0.951 |
| ResNet-152, from scratch, *random* split | 38.5 million | 15 | 0.954 | 0.966 |

![Test macro-F1 of the four runs](results/figures/comparison.png)

What I take from this:

* The ResNet trained from scratch is clearly ahead of both ESM-2 variants on unseen protein clusters. It is better on 48 of the 57 classes than the LoRA model, and the gap is largest for rare classes (mean F1 0.90 vs 0.78 for the 19 rarest classes). I expected the pretrained model to do better. ESM-2 8M is the smallest model of its family, the LoRA run was short and still improving, and nothing was tuned, so this says little about larger models.
* LoRA is only slightly better than the frozen probe, and not consistently across classes.
* A random split overstates performance, but by less than I had assumed: 0.954 against 0.922 for the same ResNet, even though 97% of the random-split test sequences have a relative in training. 51 of the 57 classes score lower on the cluster split.
* Every number is a single training run. Differences of one or two points are not established. The report explains what the class-level confidence intervals do and do not cover.

Methods, per-class results and the discussion are in the [report](docs/REPORT.md).

## What the project covers

* **Leakage-aware evaluation.** Exact duplicates are removed (21% of the records), sequences are clustered with MMseqs2 (30% identity, 80% coverage), and whole clusters are assigned to train, validation or test. The share of test sequences with a same-cluster training relative is measured for both splits (97.2% random, 0% cluster).
* **Multi-GPU training from scratch.** `torchrun` + DDP with the details handled explicitly: sharded and re-shuffled data per epoch, a fixed global batch size so 1 and N GPUs optimise identically, evaluation that visits every sample exactly once, metrics from a summed confusion matrix, rank-0-only logging and checkpoints, mixed precision with a gradient scaler. A first 2-epoch trial measured 1.56x speed-up on two T4s (78% efficiency).
* **Three model families behind one training script,** driven by small YAML configs with `key=value` overrides.
* **Tests.** Nine CPU tests: metrics against scikit-learn, split integrity (no cluster in two splits), a model that must learn a synthetic task, and a two-process DDP run that checks every test sample is evaluated once.
* **Analysis from committed results.** Tables and figures are regenerated from `results/runs/*/results.json` by two short scripts.
* **A project report** in paper format ([docs/REPORT.md](docs/REPORT.md)): methods, results and discussion.

## Repository layout

| Path | Contents |
|---|---|
| `src/kobench/` | data handling, ResNet and ESM models, the DDP-aware training loop, metrics |
| `scripts/` | data preparation (cleaning, clustering, splits), frozen-ESM probe, a Slurm script (not tested on a cluster) |
| `configs/` | one YAML file per model |
| `notebooks/kaggle_run.ipynb` | the runner used on Kaggle; it only launches the scripts |
| `analysis/` | tables and figures from the run results |
| `results/` | data and split statistics, the result file of every run, tables, figures |
| `tests/` | CPU tests |
| `docs/` | [report](docs/REPORT.md), [code guide](docs/CODE_GUIDE.md), [Kaggle setup](docs/KAGGLE.md) |

The [code guide](docs/CODE_GUIDE.md) describes what each file does.

## Running it

The sequence data is not included. It comes from a KEGG-derived FASTA file (`CH4_database_protein.faa`) that has to be put in `data/raw/`. The tests run without it, on synthetic data.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt && pip install -e .
pytest -q                                   # CPU, about 2 minutes

# data: clean + deduplicate, cluster with MMseqs2 (needs `mmseqs` on the PATH), build both splits
python scripts/prep_data.py --faa data/raw/CH4_database_protein.faa
bash scripts/cluster_seqs.sh data/proteins.fasta data/clusters
python scripts/make_splits.py --clusters data/clusters_cluster.tsv

# training: one GPU or CPU, or several GPUs with DDP
python -m kobench.train --config configs/resnet.yaml
torchrun --standalone --nproc_per_node=2 -m kobench.train --config configs/resnet.yaml
torchrun --standalone --nproc_per_node=2 -m kobench.train --config configs/esm_lora.yaml
python scripts/frozen_probe.py --esm-model esm2_8m --split cluster

# tables and figures from results/runs/
python analysis/make_tables.py && python analysis/make_figures.py
```

Any setting can be overridden on the command line, for example `split=random epochs=3`. The reported runs were made with the Kaggle notebook, which does the same on a free 2x T4 machine ([setup notes](docs/KAGGLE.md)).

## Limitations

* One seed per model, no hyperparameter search, and a different training recipe per model, so small differences are not conclusive.
* Training data is capped at 1,500 sequences per class.
* Only the smallest ESM-2 model was tried.
* A 30%-identity clustering reduces homology leakage but does not remove all remote similarity.
* KO labels come from KEGG's own sequence-based annotation, so the benchmark measures agreement with it, not experimentally verified function.
* Confusion matrices and per-sequence predictions were not saved, so there is no analysis of which classes are confused with which.
* The multi-GPU scaling was measured only in a short trial on two T4 GPUs, and the Slurm script has never been run on a cluster.

The full list is in the [report](docs/REPORT.md#3-discussion).

## License

MIT, see [LICENSE](LICENSE).
