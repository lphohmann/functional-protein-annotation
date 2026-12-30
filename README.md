# Functional protein annotation

Classifying microbial proteins into KEGG Orthology (KO) functional classes from their amino-acid sequence, and measuring how much of a good score is real.

I compare a 1D ResNet-152 trained from scratch with the protein language model ESM-2 (8M parameters), used frozen and fine-tuned with LoRA. The evaluation uses a similarity-aware train/test split (MMseqs2 clusters), so test proteins have no close relative in the training data. Training is plain PyTorch with multi-GPU DistributedDataParallel (DDP), launched with `torchrun` either standalone or as a Slurm batch job.

Protein function classifiers are usually evaluated on random train/test splits, which put close relatives of every test protein into the training data. This project measures how much that matters, and what the models can do when it is removed.

This is the second generation of the project. The original ResNet-152 was trained on the Tetralith cluster at the National Supercomputer Centre (NSC) in Linköping, as Slurm batch jobs on its T4 GPU nodes. This version adds the ESM-2 comparison and the leakage-aware evaluation, and replaces fastai with plain PyTorch and an explicit DDP implementation; `scripts/slurm/train_ddp.sbatch` runs that training as a Tetralith job. The four benchmark runs below were all made on Kaggle 2x T4 machines, so every model is compared on identical hardware.

## Repository layout

| Path | Contents |
|---|---|
| `src/kobench/` | data handling, ResNet and ESM models, the DDP-aware training loop, metrics |
| `scripts/` | data preparation (cleaning, clustering, splits), frozen-ESM probe, a Slurm batch script for Tetralith (written for this version, not re-run there) |
| `configs/` | one YAML file per model |
| `notebooks/kaggle_run.ipynb` | the runner used on Kaggle; it only launches the scripts |
| `analysis/` | tables and figures from the run results |
| `results/` | data and split statistics, the result file of every run, tables, figures |
| `tests/` | CPU tests |
| `docs/` | [report](docs/REPORT.md), [code guide](docs/CODE_GUIDE.md), [Kaggle setup](docs/KAGGLE.md) |

The [code guide](docs/CODE_GUIDE.md) describes what each file does.

## Results

Test macro-F1 on the cluster split (57 classes, at most 1,500 training sequences per class, one training run per model):

| Model | Trainable parameters | Epochs | Test macro-F1 | Test accuracy |
|---|---|---|---|---|
| ESM-2 8M, frozen, linear classifier | 18 thousand | 30 | 0.816 | 0.880 |
| ESM-2 8M + LoRA | 80 thousand | 5 | 0.834 | 0.901 |
| ResNet-152, from scratch | 38.5 million | 15 | **0.922** | 0.951 |
| ResNet-152, from scratch, *random* split | 38.5 million | 15 | 0.954 | 0.966 |

The ResNet trained from scratch is ahead of both ESM-2 variants on unseen protein clusters, on 48 of the 57 classes and by most on the rare ones. I expected the pretrained model to win; ESM-2 8M is the smallest of its family, the LoRA run was short and still improving, and nothing was tuned, so this says little about larger models. LoRA is only marginally better than the frozen probe. The random split inflates macro-F1 by three points, less than the 97% shared-cluster rate had led me to expect. Every number is a single training run, so differences of one or two points are not established.

Methods, per-class results, confidence intervals and the discussion are in the [report](docs/REPORT.md).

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

# the same training as a Slurm batch job (Tetralith: 1 task, 32 cores, 1x T4)
sbatch scripts/slurm/train_ddp.sbatch configs/resnet.yaml name=resnet152_cluster

# tables and figures from results/runs/
python analysis/make_tables.py && python analysis/make_figures.py
```

## License

MIT, see [LICENSE](LICENSE).
