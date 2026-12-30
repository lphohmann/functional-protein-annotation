# Code guide

What each file does and how they fit together. For the reasoning behind the design choices see
[REPORT.md](REPORT.md); the in-code comments explain individual lines (`# DDP:` marks multi-GPU details).

## How a run flows

```
configs/*.yaml  +  key=value overrides
        |
   train.py  ->  data.load_splits   (pick split, cap per class)
        |    ->  models.build_model_and_collator   (ResNet or ESM + matching batching)
        |    ->  DDP wrap, loss, AdamW + one-cycle schedule
        |    ->  epoch loop: train, evaluate (confusion matrix), keep best epoch
        v
runs/<name>/results.json   (plus best.pt, config.yaml, tensorboard logs)
```

## `src/kobench/` (the library)

| File | Contents |
|---|---|
| `data.py` | FASTA reading and label parsing (`read_fasta`, `parse_ko`), `load_splits` (reads `dataset.parquet`, selects the random or cluster split, caps training sequences per class), `class_weights` (loss weights ~ count^-0.5), `ProteinDataset` (holds raw strings), and the two collators that turn a batch of strings into tensors: `ResNetCollator` (20-letter alphabet, fixed-length encoding, `max_len` in the config) and `EsmCollator` (ESM tokenizer, pads to the longest sequence in the batch). |
| `models/resnet1d.py` | `Bottleneck1d` (1x1 -> 3 -> 1x1 convolutions plus a shortcut) and `ResNet1d` (stem, four stages of blocks, global average pool, linear layer). With layers `[3, 8, 36, 3]` it is a ResNet-152. One-hot encoding happens inside `forward`, on the GPU. |
| `models/esm_model.py` | `EsmClassifier`: a pretrained ESM-2 backbone from Hugging Face, mean pooling over real residues, and a linear head. The `mode` argument chooses `frozen` (nothing in the backbone is trained), `lora` (adapters added with `peft`) or `full` (everything trained). |
| `models/__init__.py` | `build_model_and_collator(cfg, n_classes)`: reads `cfg["model"]` and returns the right model together with its collator, so `train.py` does not need to know the model types. |
| `train.py` | The single training entry point. `load_config` merges defaults, YAML and command-line overrides. `main` sets up (distributed) training, runs the loop, evaluates on validation each epoch, and writes `results.json`. `evaluate` returns a confusion matrix summed over all GPUs. `ShardSampler` splits evaluation data over GPUs without duplicating samples. |
| `metrics.py` | Macro F1, accuracy and per-class F1 computed from a confusion matrix. A confusion matrix can be summed across GPUs; per-GPU F1 scores cannot be averaged, which is why evaluation is built around it. |
| `utils_dist.py` | Small wrappers: read `RANK` / `WORLD_SIZE` / `LOCAL_RANK` set by `torchrun`, initialise the process group, `barrier`, `all_reduce_sum`, seeding. Without those variables everything runs as a single process. |

## `scripts/` (command-line steps)

| File | Purpose |
|---|---|
| `prep_data.py` | Step 1. Raw KEGG FASTA to a clean table: drops invalid and ambiguous labels, removes exact duplicate sequences, keeps classes with enough sequences. Writes `proteins.parquet`, `proteins.fasta` and `results/data_stats.json`. |
| `cluster_seqs.sh` | Step 2. Clusters the sequences with MMseqs2 (30% identity, 80% coverage). |
| `make_splits.py` | Step 3. Builds the random split and the cluster split (80/10/10, whole clusters on one side) and measures how many random-split test sequences share a cluster with training. Writes `dataset.parquet` and `results/split_stats.json`. |
| `frozen_probe.py` | Frozen-ESM baseline: embeds all sequences once (cached), then trains a linear or MLP head on the embeddings. Not distributed. |
| `build_report_pdf.py` | Compiles `docs/REPORT.md` into a PDF (needs `pypandoc_binary` and the `tectonic` LaTeX engine). |
| `slurm/train_ddp.sbatch` | The same training as a cluster job. Written but not yet tested on a cluster. |

## Other folders

| Path | Purpose |
|---|---|
| `configs/` | One YAML per model (`resnet.yaml`, `esm_lora.yaml`). Flat keys; every key can be overridden as `key=value`. |
| `notebooks/kaggle_run.ipynb` | The runner used on Kaggle. Only launches the scripts above; contains no model code. |
| `tests/` | CPU tests: metrics against scikit-learn, cluster-split integrity, a model that has to learn a synthetic task, and a 2-process DDP run that checks every test sample is evaluated exactly once. |
| `results/` | Small JSON files that are committed: data and split statistics, and `results/runs/<name>.json` for every finished run. |
| `runs/` | Raw training output (checkpoints, logs). Not in git. |
| `analysis/` | Turns `results/runs/*/results.json` into tables and figures, on CPU in seconds. `common.py`: run names, colours, class-size groups and the bootstrap over classes. `make_tables.py` -> `results/tables/` (comparison, paired differences, F1 by class size, hardest classes, leakage drop). `make_figures.py` -> `results/figures/` (comparison, training curves, F1 by class size, leakage per class). Run both with `python analysis/make_tables.py` and `python analysis/make_figures.py`. |
