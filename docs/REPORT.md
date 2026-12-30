# Predicting protein function from sequence: a from-scratch ResNet versus ESM-2, evaluated on a similarity-aware split

## Abstract

Protein function classifiers are commonly evaluated on random train/test splits, which put close evolutionary relatives on both sides. We classify 421,579 microbial protein sequences into 57 KEGG Orthology (KO) classes and compare a 1D ResNet-152 trained from scratch with the protein language model ESM-2 (8M parameters), used as frozen features and fine-tuned with LoRA. Models are evaluated on a split that holds out whole MMseqs2 sequence clusters. On this split the ResNet reaches a test macro-F1 of 0.922, against 0.834 for ESM-2 with LoRA and 0.816 for frozen ESM-2 with a linear classifier. The same ResNet scores 0.954 on a random split, an inflation of about three points even though 97% of the random-split test sequences share a cluster with training data. The models were trained with a hand-written PyTorch DistributedDataParallel loop on two GPUs. All results come from a single training run per model.

## 1. Introduction

Assigning a function to a protein from its amino-acid sequence is a standard task in genome annotation. Sequence databases contain many closely related proteins, so a randomly chosen test sequence usually has a near-identical relative in the training set. A model can then score well by recognising that relative, and the score says little about how it will do on proteins from unfamiliar families. Splitting by sequence-similarity cluster removes this shortcut.

This project asks two questions. First, how do a convolutional network trained from scratch and a pretrained protein language model compare on KO classification when test proteins have no close relative in training? Second, how much does a random split overstate performance on the same data? The ResNet and ESM-2 models were trained with a plain-PyTorch multi-GPU implementation (DistributedDataParallel, DDP) on free Kaggle GPUs, which also made it possible to measure the cost and the speed-up of two-GPU training.

## 2. Methods and results

### 2.1 Data

The sequences come from a KEGG-derived FASTA file of 543,233 microbial protein records [1]. The KO identifier (a K number) in each header is the class label. We removed records without a valid label (2), exact duplicate sequences (112,819, 21% of the records), and classes with fewer than 500 sequences. No sequence had two different labels. The result is 421,579 sequences in 57 classes, with class sizes from 510 to 87,350 (median 2,313).

### 2.2 Splits and measured leakage

Two 80/10/10 train/validation/test splits were built on the same data.

* **Random split:** stratified by class.
* **Cluster split:** sequences were clustered with MMseqs2 [2] (minimum 30% sequence identity, 80% alignment coverage on both sequences), giving 18,682 clusters (largest: 7,387 sequences). Whole clusters were assigned to one side. Because clusters cannot be divided, the proportions are 77/11/11, and every class still has validation and test sequences.

For each split we measured the share of validation and test sequences whose cluster also contains training sequences:

| | random split | cluster split |
|---|---|---|
| test sequences with a same-cluster training relative | 97.2% | 0% |
| validation sequences with a same-cluster training relative | 97.0% | 0% |

The data are highly redundant, so a random split almost always leaves a relative of each test protein in training. Training sets were capped at 1,500 sequences per class to fit the compute budget (67,495 sequences for the cluster split, 69,448 for the random split). Validation and test sets were not subsampled (cluster split: 47,768 and 48,819 sequences; random split: 42,158 each).

### 2.3 Models

**ResNet-152 (scratch).** A 1D bottleneck ResNet [3] with blocks per stage (3, 8, 36, 3), 38.5 M parameters, all trained from random initialisation. This is a reimplementation, in plain PyTorch, of the ResNet-152 used in an earlier project on the same task [8], in which the ResNet models were trained on the Tetralith cluster at the National Supercomputer Centre (NSC) in Linköping. Amino acids are one-hot encoded on the GPU, followed by a strided convolution and max-pooling stem, four residual stages, global average pooling and a linear layer. The last batch-normalisation scale of every block is initialised to zero so that each block starts as an identity.

**ESM-2, frozen.** ESM-2 with 8M parameters (6 layers, hidden size 320) [4]. Every sequence is embedded once by the frozen model and the final-layer residue vectors are mean-pooled (padding excluded). A linear layer (18,297 parameters) is trained on the standardised embeddings.

**ESM-2, LoRA.** The same backbone with its weights frozen and low-rank adapters [5] (rank 8, alpha 16, dropout 0.05) added to the attention query and value projections of every layer, plus a linear classification head on the mean-pooled output. 79,737 of 7.49 M parameters (1.06%) are trained.

### 2.4 Training and evaluation

All models use a class-weighted cross-entropy loss with weights proportional to the class count to the power of -0.5, so that rare classes are not ignored. The ResNet and LoRA models are trained with AdamW [6] (weight decay 0.01), a one-cycle learning-rate schedule [7] (20% warm-up), gradient clipping at 1.0 and fp16 mixed precision with loss scaling. The frozen probe uses AdamW with a constant learning rate. The recipes differ between models, and no hyperparameter search was performed:

| Model | Epochs | Global batch | Peak learning rate |
|---|---|---|---|
| ResNet-152 | 15 | 256 | 1e-3 |
| ESM-2 + LoRA | 5 | 64 | 5e-4 |
| ESM-2 frozen + linear | 30 | 512 | 1e-3 |

The epoch with the highest validation macro-F1 is kept and evaluated once on the test set. Macro-F1, the unweighted mean of the per-class F1 scores, is the main metric because the classes are strongly imbalanced; accuracy is reported alongside it. Every run uses seed 0.

### 2.5 Multi-GPU training

The ResNet and LoRA runs use two NVIDIA T4 GPUs with `torchrun` and PyTorch DDP, implemented explicitly rather than through a training framework. The points that need care in this setting:

* Each rank sees a disjoint shard of the data, and the sampler is re-seeded every epoch.
* The global batch size is fixed and divided by the number of GPUs, so that one- and two-GPU runs optimise identically.
* Evaluation uses a sampler without padding, so every validation and test sequence is counted exactly once. Each rank builds a confusion matrix on its shard, the matrices are summed across ranks, and the macro-F1 is computed once from the sum (per-rank F1 values cannot be averaged).
* Only rank 0 logs and writes checkpoints. The gradient scaler is unscaled before clipping.

All experiments reported here were run in Kaggle notebooks: two T4 GPUs for the ResNet and LoRA runs, one GPU for the frozen probe. A Slurm launch script for the same training code is included (`scripts/slurm/train_ddp.sbatch`), but it was not used for the results in this report.

In a two-epoch trial of the ResNet on the cluster split, one epoch took 81.5 s on one GPU and 52.3 s on two, a speed-up of 1.56x (78% efficiency). This is a short trial on PCIe-connected GPUs, not a scaling study. Test macro-F1 after the trial was 0.847 (one GPU) and 0.852 (two GPUs).

### 2.6 Results

**Model comparison.** Table 1 and Figure 1 show the test results on the cluster split, and for the ResNet also on the random split.

| Model | Split | Trainable parameters | Val macro-F1 | Test macro-F1 | Test accuracy | GPU-hours |
|---|---|---|---|---|---|---|
| ESM-2 frozen + linear | cluster | 18,297 | 0.823 | 0.816 | 0.880 | 0.07 |
| ESM-2 + LoRA | cluster | 79,737 | 0.827 | 0.834 | 0.901 | 0.46 |
| ResNet-152 | cluster | 38,525,625 | 0.912 | **0.922** | 0.951 | 0.55 |
| ResNet-152 | random | 38,525,625 | 0.955 | 0.954 | 0.966 | 0.56 |

*Table 1. Single training run per row. GPU-hours = wall-clock time x number of GPUs, including validation.*

![Test macro-F1 of the four runs](../results/figures/comparison.png)

*Figure 1. Dot: test macro-F1. Bar: 95% interval from resampling the 57 classes, which does not include variation between training runs.*

Because per-sequence predictions were not stored, uncertainty was estimated by resampling the 57 classes (paired across models). This shows whether a difference is consistent across classes, not how much it would change with another seed.

| Comparison (test macro-F1) | Mean difference | 95% interval | Classes where the first model is better |
|---|---|---|---|
| ResNet - ESM-2 LoRA (cluster) | +0.088 | [+0.056, +0.124] | 48 / 57 |
| ResNet - ESM-2 frozen (cluster) | +0.106 | [+0.076, +0.137] | 50 / 57 |
| ESM-2 LoRA - ESM-2 frozen (cluster) | +0.018 | [-0.001, +0.036] | 35 / 57 |
| ResNet random - ResNet cluster | +0.032 | [+0.022, +0.044] | 51 / 57 |

*Table 2. Paired class-level bootstrap.*

The ResNet is ahead of both ESM-2 variants on most classes. The advantage of LoRA over the frozen probe is small, and the interval includes zero. The ResNet training loss fell to about 1e-4 (the training set is memorised) while validation macro-F1 kept improving until the last epoch.

**Performance by class size.** Classes were sorted by size and divided into three groups of 19 (rare: 510 to 1,310 sequences; medium: 1,490 to 4,660; common: 5,580 to 87,350).

| Mean per-class test F1 | rare | medium | common |
|---|---|---|---|
| ESM-2 frozen + linear (cluster) | 0.781 | 0.782 | 0.885 |
| ESM-2 + LoRA (cluster) | 0.777 | 0.818 | 0.907 |
| ResNet-152 (cluster) | 0.898 | 0.918 | 0.949 |
| ResNet-152 (random) | 0.945 | 0.952 | 0.966 |

*Table 3.*

![F1 per class against class size](../results/figures/f1_by_class_size.png)

*Figure 2. Each dot is one class (cluster split). Dotted lines: group means.*

The ESM-2 models lose most on rare and medium classes, which also explains why their macro-F1 is lower than their accuracy. The ResNet is not better on every class: ESM-2 + LoRA wins on 9 of 57, for example the smallest class, K00196 (510 sequences; F1 0.947 against 0.784 for the ResNet), although that class has only 68 test sequences. One large class, K01007 (6,420 sequences), is the hardest for all models, including on the random split.

**Effect of the split.** The same ResNet scores 0.954 on the random split and 0.922 on the cluster split. Macro-F1 is 3.2 points higher on the random split, and 51 of 57 classes score lower on the cluster split (Figure 3). The test sets of the two splits contain different sequences, so the comparison is not on identical data.

![F1 per class, random split against cluster split](../results/figures/leakage_per_class.png)

*Figure 3. Each dot is one class. Points below the dashed line score lower on the cluster split. Labels: KO identifier (class size).*

## 3. Discussion

On proteins from clusters unseen in training, the ResNet trained from scratch clearly outperformed ESM-2 8M, both frozen and with LoRA. This is the opposite of the common expectation that pretrained models win. The experiments do not isolate the cause, but several factors could contribute. ESM-2 8M is the smallest member of its family. The LoRA run was short, with validation F1 still rising at the last epoch. Mean pooling compresses a protein into one 320-dimensional vector, which may discard detail that the convolutional network can use. The ResNet also had far more trainable parameters and more epochs. KO classes are defined by conserved sequence features, which suits a motif-detecting convolutional network. The result should therefore be read as applying to this model size, this data budget and these recipes, not as a general statement about protein language models.

The random split overstated performance by about three points of macro-F1 for the ResNet. This is a smaller inflation than the 97% shared-cluster rate suggests. A likely reason is that class-defining features are learnable and transfer across clusters. Another is that 30%-identity clustering does not remove all remote similarity, so the cluster split may itself still be somewhat optimistic. The ESM-2 models were evaluated only on the cluster split, so we cannot say whether they are affected more or less by leakage.

**Limitations.** Each result is a single training run, with no hyperparameter search and a different recipe per model, so differences of one or two points (such as LoRA versus the frozen probe) are not established. The class-level intervals do not capture seed variance or test-sample noise. Training data were capped at 1,500 sequences per class, and only ESM-2 8M was tested. Labels come from KEGG's own sequence-based annotation, so the benchmark measures agreement with that annotation. Confusion matrices and per-sequence predictions were not saved, so it is unknown which classes are confused with which. The two-GPU speed-up comes from a short trial.

**Future work.** Repeating the runs with several seeds, larger ESM-2 models and longer LoRA or full fine-tuning would show whether the ranking holds. Saving confusion matrices would allow an analysis of systematic confusions between classes.

## Acknowledgements

The ResNet models of the earlier project [8] were trained on the Tetralith cluster at the National Supercomputer Centre (NSC), Linköping University. The experiments in this report were run on Kaggle's free GPU resources.

## Code and data availability

Code, configuration files, per-run results, tables and figures are in this repository (see the [README](../README.md) for layout and instructions, and the [code guide](CODE_GUIDE.md)). Everything reported here can be regenerated from `results/runs/` with the scripts in `analysis/`. The sequence data are not redistributed.

## References

1. Kanehisa M, Goto S. KEGG: Kyoto Encyclopedia of Genes and Genomes. *Nucleic Acids Research* 28, 27-30 (2000).
2. Steinegger M, Soding J. MMseqs2 enables sensitive protein sequence searching for the analysis of massive data sets. *Nature Biotechnology* 35, 1026-1028 (2017).
3. He K, Zhang X, Ren S, Sun J. Deep residual learning for image recognition. *CVPR* (2016).
4. Lin Z, et al. Evolutionary-scale prediction of atomic-level protein structure with a language model. *Science* 379, 1123-1130 (2023).
5. Hu EJ, et al. LoRA: Low-rank adaptation of large language models. *ICLR* (2022).
6. Loshchilov I, Hutter F. Decoupled weight decay regularization. *ICLR* (2019).
7. Smith LN, Topin N. Super-convergence: very fast training of neural networks using very large learning rates. arXiv:1708.07120 (2017).
8. lphohmann. Deep-Learning-based-functional-annotation-of-microbial-proteins. GitHub repository, https://github.com/lphohmann/Deep-Learning-based-functional-annotation-of-microbial-proteins
