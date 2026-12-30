# Running on Kaggle (2x T4)

Free GPUs: ~30 GPU h/week, sessions last at most 12 h and the disk is wiped afterwards,
so download results after every run.

## One-time setup
1. Kaggle: verify your phone number (needed for GPU and internet).
2. GitHub: Settings -> Developer settings -> Fine-grained tokens -> new token,
   repository access = only `functional-protein-annotation`, permission **Contents: read-only**.
3. Kaggle notebook -> Add-ons -> Secrets -> add secret `GH_TOKEN` with that token.
4. Kaggle: New Dataset (private) named `ko-bench-data`, upload only `data/dataset.parquet`. It is mounted read-only at
   `/kaggle/input/datasets/<username>/ko-bench-data/` (check with `find /kaggle/input -name "*.parquet"`).
5. Notebook settings: Accelerator = **GPU T4 x2**, Internet = **On** (ESM-2 weights come from
   Hugging Face), then Add Data -> your `ko-bench-data`.
6. Make sure the latest code is pushed to GitHub (`git push origin main`).

## Notebook
The runner is `notebooks/kaggle_run.ipynb`: upload it to Kaggle (File -> Import notebook), attach the
dataset, and run the cells top to bottom. It explains each step. Do not paste the token into any cell; it is
read from the `GH_TOKEN` secret.

## Gotchas
- `torchrun --standalone` hangs on the Mac (hostname lookup) but is fine on Kaggle.
- T4s have no bf16, so mixed precision is fp16 (`amp: true`).
- Save the notebook with "Save & Run All (Commit)" for long runs so they continue after you close the tab.
