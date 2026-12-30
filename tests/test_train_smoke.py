"""End-to-end smoke tests: training runs, learns, and the DDP path bookkeeps metrics correctly."""

import json
import os
import socket
import subprocess
import sys

import pandas as pd

TINY = [
    "model=resnet1d", "resnet_layers=[1,1,1,1]", "epochs=6", "global_batch_size=32",
    "lr=0.003", "num_workers=0", "amp=false", "max_len=100",
]


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def run(launcher, synthetic_path, out_dir, name):
    args = launcher + ["-m", "kobench.train", f"dataset={synthetic_path}", f"out_dir={out_dir}", f"name={name}"] + TINY
    subprocess.run(args, check=True, env={**os.environ, "OMP_NUM_THREADS": "1"}, timeout=900)
    return json.load(open(f"{out_dir}/{name}/results.json"))


def test_single_process_learns_the_synthetic_task(synthetic_path, tmp_path):
    res = run([sys.executable], synthetic_path, tmp_path, "single")
    assert res["test"]["macro_f1"] > 0.45  # chance level is 0.25 with 4 classes
    assert res["n_trainable_params"] == res["n_params"]


def test_two_process_ddp_evaluates_every_test_sample_once(synthetic_path, tmp_path):
    """2 CPU processes (gloo backend) launched like on a cluster. Evaluation shards are summed
    with all_reduce, so the evaluated count must equal the test-set size (nothing lost/duplicated).

    The explicit loopback rendezvous avoids hangs on machines (e.g. some Macs) whose hostname
    does not resolve; on a normal cluster `torchrun --standalone` is enough."""
    launcher = [sys.executable, "-m", "torch.distributed.run", "--rdzv-backend=c10d",
                f"--rdzv-endpoint=127.0.0.1:{free_port()}", "--local-addr=127.0.0.1", "--nproc_per_node=2"]
    res = run(launcher, synthetic_path, tmp_path, "ddp")
    assert res["world_size"] == 2
    n_test = int((pd.read_parquet(synthetic_path)["split_random"] == "test").sum())
    assert res["test"]["n_samples"] == n_test
