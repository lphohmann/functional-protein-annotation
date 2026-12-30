#!/usr/bin/env bash
# Step 2 of data preparation: cluster sequences by similarity with MMseqs2.
#
#   bash scripts/cluster_seqs.sh data/proteins.fasta data/clusters
#
# Output: data/clusters_cluster.tsv  (two columns: representative_id <tab> member_id)
#
# Parameters (and why):
#   --min-seq-id 0.3  sequences >= 30% identical end up in the same cluster. 30% is a
#                     common cut-off in protein ML (below it, homology is hard to
#                     detect, so models must really generalise).
#   -c 0.8            the alignment must cover >= 80% of the sequences, so a shared
#                     short domain alone does not merge two different proteins.
#   --cov-mode 0      coverage is required on both query and target.
#
# Install MMseqs2:  conda install -c conda-forge -c bioconda mmseqs2
#                   (or download a static build from https://mmseqs.com)
set -euo pipefail

FASTA="${1:?usage: cluster_seqs.sh <fasta> <output-prefix> [min-seq-id]}"
PREFIX="${2:?usage: cluster_seqs.sh <fasta> <output-prefix> [min-seq-id]}"
MIN_ID="${3:-0.3}"
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT

mmseqs easy-cluster "$FASTA" "$PREFIX" "$TMP" \
    --min-seq-id "$MIN_ID" -c 0.8 --cov-mode 0 --threads "${THREADS:-8}"
