#!/usr/bin/env bash
set -euo pipefail
mkdir -p "$(dirname "$0")/../Data"
cd "$(dirname "$0")/../Data"
base="https://ossci-datasets.s3.amazonaws.com/mnist"
for f in train-images-idx3-ubyte train-labels-idx1-ubyte t10k-images-idx3-ubyte t10k-labels-idx1-ubyte; do
  if [ ! -f "$f" ]; then
    echo "fetching $f"
    curl -sL -o "$f.gz" "$base/$f.gz"
    gunzip -f "$f.gz"
  fi
done
ls -lh
