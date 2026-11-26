#!/usr/bin/env bash
set -euo pipefail

echo "==> Downloading WikiText-2 (Official ggml-org release)..."
mkdir -p datasets/wikitext-2-raw
curl -sL "https://huggingface.co/datasets/ggml-org/ci/resolve/main/wikitext-2-raw-v1.zip" -o datasets/wikitext-2-raw-v1.zip
unzip -q -o datasets/wikitext-2-raw-v1.zip -d datasets/
rm -f datasets/wikitext-2-raw/wiki.train.raw datasets/wikitext-2-raw/wiki.valid.raw datasets/wikitext-2-raw-v1.zip

echo "==> Downloading Needle In A Haystack corpus (Paul Graham Essays)..."
mkdir -p datasets/niah
curl -sL "https://raw.githubusercontent.com/dbredvick/paul-graham-to-kindle/main/paul_graham_essays.txt" \
     -o datasets/niah/paul_graham_essays.txt

echo "==> Datasets successfully downloaded."
