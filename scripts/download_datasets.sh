#!/usr/bin/env bash
set -euo pipefail

echo "==> Downloading WikiText-2..."
mkdir -p datasets/wikitext-2-raw
curl -sL https://raw.githubusercontent.com/ggerganov/llama.cpp/master/examples/perplexity/wikitext-2-raw/wiki.test.raw \
     -o datasets/wikitext-2-raw/wiki.test.raw

echo "==> Downloading Needle In A Haystack corpus (Paul Graham Essays)..."
mkdir -p datasets/niah
curl -sL https://raw.githubusercontent.com/gkamradt/LLMTest_NeedleInAHaystack/main/needle_in_a_haystack/PaulGrahamEssays/all_paul_graham_essays.txt \
     -o datasets/niah/paul_graham_essays.txt

echo "==> Datasets successfully downloaded."
