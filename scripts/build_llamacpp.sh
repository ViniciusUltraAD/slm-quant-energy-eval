#!/usr/bin/env bash
set -euo pipefail

echo "==> Cloning and building llama.cpp with AVX2..."
if [ ! -d "llama.cpp" ]; then
    git clone https://github.com/ggerganov/llama.cpp
fi

cmake -B llama.cpp/build -S llama.cpp -DGGML_AVX2=ON
cmake --build llama.cpp/build --config Release -j"$(nproc)" --target llama-cli llama-perplexity llama-gguf-split

echo "==> Copying binaries to repository root..."
cp llama.cpp/build/bin/llama-cli .
cp llama.cpp/build/bin/llama-perplexity .

echo "==> Binaries ready: ./llama-cli, ./llama-perplexity"
