# SLM Quantization Energy Evaluation (`slm-quant-energy-eval`)

Empirical benchmarking framework for evaluating the joint quantization of model weights and KV Cache in Small Language Models (SLMs) on commodity edge/CPU hardware (x86-64).

This repository evaluates:
1. **Energy Efficiency:** Real-time CPU package energy telemetry via Intel RAPL (`/sys/class/powercap/intel-rapl`).
2. **Memory Footprint:** Peak resident set size via `getrusage` (`ru_maxrss`).
3. **Inference Latency & Throughput:** Time To First Token (TTFT) and token generation throughput (tokens/s).
4. **Semantic Degradation:** Perplexity evaluation over the WikiText-2 benchmark.
5. **Context Retrieval Degradation:** Micro Needle-In-A-Haystack (NIAH) across context depths (10%, 50%, 90%).

---

## Experimental Factorial Design

The pipeline executes a full factorial grid:
* **Models:** Qwen 2.5 (1.5B, 3B), Llama 3.2 (1B, 3B)
* **Weight Quantization:** `F16`, `Q8_0`, `Q4_K_M`, `Q2_K`
* **KV Cache Quantization:** `f16`, `q8_0`, `q4_0`
* **Context Windows:** `512`, `1024`, `2048` tokens
* **Repetitions:** 2 runs per configuration (288 total executions)

---

## Energy Telemetry & Baseline Compensation

Energy consumption is collected directly from the Linux Power Capping Framework (`/sys/class/powercap/intel-rapl:0/energy_uj`), sampling the CPU Package (Domain 0) energy counters before and after each inference run.

### Telemetry Scope and Idle Power Consideration
* **Package-Level Metering:** Intel RAPL provides architectural, socket-wide energy accounting. It measures aggregate energy across all active CPU cores, the uncore subsystem, and cache hierarchies, rather than isolating energy dissipation at the individual process (PID) level.
* **Gross vs. Net Energy:** Values reported in `Total_Joules_J` represent **gross package energy** consumed across the execution wall time ($\Delta t$). This includes both the dynamic workload of `llama-cli` and background system idle power.
* **Idle Compensation Protocol:** For strict academic evaluation of dynamic inference overhead, measure quiescent system power ($P_{\text{idle}}$ in Watts) prior to running the benchmark and subtract the baseline:

$$E_{\text{dynamic}} = E_{\text{measured}} - (P_{\text{idle}} \times \Delta t_{\text{wall\_time}})$$

Where:
* $E_{\text{measured}}$ is the energy delta reported by RAPL.
* $P_{\text{idle}}$ is the mean package power measured during an idle baseline state.
* $\Delta t_{\text{wall\_time}}$ is the total execution time of the inference subprocess.

---

## Repository Structure

```text
.
├── benchmark_pipeline.py    # Main automated benchmark suite (288 configurations)
├── requirements.txt         # Python dependencies
├── scripts/
│   ├── build_llamacpp.sh    # Compiles llama.cpp binaries with AVX2 support
│   └── download_datasets.sh # Fetches WikiText-2 and Paul Graham Essays
├── datasets/
│   ├── wikitext-2-raw/      # Dataset for perplexity evaluation
│   └── niah/                # Haystack corpus for retrieval evaluation
└── models/                  # Directory for local GGUF model files
```

---

## Prerequisites

### 1. Linux Kernel RAPL Interface Permissions
To enable unprivileged reading of hardware energy counters:
```bash
sudo chmod -R a+r /sys/class/powercap/intel-rapl
```

### 2. Build Dependencies
Ensure CMake, a C++17 compiler, and required packages are installed:
```bash
sudo apt update && sudo apt install -y build-essential cmake git curl python3 python3-pip
pip install -r requirements.txt
```

### 3. Compile llama.cpp
Compile `llama-cli` and `llama-perplexity` with AVX2 vector optimizations:
```bash
./scripts/build_llamacpp.sh
```

### 4. Fetch Datasets
Download the evaluation corpora into `./datasets/`:
```bash
./scripts/download_datasets.sh
```

---

## Model Acquisition

Model weights are expected in GGUF format inside the `./models/` directory.

### Downloading the Default Experimental Set
You can use the Hugging Face CLI (`hf download`) to fetch the models.
The Qwen 2.5 checkpoints were retrieved directly from Alibaba Cloud's official Hugging Face repository in GGUF format. Though, because Meta does not distribute official GGUF artifacts for Llama 3.2, I converted the official Safetensors weights directly using llama.cpp tools (convert_hf_to_gguf.py and llama-quantize) to ensure strict methodological rigor. Alternatively, users may rely on community-converted GGUF weights available on the Hugging Face Hub (e.g., bartowski/Llama-3.2-*).

---

## How to Test Other Models or Custom Search Spaces

The benchmark parameters and candidate models are defined declaratively in `benchmark_pipeline.py`. To evaluate different architectures or custom quantization levels, adjust the mapping dictionary and matrix arrays:

```python
# 1. Register your model family and local filenames (inside ./models/)
MODEL_MAPPING = {
    "My-Custom-Model": {
        "F16": "custom-model-f16.gguf",
        "Q8_0": "custom-model-q8_0.gguf",
        "Q4_K_M": "custom-model-q4_k_m.gguf",
        "Q2_K": "custom-model-q2_k.gguf"
    }
}

# 2. Select which models and search dimensions to test
MODEL_NAMES = list(MODEL_MAPPING.keys())
WEIGHT_QUANTS = ["F16", "Q8_0", "Q4_K_M", "Q2_K"]
KV_CACHES = ["f16", "q8_0", "q4_0"]        # Passed to --cache-type-k and --cache-type-v
CONTEXT_SIZES = [512, 1024, 2048]          # Context windows
RUNS = [1, 2]                              # Repetitions per combination
```

---

## Running the Benchmark

Run the full factorial evaluation suite:
```bash
python3 benchmark_pipeline.py
```

### Fault Tolerance & Session Resuming
* **Resume interrupted session:** Skips configurations that are already successfully saved in the CSV:
  ```bash
  python3 benchmark_pipeline.py --resume
  ```
* **Retry failures:** Re-runs only combinations that ended with `FAIL` in the CSV:
  ```bash
  python3 benchmark_pipeline.py --retry-fails
  ```

All telemetry data and evaluation metrics are written incrementally to `benchmark_results.csv`.

---

## Benchmark Datasets & Raw Results

> **Note on Experimental Data:** The raw output file (`benchmark_results_reference.csv`) will be committed to this repository once all experimental iterations and thermal stabilization runs are completed. This will provide the full artifact evaluation dataset for validation and independent reproduction.
