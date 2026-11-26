#!/usr/bin/env python3
"""
Automated SLM Inference Benchmark Pipeline
Factorial Matrix: 4 Models x 4 Weights x 3 KV Caches x 3 Contexts x 2 Runs per Configuration = 288 executions
Evaluates inference performance, energy consumption (RAPL), isolated memory footprint (RSS),
semantic perplexity (WikiText-2) and long-context retrieval (Needle In A Haystack).
"""

import os
import re
import csv
import resource
import subprocess
import multiprocessing
import time
import argparse
import itertools
from pathlib import Path


# SEARCH SPACE DEFINITIONS (FACTORIAL MATRIX)
MODEL_MAPPING = {
    "Qwen-1.5B": {
        "F16": "qwen2.5-1.5b-instruct-fp16.gguf",
        "Q8_0": "qwen2.5-1.5b-instruct-q8_0.gguf",
        "Q4_K_M": "qwen2.5-1.5b-instruct-q4_k_m.gguf",
        "Q2_K": "qwen2.5-1.5b-instruct-q2_k.gguf"
    },
    "Qwen-3B": {
        "F16": "qwen2.5-3b-instruct-f16.gguf",
        "Q8_0": "qwen2.5-3b-instruct-q8_0.gguf",
        "Q4_K_M": "qwen2.5-3b-instruct-q4_k_m.gguf",
        "Q2_K": "qwen2.5-3b-instruct-q2_k.gguf"
    },
    "Llama-1B": {
        "F16": "Llama-3.2-1b-Instruct-f16.gguf",
        "Q8_0": "Llama-3.2-1b-Instruct-q8_0.gguf",
        "Q4_K_M": "Llama-3.2-1b-Instruct-q4_k_m.gguf",
        "Q2_K": "Llama-3.2-1b-Instruct-q2_k.gguf"
    },
    "Llama-3B": {
        "F16": "Llama-3.2-3b-Instruct-f16.gguf",
        "Q8_0": "Llama-3.2-3b-Instruct-q8_0.gguf",
        "Q4_K_M": "Llama-3.2-3b-Instruct-q4_k_m.gguf",
        "Q2_K": "Llama-3.2-3b-Instruct-q2_k.gguf"
    }
}

MODEL_NAMES = list(MODEL_MAPPING.keys())
WEIGHT_QUANTS = ["F16", "Q8_0", "Q4_K_M", "Q2_K"]
KV_CACHES = ["f16", "q8_0", "q4_0"]
CONTEXT_SIZES = [512, 1024, 2048]
RUNS = [1, 2]


# CONFIGURATIONS AND STATIC PARAMETERS
MODELS_DIR = "./models/"
LLAMA_CLI_BIN = "./llama-cli"
LLAMA_PERPLEXITY_BIN = "./llama-perplexity"
WIKITEXT_DATASET_PATH = "./datasets/wikitext-2-raw/wiki.test.raw"
NIAH_DATASET_PATH = "./datasets/niah/paul_graham_essays.txt"
RAPL_PATH = "/sys/class/powercap/intel-rapl:0"
CSV_FILENAME = "benchmark_results.csv"

THREADS = 4
TOKENS_TO_GENERATE = 128
TEMPERATURE = 0.0

PROMPT_TEXT = (
    "Explain technically the difference between scalar and SIMD vector instructions "
    "in x86-64 processors, detailing the role of 256-bit registers in dense linear "
    "algebra routines."
)

CSV_HEADERS = [
    "Model", "Weights", "KV_Cache", "Context_Tokens", "Run",
    "Total_Joules_J", "Efficiency_J_token", "Max_RSS_MB", 
    "TTFT_ms", "TPS_tokens_s", 
    "Perplexity", "PPL_Error", 
    "NIAH_10%", "NIAH_50%", "NIAH_90%"
]


# RAPL & PAGE CACHE HELPER FUNCTIONS
def read_rapl_energy(rapl_dir: str = RAPL_PATH) -> int:
    energy_file = Path(rapl_dir) / "energy_uj"
    try:
        with open(energy_file, "r") as f:
            return int(f.read().strip())
    except Exception:
        return 0

def read_rapl_max_range(rapl_dir: str = RAPL_PATH) -> int:
    range_file = Path(rapl_dir) / "max_energy_range_uj"
    try:
        with open(range_file, "r") as f:
            return int(f.read().strip())
    except Exception:
        return 2**32 - 1

def compute_delta_joules(e_start: int, e_end: int, max_range: int) -> float:
    if e_start == 0 or e_end == 0:
        return 0.0
    if e_end >= e_start:
        delta_uj = e_end - e_start
    else:
        delta_uj = (max_range - e_start) + e_end
    return delta_uj / 1_000_000.0

def warmup_os_page_cache(file_path: str):
    """Pre-loads GGUF binary into Linux VFS Page Cache to eliminate cold SSD read bias."""
    chunk_size = 16 * 1024 * 1024  # 16 MB chunks
    with open(file_path, "rb") as f:
        while f.read(chunk_size):
            pass


# BENCHMARK WORKERS
def _isolated_telemetry_worker(model_path, ctx_size, cache_kv, result_queue):
    """Executes inside an isolated child process so resource.RUSAGE_CHILDREN isolates this execution."""
    try:
        max_range = read_rapl_max_range()
        cmd = [
            LLAMA_CLI_BIN, "-m", model_path,
            "--cache-type-k", cache_kv, "--cache-type-v", cache_kv,
            "-c", str(ctx_size), "-p", PROMPT_TEXT, "-n", str(TOKENS_TO_GENERATE),
            "--temp", str(TEMPERATURE), "--threads", str(THREADS),
            "-st", "--simple-io", "--no-display-prompt", "--verbose", "--perf"
        ]
        
        rapl_start = read_rapl_energy()
        t_start = time.perf_counter()
        proc = subprocess.run(
            cmd,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            start_new_session=True
        )
        t_end = time.perf_counter()
        rapl_end = read_rapl_energy()

        if proc.returncode != 0:
            raise RuntimeError(f"llama-cli failed: {proc.stderr}")

        # In this fresh child process, ru_maxrss reflects strictly this single llama-cli execution
        usage_info = resource.getrusage(resource.RUSAGE_CHILDREN)
        max_rss_mb = usage_info.ru_maxrss / 1024.0
        total_joules = compute_delta_joules(rapl_start, rapl_end, max_range)
        
        output_log = proc.stdout + "\n" + proc.stderr

        # 1. Generation Throughput (TPS)
        eval_match = re.search(
            r"(?<!prompt )eval time\s*=\s*[\d\.]+\s*ms\s*/\s*(\d+)\s*.*?\(\s*[\d\.]+\s*ms per token,\s*([\d\.]+)\s*(?:t/s|tokens per second)\)",
            output_log
        )
        banner_gen = re.search(r"Generation:\s*([\d\.]+)\s*t/s", output_log)
        
        if eval_match:
            tokens_generated = int(eval_match.group(1))
            throughput_tps = float(eval_match.group(2))
        elif banner_gen:
            tokens_generated = TOKENS_TO_GENERATE
            throughput_tps = float(banner_gen.group(1))
        else:
            tokens_generated = TOKENS_TO_GENERATE
            wall_time = t_end - t_start
            throughput_tps = tokens_generated / wall_time if wall_time > 0 else 0.0

        # 2. Time To First Token (TTFT in ms)
        ttft_match = re.search(r"prompt eval time\s*=\s*([\d\.]+)\s*ms", output_log)
        banner_prompt = re.search(r"Prompt:\s*([\d\.]+)\s*t/s", output_log)
        
        if ttft_match:
            ttft_ms = float(ttft_match.group(1))
        elif banner_prompt:
            prompt_tps = float(banner_prompt.group(1))
            ttft_ms = (65.0 / prompt_tps) * 1000.0 if prompt_tps > 0 else 0.0
        else:
            ttft_ms = 0.0

        joules_per_token = total_joules / tokens_generated if tokens_generated > 0 else 0.0

        result = {
            "total_joules": round(total_joules, 4),
            "joules_per_token": round(joules_per_token, 4),
            "max_rss_mb": round(max_rss_mb, 2),
            "ttft_ms": round(ttft_ms, 2),
            "throughput_tps": round(throughput_tps, 2)
        }
        result_queue.put((True, result))
    except Exception as err:
        result_queue.put((False, str(err)))


def run_inference_telemetry(model_path, ctx_size, cache_kv):
    q = multiprocessing.Queue()
    p = multiprocessing.Process(
        target=_isolated_telemetry_worker,
        args=(model_path, ctx_size, cache_kv, q)
    )
    p.start()
    success, payload = q.get()
    p.join()

    if not success:
        raise RuntimeError(f"Telemetry worker failed: {payload}")
    return payload


def run_perplexity_benchmark(model_path, ctx_size, cache_kv):
    # Normalized evaluation volume: ~8192 tokens across context configurations
    chunks = max(1, 8192 // ctx_size)
    cmd = [
        LLAMA_PERPLEXITY_BIN, "-m", model_path,
        "--cache-type-k", cache_kv, "--cache-type-v", cache_kv,
        "-c", str(ctx_size), "-f", WIKITEXT_DATASET_PATH,
        "--chunks", str(chunks), "--threads", str(THREADS)
    ]
    proc = subprocess.run(
        cmd,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=True
    )
    if proc.returncode != 0:
        raise RuntimeError(f"llama-perplexity failed: {proc.stderr}")

    combined_output = proc.stdout + "\n" + proc.stderr
    ppl_match = re.search(r"Final estimate:\s*PPL\s*=\s*([\d\.]+)(?:\s*\+/-\s*([\d\.]+))?", combined_output)
    if ppl_match:
        return {
            "perplexity": round(float(ppl_match.group(1)), 4),
            "perplexity_error": round(float(ppl_match.group(2)) if ppl_match.group(2) else 0.0, 4)
        }
    return {"perplexity": "FAIL", "perplexity_error": "FAIL"}


def run_niah_benchmark(model_path, ctx_size, cache_kv):
    with open(NIAH_DATASET_PATH, 'r', encoding='utf-8') as f:
        haystack_full = f.read()

    # Skip RSS metadata and slice with ~95% context saturation
    clean_haystack = haystack_full[600:]
    CHARS_BY_CTX = {512: 1740, 1024: 4150, 2048: 8700}
    chars_needed = CHARS_BY_CTX.get(ctx_size, int((ctx_size - 60) * 4.35))
    base_text = clean_haystack[:chars_needed]

    needle = "The secret security code for the research facility is 9482."
    question = "What is the secret security code for the research facility? Answer with only the code."
    
    depths = {"10%": 0.1, "50%": 0.5, "90%": 0.9}
    results = {}

    for depth_name, ratio in depths.items():
        insert_idx = int(len(base_text) * ratio)
        prompt = (
            base_text[:insert_idx]
            + f"\n\n{needle}\n\n"
            + base_text[insert_idx:]
            + f"\n\nQuestion: {question}\nAnswer:"
        )

        cmd = [
            LLAMA_CLI_BIN, "-m", model_path,
            "--cache-type-k", cache_kv, "--cache-type-v", cache_kv,
            "-c", str(ctx_size), "-p", prompt, "-n", "15",
            "--temp", "0.0", "--threads", str(THREADS),
            "-st", "--simple-io", "--no-display-prompt"
        ]
        proc = subprocess.run(
            cmd,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            start_new_session=True
        )
        if proc.returncode != 0:
            raise RuntimeError(f"Micro-NIAH failed at depth {depth_name}: {proc.stderr}")
            
        raw_out = proc.stdout + "\n" + proc.stderr
        gen_part = raw_out
        if "... (truncated)" in gen_part:
            gen_part = gen_part.split("... (truncated)")[-1]
        if "Answer:" in gen_part:
            gen_part = gen_part.split("Answer:")[-1]
        gen_part = gen_part.split("[ Prompt:")[0].split("Exiting...")[0].strip()

        results[f"NIAH_{depth_name}"] = 1.0 if "9482" in gen_part else 0.0

    return results


# PIPELINE EXECUTION AND RESUME CONTROLLER
def main():
    parser = argparse.ArgumentParser(description="Automated SLM Inference Benchmark Pipeline")
    parser.add_argument("--resume", action="store_true", help="Resume from existing CSV, skipping completed runs.")
    parser.add_argument("--retry-fails", action="store_true", help="Retry only runs marked as FAIL in the CSV.")
    args = parser.parse_args()

    completed_runs = set()
    failed_runs = set()
    valid_rows = []
    ppl_cache = {}
    niah_cache = {}

    if os.path.exists(CSV_FILENAME) and (args.resume or args.retry_fails):
        with open(CSV_FILENAME, "r") as f:
            reader = csv.DictReader(f)
            for row in reader:
                run_key = (row["Model"], row["Weights"], row["KV_Cache"], int(row["Context_Tokens"]), int(row["Run"]))
                if "FAIL" in row.values():
                    failed_runs.add(run_key)
                else:
                    completed_runs.add(run_key)
                    valid_rows.append(row)
                    cfg_key = (row["Model"], row["Weights"], row["KV_Cache"], int(row["Context_Tokens"]))
                    if row.get("Perplexity") not in ("FAIL", None, ""):
                        ppl_cache[cfg_key] = {
                            "perplexity": float(row["Perplexity"]),
                            "perplexity_error": float(row["PPL_Error"]) if row.get("PPL_Error") not in ("FAIL", "") else 0.0
                        }
                    if row.get("NIAH_10%") not in ("FAIL", None, ""):
                        niah_cache[cfg_key] = {
                            "NIAH_10%": float(row["NIAH_10%"]),
                            "NIAH_50%": float(row["NIAH_50%"]),
                            "NIAH_90%": float(row["NIAH_90%"])
                        }
        # Clean out failed rows when retrying so the CSV does not accumulate duplicate keys
        if args.retry_fails:
            failed_runs -= completed_runs
            with open(CSV_FILENAME, "w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=CSV_HEADERS)
                writer.writeheader()
                writer.writerows(valid_rows)
    else:
        with open(CSV_FILENAME, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(CSV_HEADERS)

    all_combinations = list(itertools.product(MODEL_NAMES, WEIGHT_QUANTS, KV_CACHES, CONTEXT_SIZES, RUNS))
    total_runs = len(all_combinations)
    current_cached_model = None

    print(f"Starting Factorial Matrix: {total_runs} scheduled runs.")

    for idx, (model, weight, kv, ctx, run_id) in enumerate(all_combinations, 1):
        run_key = (model, weight, kv, ctx, run_id)
        config_key = (model, weight, kv, ctx)

        if args.retry_fails and run_key not in failed_runs:
            continue
        if (args.resume or args.retry_fails) and run_key in completed_runs:
            print(f"[{idx}/{total_runs}] SKIPPING: {model} | {weight} | {kv} | ctx:{ctx} | run:{run_id} (Completed)")
            continue

        filename = MODEL_MAPPING[model][weight]
        model_path = os.path.join(MODELS_DIR, filename)

        print(f"\n[{idx}/{total_runs}] RUNNING: {model} | {weight} | KV: {kv} | Context: {ctx} | Run: {run_id}")
        
        row_data = {
            "Model": model, "Weights": weight, "KV_Cache": kv, 
            "Context_Tokens": ctx, "Run": run_id,
            "Total_Joules_J": "FAIL", "Efficiency_J_token": "FAIL", "Max_RSS_MB": "FAIL",
            "TTFT_ms": "FAIL", "TPS_tokens_s": "FAIL", 
            "Perplexity": "FAIL", "PPL_Error": "FAIL", 
            "NIAH_10%": "FAIL", "NIAH_50%": "FAIL", "NIAH_90%": "FAIL"
        }

        try:
            if not os.path.exists(model_path):
                raise FileNotFoundError(f"Missing model binary: {filename}")

            # Pre-warm Linux VFS Page Cache whenever switching GGUF files to eliminate cold SSD read bias
            if current_cached_model != model_path:
                print(f"   -> [0/4] Pre-warming OS Page Cache in RAM for {filename}...")
                warmup_os_page_cache(model_path)
                current_cached_model = model_path

            # 40s SoC thermal stabilization before telemetry
            print("   -> [1/4] Thermal cooldown and SoC stabilization (40s)...")
            time.sleep(40)

            # 1. Telemetry and Inference (Isolated child process for accurate Max_RSS_MB)
            print("   -> [2/4] Running inference and RAPL telemetry...")
            res_tel = run_inference_telemetry(model_path, ctx, kv)
            row_data.update({
                "Total_Joules_J": res_tel["total_joules"],
                "Efficiency_J_token": res_tel["joules_per_token"],
                "Max_RSS_MB": res_tel["max_rss_mb"],
                "TTFT_ms": res_tel["ttft_ms"],
                "TPS_tokens_s": res_tel["throughput_tps"]
            })

            ran_heavy_quality_suite = False

            # 2. Perplexity Evaluation (deterministic reuse on Run 2)
            if config_key in ppl_cache:
                print("   -> [3/4] Perplexity: reusing deterministic result from Run 1.")
                res_ppl = ppl_cache[config_key]
            else:
                chunks = max(1, 8192 // ctx)
                print(f"   -> [3/4] Evaluating WikiText-2 perplexity ({chunks} chunks / ~8192 tokens)...")
                res_ppl = run_perplexity_benchmark(model_path, ctx, kv)
                if res_ppl.get("perplexity") != "FAIL":
                    ppl_cache[config_key] = res_ppl
                ran_heavy_quality_suite = True

            row_data.update({
                "Perplexity": res_ppl["perplexity"],
                "PPL_Error": res_ppl["perplexity_error"]
            })

            # 3. Micro-NIAH (deterministic reuse on Run 2 via temp=0.0)
            if config_key in niah_cache:
                print("   -> [4/4] Micro-NIAH: reusing deterministic result from Run 1.")
                res_niah = niah_cache[config_key]
            else:
                print("   -> [4/4] Executing Micro-NIAH (10%, 50%, 90%)...")
                res_niah = run_niah_benchmark(model_path, ctx, kv)
                if "FAIL" not in res_niah.values():
                    niah_cache[config_key] = res_niah
                ran_heavy_quality_suite = True

            row_data.update({
                "NIAH_10%": res_niah["NIAH_10%"],
                "NIAH_50%": res_niah["NIAH_50%"],
                "NIAH_90%": res_niah["NIAH_90%"]
            })

            print("-> Success: Row written to CSV.")

            # Extra 40s thermal dissipation after Run 1's heavy PPL + NIAH suite
            # so Run 2 starts at the exact same baseline temperature as Run 1
            if ran_heavy_quality_suite:
                print("   -> [Post-Stress] Extra thermal dissipation after PPL+NIAH (40s)...")
                time.sleep(40)

        except Exception as e:
            print(f"-> FAILURE CAUGHT: {e}")
        
        with open(CSV_FILENAME, "a", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=CSV_HEADERS)
            writer.writerow(row_data)

    print("\nBenchmark Matrix Completed.")

if __name__ == "__main__":
    main()
