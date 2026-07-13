"""
Efficiency benchmarking for LoRAuter.

Measures the two costs a reviewer would ask for that aren't covered by the
Successive Halving compute-budget curves (Section 4.5 / Appendix C.7), which
only count *number of adapter-sample evaluations* rather than wall-clock time:

  1. Offline cost (one-time, amortized across all future queries):
       - task representation construction (embedding a validation subset per task)
       - adapter <-> task pairing, converted from the existing Uniform vs.
         Successive Halving compute-budget curves into GPU-hours using a
         measured per-evaluation generation latency.

  2. Online overhead (paid per incoming query at serving time):
       - query embedding (sentence encoder)
       - generation latency for a single active adapter (baseline) vs.
         LoRAuter's output-space fusion over the top-k of a pool of N active
         adapters, swept over N.

The pool-size sweep exists because of how fusion is implemented
(peft/src/peft/tuners/lora/layer.py, `merging_type == "fusion"`): every
*active* adapter's A/B matrices are stacked and weighted before the top-k
mask is applied, so the per-token cost of composition scales with the size
of the loaded pool N, not just k. This matters directly for the paper's
1500+ adapter "in the wild" setting. To probe pool sizes larger than the 48
curated adapters, we cycle through the configured adapters, loading the same
underlying weights under distinct adapter names: this reproduces the real
matrix shapes and dispatch cost of stacking N adapters without requiring N
distinct real adapters on disk.

This script requires a GPU with the base Llama-2 model and adapters
available (same requirements as lorauter_eval.py) and is not runnable on a
laptop; it is meant to be executed on the same cluster used for the main
experiments.

Usage:
    python adapter_evaluation/efficiency_benchmark.py online_overhead \
        --model_size 7b --pool_sizes "(48,100,500,1500)" \
        --out_path results/efficiency_online_7b.json

    python adapter_evaluation/efficiency_benchmark.py offline_cost \
        --model_size 7b --sh_costs_csv notebooks/sh_results_7b.csv \
        --out_path results/efficiency_offline_7b.json

    python adapter_evaluation/efficiency_benchmark.py summarize \
        --online_path results/efficiency_online_7b.json \
        --offline_path results/efficiency_offline_7b.json
"""

import csv
import json
import os
import sys
import time

import numpy as np
import torch
from tqdm import tqdm

project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, project_root)

from lorauter_eval import (  # noqa: E402
    device,
    load_base_model,
    load_peft_model,
    prompter,
)
from utils.instructor_retrieval import get_embeddings, initialize_index  # noqa: E402


def _sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def _timed(fn, *args, warmup=1, repeats=5, **kwargs):
    """Runs fn `warmup` times (discarded, absorbs kernel/cache warm-up cost),
    then `repeats` times, returning the per-call latencies in milliseconds."""
    for _ in range(warmup):
        fn(*args, **kwargs)
    _sync()
    latencies = []
    for _ in range(repeats):
        start = time.perf_counter()
        fn(*args, **kwargs)
        _sync()
        latencies.append((time.perf_counter() - start) * 1000.0)
    return latencies


def build_pool(config, model_size, pool_size):
    """Returns `pool_size` HF repo ids, cycling through the configured tasks
    so every slot has the correct LoRA shape for the target model, even when
    `pool_size` exceeds the number of distinct adapters we have on hand."""
    repo_ids = [f"Styxxxx/llama2_{model_size}_lora-{c['model_name']}" for c in config]
    return [repo_ids[i % len(repo_ids)] for i in range(pool_size)]


def make_lora_mapping(batch_size, pool_size, k, dtype=torch.bfloat16):
    """Random top-k sparse simplex weights per row, standing in for the
    scorer's softmax output (Section 3.3): zero outside the top-k, summing to
    one within it. Used only to exercise the real fusion einsum shapes."""
    mapping = torch.zeros(batch_size, pool_size, dtype=dtype)
    for b in range(batch_size):
        idx = torch.randperm(pool_size)[:k]
        w = torch.softmax(torch.rand(k), dim=0)
        mapping[b, idx] = w.to(dtype)
    return mapping.to(device)


def online_overhead(
    config_path="config/config2.json",
    model_size="7b",
    pool_sizes=(48, 100, 500, 1500),
    k=3,
    batch_size=1,
    prompt="Summarize this article and translate it into French.",
    max_new_tokens=50,
    repeats=5,
    warmup=2,
    out_path=None,
):
    """Measures per-query online overhead and its scaling with adapter pool size N."""
    with open(config_path) as f:
        config = json.load(f)

    model_path = f"meta-llama/Llama-2-{model_size}-hf"
    base_model, tokenizer = load_base_model(model_path)
    base_model.eval()

    # --- Query embedding + retrieval timing (independent of adapter pool) ---
    initialize_index(config, model_size=model_size)
    embed_latencies = _timed(
        get_embeddings,
        [["Represent the sentence for similar task retrieval: ", prompt]],
        warmup=warmup,
        repeats=repeats,
    )

    inputs = tokenizer(
        [prompter.generate_prompt(prompt, "", "")] * batch_size,
        return_tensors="pt",
        padding=True,
        max_length=512,
    ).to(device)

    results = {"embedding_ms": float(np.mean(embed_latencies)), "pool_sizes": {}}

    max_pool = max(pool_sizes)
    repo_ids = build_pool(config, model_size, max_pool)
    print(
        f"[info] loading {max_pool} adapter slots onto base model (one-time setup)..."
    )
    # load_peft_model names adapters "adapter0", "adapter1", ... in order, loads
    # base_model to device, and activates all of them; we restrict active
    # adapters per pool_size below.
    peft_model = load_peft_model(repo_ids, base_model)
    lora_names = [f"adapter{i}" for i in range(len(repo_ids))]

    with torch.no_grad():
        # Single-adapter baseline: only adapter0 active, no merging_type, i.e.
        # the plain forward path taken by any ordinary (non-routed) PEFT model.
        peft_model.set_adapter([lora_names[0]])
        baseline_latencies = _timed(
            peft_model.generate,
            input_ids=inputs["input_ids"],
            max_new_tokens=max_new_tokens,
            temperature=0.001,
            warmup=warmup,
            repeats=repeats,
        )
        results["baseline_single_adapter_ms"] = float(np.mean(baseline_latencies))

        for pool_size in sorted(pool_sizes):
            active = lora_names[:pool_size]
            peft_model.set_adapter(active)
            mapping = make_lora_mapping(batch_size, pool_size, k)

            fusion_latencies = _timed(
                peft_model.generate,
                input_ids=inputs["input_ids"],
                max_new_tokens=max_new_tokens,
                temperature=0.001,
                merging_type="fusion",
                lora_mapping=mapping,
                warmup=warmup,
                repeats=repeats,
            )
            mean_fusion = float(np.mean(fusion_latencies))
            overhead_pct = 100.0 * (
                mean_fusion / results["baseline_single_adapter_ms"] - 1.0
            )
            results["pool_sizes"][pool_size] = {
                "fusion_generate_ms": mean_fusion,
                "overhead_vs_single_adapter_ms": mean_fusion
                - results["baseline_single_adapter_ms"],
                "overhead_vs_single_adapter_pct": overhead_pct,
            }
            print(
                f"[info] pool_size={pool_size}: fusion={mean_fusion:.1f} ms (+{overhead_pct:.1f}% vs single adapter)"
            )

    if out_path:
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        with open(out_path, "w") as f:
            json.dump(results, f, indent=2)
        print(f"[info] saved online overhead results to {out_path}")

    return results


def offline_cost(
    model_size="7b",
    config_path="config/config2.json",
    sh_costs_csv=None,
    max_new_tokens=50,
    repeats=10,
    warmup=2,
    out_path=None,
):
    """Measures wall-clock cost of the offline preprocessing stage: task
    representation construction, and adapter <-> task pairing (converting the
    existing Uniform vs. Successive Halving compute-budget curves from
    notebooks/sucessive_halving.ipynb into GPU-hours)."""
    with open(config_path) as f:
        config = json.load(f)

    model_path = f"meta-llama/Llama-2-{model_size}-hf"
    base_model, tokenizer = load_base_model(model_path)
    base_model.eval()

    # --- Task representation construction: embed m validation queries per task ---
    m = min(5, len(config[0]["sample"]))
    per_task_latencies = []
    for task in tqdm(config, desc="Embedding task validation subsets"):
        samples = [
            ["Represent the sentence for similar task retrieval: ", s["inputs"]]
            for s in task["sample"][:m]
        ]
        latencies = _timed(get_embeddings, samples, warmup=0, repeats=repeats)
        per_task_latencies.append(float(np.mean(latencies)))
    task_repr_total_s = sum(per_task_latencies) / 1000.0

    # --- Per-adapter-sample evaluation latency (single generation call, as used
    #     by both Uniform Selection and Successive Halving during task-to-adapter pairing) ---
    repo_id = f"Styxxxx/llama2_{model_size}_lora-{config[0]['model_name']}"
    peft_model = load_peft_model([repo_id], base_model)

    sample_prompt = prompter.generate_prompt(config[0]["sample"][0]["inputs"], "", "")
    inputs = tokenizer(
        [sample_prompt], return_tensors="pt", padding=True, max_length=512
    ).to(device)

    with torch.no_grad():
        eval_latencies = _timed(
            peft_model.generate,
            input_ids=inputs["input_ids"],
            max_new_tokens=max_new_tokens,
            temperature=0.001,
            warmup=warmup,
            repeats=repeats,
        )
    per_eval_s = float(np.mean(eval_latencies)) / 1000.0

    results = {
        "num_tasks": len(config),
        "task_representation_construction_s": task_repr_total_s,
        "per_adapter_eval_latency_s": per_eval_s,
    }

    if sh_costs_csv and os.path.exists(sh_costs_csv):
        with open(sh_costs_csv) as f:
            rows = list(csv.DictReader(f))
        sh_budgets = [float(r["sh_budget"]) for r in rows if r["sh_budget"]]
        naive_budgets = [float(r["naive_budget"]) for r in rows if r["naive_budget"]]
        results["adapter_pairing"] = {
            "successive_halving_gpu_hours": [
                b * per_eval_s / 3600.0 for b in sh_budgets
            ],
            "uniform_selection_gpu_hours": [
                b * per_eval_s / 3600.0 for b in naive_budgets
            ],
        }
    else:
        print(
            f"[warning] sh_costs_csv not found at {sh_costs_csv!r}; skipping adapter pairing GPU-hours "
            f"(run notebooks/sucessive_halving.ipynb first to produce it, or pass an existing sh_results_*.csv)"
        )

    if out_path:
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        with open(out_path, "w") as f:
            json.dump(results, f, indent=2)
        print(f"[info] saved offline cost results to {out_path}")

    return results


def summarize(online_path, offline_path):
    """Prints a compact efficiency table combining online_overhead() and offline_cost() outputs."""
    with open(online_path) as f:
        online = json.load(f)
    with open(offline_path) as f:
        offline = json.load(f)

    print("=== Offline cost ===")
    print(
        f"Task representation construction ({offline['num_tasks']} tasks): "
        f"{offline['task_representation_construction_s']:.2f} s (one-time)"
    )
    print(
        f"Per-adapter-sample evaluation latency: {offline['per_adapter_eval_latency_s'] * 1000:.1f} ms"
    )
    if "adapter_pairing" in offline:
        sh = offline["adapter_pairing"]["successive_halving_gpu_hours"][-1]
        uni = offline["adapter_pairing"]["uniform_selection_gpu_hours"][-1]
        print(
            f"Adapter pairing @ full budget: Successive Halving={sh:.3f} GPU-h, "
            f"Uniform Selection={uni:.3f} GPU-h ({(1 - sh / uni) * 100:.0f}% reduction)"
        )

    print("\n=== Online overhead (per query) ===")
    print(f"Query embedding: {online['embedding_ms']:.2f} ms")
    print(
        f"Single-adapter generation baseline: {online['baseline_single_adapter_ms']:.1f} ms"
    )
    for pool_size, stats in sorted(
        online["pool_sizes"].items(), key=lambda kv: int(kv[0])
    ):
        print(
            f"  pool_size={pool_size}: fusion={stats['fusion_generate_ms']:.1f} ms "
            f"(+{stats['overhead_vs_single_adapter_pct']:.1f}% vs single adapter)"
        )


if __name__ == "__main__":
    import fire

    fire.Fire(
        {
            "online_overhead": online_overhead,
            "offline_cost": offline_cost,
            "summarize": summarize,
        }
    )
