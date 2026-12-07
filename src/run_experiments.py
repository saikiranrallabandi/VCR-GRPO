"""
Experiment Runner for VCR-GRPO
==============================
Runs all experiments needed to reproduce paper results and saves
results with seeds for reproducibility.

Usage:
    python src/run_experiments.py --experiment all --output-dir results/
    python src/run_experiments.py --experiment collapse_analysis
    python src/run_experiments.py --experiment operator_ablation
    python src/run_experiments.py --experiment gradient_analysis
    python src/run_experiments.py --experiment per_tool
    python src/run_experiments.py --experiment sensitivity
"""

import json
import os
import sys
import time
import argparse
import random
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

import torch
import numpy as np


def set_seed(seed: int):
    """Set all random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def save_results(results: dict, output_dir: str, name: str):
    """Save experiment results with metadata."""
    os.makedirs(output_dir, exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"{name}_{timestamp}.json"
    filepath = os.path.join(output_dir, filename)

    # Add metadata
    results["_metadata"] = {
        "timestamp": timestamp,
        "experiment": name,
        "torch_version": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "N/A",
    }

    with open(filepath, 'w') as f:
        json.dump(results, f, indent=2, default=str)

    print(f"\nResults saved to: {filepath}")
    return filepath


def run_collapse_analysis(
    eval_data: list,
    model,
    tokenizer,
    reward_fn,
    group_size: int = 4,
    seeds: list = None,
    output_dir: str = "results",
) -> dict:
    """
    Experiment 1: Measure collapse rates across seeds.
    Produces data for Table VI in the paper.
    """
    seeds = seeds or [42, 123, 456]
    all_results = []

    for seed in seeds:
        set_seed(seed)
        print(f"\n--- Collapse Analysis (seed={seed}) ---")

        total_groups = 0
        collapsed_groups = 0
        positive_collapse = 0  # all correct
        negative_collapse = 0  # all incorrect

        for sample in eval_data:
            prompt = sample.get("instruction", "") + " " + sample.get("input", "")
            reference = sample.get("output", "")

            # Generate group
            inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=256)
            if torch.cuda.is_available():
                inputs = {k: v.cuda() for k, v in inputs.items()}

            rewards = []
            for _ in range(group_size):
                with torch.no_grad():
                    outputs = model.generate(
                        **inputs,
                        max_new_tokens=128,
                        do_sample=True,
                        temperature=0.8,
                        pad_token_id=tokenizer.pad_token_id,
                    )
                generated = tokenizer.decode(
                    outputs[0][inputs["input_ids"].shape[1]:],
                    skip_special_tokens=True,
                )
                reward = reward_fn(generated, reference)
                rewards.append(reward)

            total_groups += 1
            reward_tensor = torch.tensor(rewards)

            if reward_tensor.std().item() < 0.01:
                collapsed_groups += 1
                if reward_tensor.mean().item() > 0.5:
                    positive_collapse += 1
                else:
                    negative_collapse += 1

        seed_result = {
            "seed": seed,
            "total_groups": total_groups,
            "collapsed_groups": collapsed_groups,
            "collapse_rate": collapsed_groups / max(total_groups, 1) * 100,
            "positive_collapse": positive_collapse,
            "negative_collapse": negative_collapse,
        }
        all_results.append(seed_result)
        print(f"  Collapse rate: {seed_result['collapse_rate']:.1f}%")
        print(f"  Positive: {positive_collapse}, Negative: {negative_collapse}")

    # Aggregate across seeds
    collapse_rates = [r["collapse_rate"] for r in all_results]
    summary = {
        "experiment": "collapse_analysis",
        "group_size": group_size,
        "seeds": seeds,
        "per_seed": all_results,
        "mean_collapse_rate": np.mean(collapse_rates),
        "std_collapse_rate": np.std(collapse_rates),
        "ci_95": 1.96 * np.std(collapse_rates) / np.sqrt(len(seeds)),
    }

    save_results(summary, output_dir, "collapse_analysis")
    return summary


def run_operator_ablation(
    eval_data: list,
    model,
    tokenizer,
    reward_fn,
    group_size: int = 4,
    output_dir: str = "results",
) -> dict:
    """
    Experiment 2: Ablation of individual operators.
    Produces data for Table VIII in the paper.
    """
    # Add parent dir to path for imports
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from vcr_grpo import VCRGRPO

    configs = {
        "SRR only": {"use_srr": True, "use_vgp": False, "use_pse": False},
        "VGP only": {"use_srr": False, "use_vgp": True, "use_pse": False},
        "PSE only": {"use_srr": False, "use_vgp": False, "use_pse": True},
        "VCR-GRPO (all)": {"use_srr": True, "use_vgp": True, "use_pse": True},
    }

    results = {}

    for config_name, config in configs.items():
        print(f"\n--- Ablation: {config_name} ---")

        vcr = VCRGRPO(collapse_threshold=0.01, **config)

        for sample in eval_data:
            reference = sample.get("output", "")

            # Generate group
            prompt = sample.get("instruction", "") + " " + sample.get("input", "")
            inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=256)
            if torch.cuda.is_available():
                inputs = {k: v.cuda() for k, v in inputs.items()}

            responses = []
            rewards = []
            for _ in range(group_size):
                with torch.no_grad():
                    outputs = model.generate(
                        **inputs,
                        max_new_tokens=128,
                        do_sample=True,
                        temperature=0.8,
                        pad_token_id=tokenizer.pad_token_id,
                    )
                generated = tokenizer.decode(
                    outputs[0][inputs["input_ids"].shape[1]:],
                    skip_special_tokens=True,
                )
                responses.append(generated)
                rewards.append(reward_fn(generated, reference))

            reward_tensor = torch.tensor(rewards)
            vcr.compute_advantages(responses, reference, reward_tensor, reward_fn)

        stats = vcr.stats.summary()
        results[config_name] = {
            **stats,
            "config": config,
        }
        print(f"  Recovery rate: {stats['recovery_rate']}")

    summary = {
        "experiment": "operator_ablation",
        "group_size": group_size,
        "results": results,
    }

    save_results(summary, output_dir, "operator_ablation")
    return summary


def run_all_experiments(
    model_path: str,
    eval_data_path: str = "data/toolbench_eval.json",
    output_dir: str = "results",
    seeds: list = None,
):
    """Run all experiments sequentially."""
    from transformers import AutoTokenizer, AutoModelForCausalLM
    from peft import PeftModel

    seeds = seeds or [42, 123, 456]

    print("=" * 60)
    print("VCR-GRPO Full Experiment Suite")
    print("=" * 60)

    # Load model
    print("\nLoading model...")
    tokenizer = AutoTokenizer.from_pretrained("facebook/opt-350m")
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    base_model = AutoModelForCausalLM.from_pretrained(
        "facebook/opt-350m",
        torch_dtype=torch.float16,
        device_map="auto",
    )

    if model_path and os.path.exists(model_path):
        model = PeftModel.from_pretrained(base_model, model_path)
    else:
        model = base_model
    model.eval()

    # Load eval data
    print("Loading evaluation data...")
    with open(eval_data_path, 'r') as f:
        eval_data = json.load(f)
    print(f"  {len(eval_data)} samples")

    # Reward function
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from vcr_grpo import compute_tool_calling_reward

    # Run experiments
    print("\n[1/4] Collapse Analysis...")
    run_collapse_analysis(eval_data, model, tokenizer, compute_tool_calling_reward,
                          seeds=seeds, output_dir=output_dir)

    print("\n[2/4] Operator Ablation...")
    run_operator_ablation(eval_data, model, tokenizer, compute_tool_calling_reward,
                          output_dir=output_dir)

    print("\n[3/4] Per-Tool Evaluation...")
    from per_tool_eval import evaluate_per_tool, save_per_tool_results
    from vcr_grpo import VCRGRPO
    vcr = VCRGRPO()
    per_tool = evaluate_per_tool(eval_data, model, tokenizer, vcr,
                                 compute_tool_calling_reward)
    save_per_tool_results(per_tool, os.path.join(output_dir, "per_tool_results.json"))

    print("\n[4/4] Sensitivity Analysis...")
    from sensitivity_analysis import run_full_sensitivity
    run_full_sensitivity(eval_data, model, tokenizer, compute_tool_calling_reward,
                         output_dir=os.path.join(output_dir, "sensitivity"))

    print("\n" + "=" * 60)
    print("All experiments complete!")
    print(f"Results saved to: {output_dir}/")
    print("=" * 60)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="VCR-GRPO Experiment Runner")
    parser.add_argument("--experiment", type=str, default="all",
                        choices=["all", "collapse_analysis", "operator_ablation",
                                 "gradient_analysis", "per_tool", "sensitivity"],
                        help="Which experiment to run")
    parser.add_argument("--model-path", type=str, default=None,
                        help="Path to trained model (LoRA adapter)")
    parser.add_argument("--eval-data", type=str, default="data/toolbench_eval.json",
                        help="Path to evaluation data")
    parser.add_argument("--output-dir", type=str, default="results",
                        help="Output directory for results")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 123, 456],
                        help="Random seeds for reproducibility")

    args = parser.parse_args()

    if args.experiment == "all":
        run_all_experiments(
            model_path=args.model_path,
            eval_data_path=args.eval_data,
            output_dir=args.output_dir,
            seeds=args.seeds,
        )
    else:
        print(f"Running individual experiment: {args.experiment}")
        print("Use --experiment all for the full suite, or import functions directly.")
