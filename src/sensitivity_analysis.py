"""
Sensitivity analysis sweeps for VCR-GRPO.
==========================================
Generates data for reviewer questions about:
1. Collapse threshold tau: how detection / recovery rates change.
2. Operator weight allocation: effect of reweighting SRR, VGP, PSE.

Results are saved as JSON and printed as formatted tables.

Usage:
    python sensitivity_analysis.py \
        --eval_data data/toolbench_eval.json \
        --model_path checkpoints/opt350m-grpo \
        --output_dir results/sensitivity
"""

import argparse
import json
import os
from typing import Callable, Dict, List, Optional, Tuple

import torch

from vcr_grpo import VCRGRPO, compute_tool_calling_reward


# ── helpers ───────────────────────────────────────────────────────────


def _run_eval(
    vcr: VCRGRPO,
    eval_data: List[dict],
    model,
    tokenizer,
    reward_fn: Callable,
    group_size: int = 8,
) -> Dict:
    """Run eval_data through a VCRGRPO instance and return aggregate metrics."""
    vcr.reset_stats()

    for sample in eval_data:
        prompt = sample["prompt"]
        reference = sample["reference"]

        # Generate group of responses
        inputs = tokenizer(prompt, return_tensors="pt", padding=True,
                           truncation=True)
        input_ids = inputs["input_ids"].to(model.device)

        responses = []
        for _ in range(group_size):
            with torch.no_grad():
                out = model.generate(
                    input_ids,
                    max_new_tokens=128,
                    do_sample=True,
                    temperature=0.7,
                    top_p=0.9,
                )
            response_text = tokenizer.decode(out[0][input_ids.shape[1]:],
                                             skip_special_tokens=True)
            responses.append(response_text)

        # Compute original rewards
        original_rewards = torch.tensor(
            [reward_fn(r, reference) for r in responses]
        )

        # Run VCR-GRPO advantage computation
        vcr.compute_advantages(responses, reference, original_rewards,
                               reward_fn)

    stats = vcr.stats
    return {
        "total_groups": stats.total_groups,
        "collapsed_groups": stats.collapsed_groups,
        "recovered_groups": stats.recovered_groups,
        "collapse_rate": stats.collapse_rate,
        "recovery_rate": stats.recovery_rate,
        "avg_reward_improvement": stats.avg_reward_improvement,
        "srr_repairs": stats.srr_repairs,
        "vgp_patches": stats.vgp_patches,
        "pse_extractions": stats.pse_extractions,
    }


def _print_table(title: str, headers: List[str], rows: List[list]):
    """Print a simple formatted ASCII table."""
    col_widths = [len(h) for h in headers]
    for row in rows:
        for i, cell in enumerate(row):
            col_widths[i] = max(col_widths[i], len(str(cell)))

    sep = "+-" + "-+-".join("-" * w for w in col_widths) + "-+"
    header_line = "| " + " | ".join(
        h.ljust(w) for h, w in zip(headers, col_widths)
    ) + " |"

    print()
    print(title)
    print(sep)
    print(header_line)
    print(sep)
    for row in rows:
        line = "| " + " | ".join(
            str(c).ljust(w) for c, w in zip(row, col_widths)
        ) + " |"
        print(line)
    print(sep)
    print()


# ── sweeps ────────────────────────────────────────────────────────────


def run_threshold_sweep(
    eval_data: List[dict],
    model,
    tokenizer,
    reward_fn: Callable,
    thresholds: Optional[List[float]] = None,
) -> List[Dict]:
    """Sweep collapse threshold tau and report metrics for each.

    Args:
        eval_data:   List of {"prompt": ..., "reference": ...} dicts.
        model:       HuggingFace model used for generation.
        tokenizer:   Corresponding tokenizer.
        reward_fn:   reward_fn(generated, reference) -> float.
        thresholds:  List of tau values to test.

    Returns:
        List of result dicts, one per threshold.
    """
    if thresholds is None:
        thresholds = [0.001, 0.005, 0.01, 0.05, 0.1]

    results = []
    for tau in thresholds:
        vcr = VCRGRPO(collapse_threshold=tau)
        metrics = _run_eval(vcr, eval_data, model, tokenizer, reward_fn)
        metrics["threshold"] = tau
        results.append(metrics)

    # Print table
    headers = ["tau", "collapse_rate%", "recovery_rate%",
               "avg_reward_improv", "collapsed", "recovered"]
    rows = []
    for r in results:
        rows.append([
            f"{r['threshold']:.3f}",
            f"{r['collapse_rate']:.1f}",
            f"{r['recovery_rate']:.1f}",
            f"{r['avg_reward_improvement']:.4f}",
            r["collapsed_groups"],
            r["recovered_groups"],
        ])
    _print_table("Collapse Threshold (tau) Sweep", headers, rows)

    return results


def run_weight_sweep(
    eval_data: List[dict],
    model,
    tokenizer,
    reward_fn: Callable,
    base_weights: Optional[Tuple[float, float, float]] = None,
) -> List[Dict]:
    """Sweep operator weights around defaults and report recovery rate.

    Varies each of (w_SRR, w_VGP, w_PSE) by +/-0.1 from the base while
    renormalising the remaining two proportionally.

    Args:
        eval_data:     List of {"prompt": ..., "reference": ...} dicts.
        model:         HuggingFace model used for generation.
        tokenizer:     Corresponding tokenizer.
        reward_fn:     reward_fn(generated, reference) -> float.
        base_weights:  (w_SRR, w_VGP, w_PSE) defaults to (0.3, 0.4, 0.3).

    Returns:
        List of result dicts, one per weight configuration.
    """
    if base_weights is None:
        base_weights = (0.3, 0.4, 0.3)

    operator_names = ["SRR", "VGP", "PSE"]
    deltas = [-0.1, 0.0, 0.1]

    configs: List[Tuple[float, float, float]] = []
    config_labels: List[str] = []

    for op_idx, op_name in enumerate(operator_names):
        for delta in deltas:
            weights = list(base_weights)
            weights[op_idx] += delta
            # Clamp to avoid zero / negative
            weights[op_idx] = max(weights[op_idx], 0.05)
            # Renormalise
            total = sum(weights)
            weights = [w / total for w in weights]
            label = f"{op_name}{'+' if delta >= 0 else ''}{delta:.1f}"
            configs.append(tuple(weights))
            config_labels.append(label)

    # Deduplicate the baseline (delta=0 appears three times)
    seen = set()
    unique_configs = []
    unique_labels = []
    for cfg, lbl in zip(configs, config_labels):
        key = tuple(round(w, 4) for w in cfg)
        if key not in seen:
            seen.add(key)
            unique_configs.append(cfg)
            unique_labels.append(lbl)

    results = []
    for (w_srr, w_vgp, w_pse), label in zip(unique_configs, unique_labels):
        vcr = VCRGRPO(
            srr_weight=w_srr,
            vgp_weight=w_vgp,
            pse_weight=w_pse,
        )
        metrics = _run_eval(vcr, eval_data, model, tokenizer, reward_fn)
        metrics["label"] = label
        metrics["weights"] = {"srr": round(w_srr, 4),
                              "vgp": round(w_vgp, 4),
                              "pse": round(w_pse, 4)}
        results.append(metrics)

    # Print table
    headers = ["config", "w_SRR", "w_VGP", "w_PSE",
               "collapse_rate%", "recovery_rate%", "avg_reward_improv"]
    rows = []
    for r in results:
        w = r["weights"]
        rows.append([
            r["label"],
            f"{w['srr']:.3f}",
            f"{w['vgp']:.3f}",
            f"{w['pse']:.3f}",
            f"{r['collapse_rate']:.1f}",
            f"{r['recovery_rate']:.1f}",
            f"{r['avg_reward_improvement']:.4f}",
        ])
    _print_table("Operator Weight Sweep", headers, rows)

    return results


# ── orchestrator ──────────────────────────────────────────────────────


def run_full_sensitivity(
    eval_data: List[dict],
    model,
    tokenizer,
    reward_fn: Callable,
    output_dir: str = "results/sensitivity",
):
    """Run all sweeps and save results as JSON.

    Args:
        eval_data:   List of {"prompt": ..., "reference": ...} dicts.
        model:       HuggingFace model used for generation.
        tokenizer:   Corresponding tokenizer.
        reward_fn:   reward_fn(generated, reference) -> float.
        output_dir:  Directory to write result JSON files.
    """
    os.makedirs(output_dir, exist_ok=True)

    # 1. Threshold sweep
    print("=" * 60)
    print("Running collapse-threshold (tau) sweep ...")
    print("=" * 60)
    threshold_results = run_threshold_sweep(eval_data, model, tokenizer,
                                            reward_fn)
    with open(os.path.join(output_dir, "threshold_sweep.json"), "w") as f:
        json.dump(threshold_results, f, indent=2)

    # 2. Weight sweep
    print("=" * 60)
    print("Running operator-weight sweep ...")
    print("=" * 60)
    weight_results = run_weight_sweep(eval_data, model, tokenizer, reward_fn)
    with open(os.path.join(output_dir, "weight_sweep.json"), "w") as f:
        json.dump(weight_results, f, indent=2)

    print(f"Results saved to {output_dir}/")
    return {
        "threshold_sweep": threshold_results,
        "weight_sweep": weight_results,
    }


# ── CLI entry point ──────────────────────────────────────────────────


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="VCR-GRPO sensitivity analysis sweeps."
    )
    parser.add_argument("--eval_data", type=str, required=True,
                        help="Path to evaluation JSON (list of "
                             "{prompt, reference} dicts).")
    parser.add_argument("--model_path", type=str, required=True,
                        help="Path to HuggingFace model checkpoint.")
    parser.add_argument("--output_dir", type=str,
                        default="results/sensitivity",
                        help="Directory for output JSON files.")
    parser.add_argument("--thresholds", type=float, nargs="+",
                        default=None,
                        help="Custom list of tau values for threshold sweep.")
    args = parser.parse_args()

    # Load eval data
    with open(args.eval_data) as f:
        eval_data = json.load(f)

    # Load model and tokenizer
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.model_path)
    model = AutoModelForCausalLM.from_pretrained(args.model_path)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    model.eval()

    run_full_sensitivity(
        eval_data=eval_data,
        model=model,
        tokenizer=tokenizer,
        reward_fn=compute_tool_calling_reward,
        output_dir=args.output_dir,
    )
