"""
ToolBench Evaluation Script
============================
Evaluate OPT-350M on ToolBench test set.

Based on Jhandi et al. (2024) evaluation methodology.
Target: Replicate 77.55% baseline accuracy.

Usage:
    python src/evaluate_toolbench.py --model ./results/opt350m-sft

Metrics:
    - Exact Match Accuracy
    - Tool Selection Accuracy
    - Parameter Extraction F1
"""

import os
import json
import re
import argparse
from dataclasses import dataclass
from typing import List, Dict, Tuple, Optional
from collections import defaultdict

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
from tqdm import tqdm


@dataclass
class EvalConfig:
    """Evaluation configuration."""
    model_path: str = "./results/opt350m-sft"
    eval_data_path: str = "data/toolbench_eval.json"
    output_path: str = "results/eval_results.json"
    max_new_tokens: int = 128
    batch_size: int = 8
    device: str = "auto"


def load_model(model_path: str, device: str = "auto"):
    """Load the fine-tuned model for evaluation."""
    print(f"Loading model from: {model_path}")

    # Check if this is a LoRA model
    lora_config_path = os.path.join(model_path, "adapter_config.json")
    is_lora = os.path.exists(lora_config_path)

    if is_lora:
        print("Detected LoRA adapter, loading with base model...")
        # Load base model
        base_model = AutoModelForCausalLM.from_pretrained(
            "facebook/opt-350m",
            torch_dtype=torch.float16,
            device_map=device,
        )
        # Load LoRA adapter
        model = PeftModel.from_pretrained(base_model, model_path)
        model = model.merge_and_unload()  # Merge for faster inference
    else:
        model = AutoModelForCausalLM.from_pretrained(
            model_path,
            torch_dtype=torch.float16,
            device_map=device,
        )

    tokenizer = AutoTokenizer.from_pretrained(model_path)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model.eval()
    return model, tokenizer


def load_eval_data(data_path: str) -> List[Dict]:
    """Load evaluation data."""
    if not os.path.exists(data_path):
        raise FileNotFoundError(f"Evaluation data not found: {data_path}")

    with open(data_path, 'r') as f:
        data = json.load(f)

    print(f"Loaded {len(data)} evaluation examples")
    return data


def format_prompt(example: Dict) -> str:
    """Format example into prompt for inference."""
    instruction = example.get("instruction", "")
    input_text = example.get("input", "")

    if input_text:
        prompt = f"""### Instruction:
{instruction}

### Input:
{input_text}

### Response:
"""
    else:
        prompt = f"""### Instruction:
{instruction}

### Response:
"""
    return prompt


def extract_api_call(text: str) -> Tuple[Optional[str], Dict]:
    """
    Extract API call from generated text.

    Returns:
        Tuple of (api_name, parameters_dict)
    """
    # Pattern: api_name(param1='value1', param2='value2')
    pattern = r"(\w+_?\w*)\((.*?)\)"
    match = re.search(pattern, text)

    if not match:
        return None, {}

    api_name = match.group(1)
    params_str = match.group(2)

    # Parse parameters
    params = {}
    # Pattern for key=value or key='value'
    param_pattern = r"(\w+)\s*=\s*['\"]?([^'\"=,]+)['\"]?"
    for param_match in re.finditer(param_pattern, params_str):
        key = param_match.group(1)
        value = param_match.group(2).strip()
        params[key] = value

    return api_name, params


def compute_metrics(predictions: List[str], references: List[str]) -> Dict:
    """
    Compute evaluation metrics.

    Metrics:
        - exact_match: Prediction exactly matches reference
        - tool_accuracy: Correct API/tool selected
        - param_f1: F1 score for parameter extraction
    """
    metrics = defaultdict(list)

    for pred, ref in zip(predictions, references):
        # Extract API calls
        pred_api, pred_params = extract_api_call(pred)
        ref_api, ref_params = extract_api_call(ref)

        # Exact match
        exact_match = pred.strip() == ref.strip()
        metrics["exact_match"].append(int(exact_match))

        # Tool selection accuracy
        tool_correct = (pred_api == ref_api) if (pred_api and ref_api) else False
        metrics["tool_accuracy"].append(int(tool_correct))

        # Parameter F1
        if pred_params and ref_params:
            pred_items = set(pred_params.items())
            ref_items = set(ref_params.items())

            if len(pred_items) > 0 and len(ref_items) > 0:
                tp = len(pred_items & ref_items)
                precision = tp / len(pred_items) if len(pred_items) > 0 else 0
                recall = tp / len(ref_items) if len(ref_items) > 0 else 0
                f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
                metrics["param_f1"].append(f1)
            else:
                metrics["param_f1"].append(0.0)
        elif not pred_params and not ref_params:
            # Both empty is correct
            metrics["param_f1"].append(1.0)
        else:
            metrics["param_f1"].append(0.0)

    # Compute averages
    results = {
        "exact_match": sum(metrics["exact_match"]) / len(metrics["exact_match"]) * 100,
        "tool_accuracy": sum(metrics["tool_accuracy"]) / len(metrics["tool_accuracy"]) * 100,
        "param_f1": sum(metrics["param_f1"]) / len(metrics["param_f1"]) * 100,
        "num_samples": len(predictions),
    }

    # Composite accuracy (similar to Jhandi et al.)
    results["composite_accuracy"] = (
        0.5 * results["tool_accuracy"] +
        0.5 * results["param_f1"]
    )

    return results


def evaluate(config: EvalConfig) -> Dict:
    """Run evaluation."""
    print("=" * 60)
    print("ToolBench Evaluation")
    print("=" * 60)

    # Load model and data
    model, tokenizer = load_model(config.model_path, config.device)
    eval_data = load_eval_data(config.eval_data_path)

    # Generate predictions
    predictions = []
    references = []

    print(f"\nGenerating predictions for {len(eval_data)} examples...")

    for i, example in enumerate(tqdm(eval_data)):
        prompt = format_prompt(example)

        # Tokenize
        inputs = tokenizer(
            prompt,
            return_tensors="pt",
            truncation=True,
            max_length=512
        ).to(model.device)

        # Generate
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=config.max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.eos_token_id,
            )

        # Decode
        generated = tokenizer.decode(outputs[0], skip_special_tokens=True)

        # Extract response part
        if "### Response:" in generated:
            response = generated.split("### Response:")[-1].strip()
        else:
            response = generated[len(prompt):].strip()

        predictions.append(response)
        references.append(example.get("output", ""))

    # Compute metrics
    print("\nComputing metrics...")
    results = compute_metrics(predictions, references)

    # Print results
    print("\n" + "=" * 60)
    print("Evaluation Results")
    print("=" * 60)
    print(f"Exact Match:        {results['exact_match']:.2f}%")
    print(f"Tool Accuracy:      {results['tool_accuracy']:.2f}%")
    print(f"Parameter F1:       {results['param_f1']:.2f}%")
    print(f"Composite Accuracy: {results['composite_accuracy']:.2f}%")
    print(f"Num Samples:        {results['num_samples']}")
    print("=" * 60)

    # Compare to baseline
    JHANDI_BASELINE = 77.55
    print(f"\nJhandi et al. (2024) Baseline: {JHANDI_BASELINE}%")
    diff = results['composite_accuracy'] - JHANDI_BASELINE
    if diff > 0:
        print(f"Improvement: +{diff:.2f}%")
    else:
        print(f"Gap to baseline: {diff:.2f}%")

    # Save results
    os.makedirs(os.path.dirname(config.output_path), exist_ok=True)

    output_data = {
        "config": {
            "model_path": config.model_path,
            "eval_data_path": config.eval_data_path,
        },
        "metrics": results,
        "baseline_comparison": {
            "jhandi_baseline": JHANDI_BASELINE,
            "difference": diff,
        },
        "sample_predictions": [
            {
                "input": eval_data[i].get("input", ""),
                "reference": references[i],
                "prediction": predictions[i],
            }
            for i in range(min(10, len(predictions)))
        ]
    }

    with open(config.output_path, 'w') as f:
        json.dump(output_data, f, indent=2)
    print(f"\nResults saved to: {config.output_path}")

    return results


# =============================================================================
# CLI
# =============================================================================

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate OPT-350M on ToolBench")
    parser.add_argument("--model", type=str, default="./results/opt350m-sft",
                        help="Path to fine-tuned model")
    parser.add_argument("--eval-data", type=str, default="data/toolbench_eval.json",
                        help="Path to evaluation data")
    parser.add_argument("--output", type=str, default="results/eval_results.json",
                        help="Path to save results")
    parser.add_argument("--max-tokens", type=int, default=128,
                        help="Max tokens to generate")

    args = parser.parse_args()

    config = EvalConfig(
        model_path=args.model,
        eval_data_path=args.eval_data,
        output_path=args.output,
        max_new_tokens=args.max_tokens,
    )

    evaluate(config)
