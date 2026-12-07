"""
Evaluation Module (DEPRECATED)
===============================
Model evaluation and accuracy computation.

DEPRECATED: This module is superseded by modal_app.py which contains
evaluation functions inline. Do not use this module for new experiments.
"""

# Heavy imports (tqdm, re) are done inside functions to avoid Modal issues

from .config import app, image, model_volume, MODEL_DIR, BASE_MODEL, MAX_LENGTH
from .data import load_eval_data, format_prompt
from .rewards import compute_tool_calling_reward


@app.function(gpu="A100", image=image, timeout=3600, volumes={MODEL_DIR: model_volume})
def evaluate(model_path: str, eval_type: str = "accuracy"):
    """
    Evaluate model on held-out test set.

    Args:
        model_path: Path to model (e.g., 'sft', 'grpo', 'vcr-grpo')
        eval_type: Type of evaluation ('accuracy', 'detailed')

    Returns:
        Evaluation results dictionary
    """
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM
    from peft import PeftModel
    from tqdm import tqdm

    full_path = f"{MODEL_DIR}/{model_path}" if not model_path.startswith("/") else model_path

    print("=" * 60)
    print(f"EVALUATION: {model_path}")
    print("=" * 60)

    # Load model
    print(f"\n[1/3] Loading model from {full_path}...")
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    base_model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL,
        torch_dtype=torch.float16,
        device_map="auto",
    )
    model = PeftModel.from_pretrained(base_model, full_path)
    model.eval()

    # Load eval data
    print("\n[2/3] Loading evaluation data...")
    eval_data = load_eval_data()
    print(f"  {len(eval_data)} samples")

    # Evaluate
    print("\n[3/3] Evaluating...")
    results = {
        "total": 0,
        "correct": 0,
        "tool_correct": 0,
        "by_category": {},
    }

    import re

    for sample in tqdm(eval_data):
        prompt = format_prompt(sample["instruction"], sample["input"])
        reference = sample["output"]

        # Extract tool category from reference
        tool_match = re.match(r"(\w+)\(", reference)
        tool_name = tool_match.group(1) if tool_match else "unknown"

        # Generate
        inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=MAX_LENGTH,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
            )
        generated = tokenizer.decode(outputs[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)

        # Score
        reward = compute_tool_calling_reward(generated, reference)
        is_correct = reward >= 0.9

        results["total"] += 1
        if is_correct:
            results["correct"] += 1
        if reward >= 0.5:
            results["tool_correct"] += 1

        # Track per-tool category
        if tool_name not in results["by_category"]:
            results["by_category"][tool_name] = {"total": 0, "correct": 0, "tool_correct": 0, "reward_sum": 0.0}
        cat = results["by_category"][tool_name]
        cat["total"] += 1
        if is_correct:
            cat["correct"] += 1
        if reward >= 0.5:
            cat["tool_correct"] += 1
        cat["reward_sum"] += reward

    # Compute accuracy
    accuracy = results["correct"] / results["total"] * 100
    tool_accuracy = results["tool_correct"] / results["total"] * 100

    # Compute per-category accuracy
    for tool_name, cat in results["by_category"].items():
        cat["accuracy"] = cat["correct"] / cat["total"] * 100 if cat["total"] > 0 else 0.0
        cat["tool_accuracy"] = cat["tool_correct"] / cat["total"] * 100 if cat["total"] > 0 else 0.0
        cat["avg_reward"] = cat["reward_sum"] / cat["total"] if cat["total"] > 0 else 0.0

    print(f"\n{'=' * 60}")
    print(f"EVALUATION RESULTS: {model_path}")
    print(f"{'=' * 60}")
    print(f"  Accuracy: {accuracy:.1f}% ({results['correct']}/{results['total']})")
    print(f"  Tool Accuracy: {tool_accuracy:.1f}%")
    print(f"\n  Per-Tool Breakdown:")
    for tool_name in sorted(results["by_category"].keys()):
        cat = results["by_category"][tool_name]
        print(f"    {tool_name:<15} {cat['accuracy']:.1f}% ({cat['correct']}/{cat['total']})")

    results["accuracy"] = accuracy
    results["tool_accuracy"] = tool_accuracy

    return results


@app.function(gpu="A100", image=image, timeout=3600, volumes={MODEL_DIR: model_volume})
def compare_models(models: list = None):
    """
    Compare multiple models on the same evaluation set.

    Args:
        models: List of model names to compare

    Returns:
        Comparison results
    """
    models = models or ["sft", "grpo", "vcr-grpo"]

    print("=" * 60)
    print("MODEL COMPARISON")
    print("=" * 60)

    results = {}
    for model_name in models:
        try:
            result = evaluate.local(model_name)
            results[model_name] = result
        except Exception as e:
            print(f"  Error evaluating {model_name}: {e}")
            results[model_name] = {"error": str(e)}

    # Print comparison table
    print(f"\n{'=' * 60}")
    print("COMPARISON RESULTS")
    print(f"{'=' * 60}")
    print(f"{'Model':<15} {'Accuracy':<12} {'Tool Acc':<12}")
    print("-" * 40)
    for model_name, result in results.items():
        if "error" in result:
            print(f"{model_name:<15} ERROR")
        else:
            print(f"{model_name:<15} {result['accuracy']:.1f}%{'':<6} {result['tool_accuracy']:.1f}%")

    return results
