"""
DEPRECATED — DO NOT USE.
========================
This file is superseded by modal_app.py which has the correct implementation:
  - Per-token log probs (not out.loss)
  - KL penalty (β=0.1)
  - All recovery operators

Use modal_app.py instead:
    modal run modal_app.py

Original description:
VCR-GRPO Modal App - Modular training script for VCR-GRPO experiments.
    modal run modal_app_new.py::evaluate          # Evaluate model
    modal run modal_app_new.py::run_ablations     # Run operator ablations
"""

import modal

# Import from modules
from modal_modules.config import app, image, model_volume, MODEL_DIR
from modal_modules.training import train_sft, train_grpo, train_vcr_grpo
from modal_modules.evaluation import evaluate, compare_models


# =============================================================================
# ABLATION EXPERIMENTS
# =============================================================================

@app.function(gpu="A100", image=image, timeout=7200, volumes={MODEL_DIR: model_volume})
def train_operator_ablation(operator: str = "all"):
    """
    Run operator ablation: test each recovery operator individually.

    Args:
        operator: Which operator to enable ('srr', 'vgp', 'pse', or 'all')
    """
    from modal_modules.training import train_vcr_grpo
    from modal_modules.config import ABLATION_STEPS

    use_srr = operator in ["srr", "all"]
    use_vgp = operator in ["vgp", "all"]
    use_pse = operator in ["pse", "all"]

    print(f"\n{'=' * 60}")
    print(f"OPERATOR ABLATION: {operator.upper()}")
    print(f"  SRR: {use_srr}, VGP: {use_vgp}, PSE: {use_pse}")
    print(f"{'=' * 60}")

    return train_vcr_grpo.local(
        sft_path=f"{MODEL_DIR}/sft-weak",
        num_steps=ABLATION_STEPS,
        save_name=f"ablation-{operator}",
        use_srr=use_srr,
        use_vgp=use_vgp,
        use_pse=use_pse,
    )


# =============================================================================
# ENTRY POINTS
# =============================================================================

@app.local_entrypoint()
def run_ablations():
    """Run all operator ablations."""
    operators = ["srr", "vgp", "pse"]

    results = {}
    for op in operators:
        print(f"\n[{operators.index(op)+1}/{len(operators)}] Running {op.upper()}-only ablation...")
        result = train_operator_ablation.remote(op)
        results[op] = result

    # Print summary
    print(f"\n{'=' * 60}")
    print("ABLATION SUMMARY")
    print(f"{'=' * 60}")
    for op, result in results.items():
        print(f"\n{op.upper()}: {result}")


@app.local_entrypoint()
def run_full_pipeline():
    """Run complete training pipeline: SFT -> GRPO -> VCR-GRPO -> Evaluate."""
    print("=" * 60)
    print("VCR-GRPO FULL PIPELINE")
    print("=" * 60)

    # Step 1: SFT
    print("\n[1/4] Training SFT...")
    sft_result = train_sft.remote()
    print(f"  SFT complete: {sft_result}")

    # Step 2: GRPO
    print("\n[2/4] Training GRPO...")
    grpo_result = train_grpo.remote()
    print(f"  GRPO complete: {grpo_result}")

    # Step 3: VCR-GRPO
    print("\n[3/4] Training VCR-GRPO...")
    vcr_result = train_vcr_grpo.remote()
    print(f"  VCR-GRPO complete: {vcr_result}")

    # Step 4: Evaluate
    print("\n[4/4] Evaluating models...")
    eval_result = compare_models.remote(["sft", "grpo", "vcr-grpo"])
    print(f"  Evaluation complete: {eval_result}")

    return {
        "sft": sft_result,
        "grpo": grpo_result,
        "vcr_grpo": vcr_result,
        "evaluation": eval_result,
    }


@app.local_entrypoint()
def main():
    """Default entry point - run full pipeline."""
    return run_full_pipeline()


# =============================================================================
# ACCURACY EXPERIMENT (for arXiv submission)
# =============================================================================

@app.function(gpu="A100", image=image, timeout=7200, volumes={MODEL_DIR: model_volume})
def run_accuracy_experiment():
    """
    Run experiment to show VCR-GRPO improves final accuracy, not just recovery.

    Compares:
    - SFT baseline (weak, 1 epoch)
    - SFT + GRPO (vanilla)
    - SFT + VCR-GRPO (with recovery)

    Returns accuracy for each approach.
    """
    from modal_modules.config import GRPO_STEPS
    from modal_modules.training import train_sft, train_grpo, train_vcr_grpo
    from modal_modules.evaluation import evaluate

    print("=" * 60)
    print("ACCURACY EXPERIMENT")
    print("  Goal: Show VCR-GRPO improves final accuracy")
    print("=" * 60)

    results = {}

    # Step 1: Weak SFT baseline
    print("\n[1/4] Training weak SFT (1 epoch)...")
    train_sft.local(epochs=1, save_name="exp-sft-weak")

    print("\n  Evaluating SFT...")
    sft_eval = evaluate.local("exp-sft-weak")
    results["sft"] = sft_eval["accuracy"]
    print(f"  SFT Accuracy: {results['sft']:.1f}%")

    # Step 2: GRPO (vanilla)
    print("\n[2/4] Training GRPO...")
    train_grpo.local(sft_path=f"{MODEL_DIR}/exp-sft-weak", num_steps=GRPO_STEPS, save_name="exp-grpo")

    print("\n  Evaluating GRPO...")
    grpo_eval = evaluate.local("exp-grpo")
    results["grpo"] = grpo_eval["accuracy"]
    print(f"  GRPO Accuracy: {results['grpo']:.1f}%")

    # Step 3: VCR-GRPO
    print("\n[3/4] Training VCR-GRPO...")
    train_vcr_grpo.local(sft_path=f"{MODEL_DIR}/exp-sft-weak", num_steps=GRPO_STEPS, save_name="exp-vcr-grpo")

    print("\n  Evaluating VCR-GRPO...")
    vcr_eval = evaluate.local("exp-vcr-grpo")
    results["vcr_grpo"] = vcr_eval["accuracy"]
    print(f"  VCR-GRPO Accuracy: {results['vcr_grpo']:.1f}%")

    # Summary
    print(f"\n{'=' * 60}")
    print("ACCURACY EXPERIMENT RESULTS")
    print(f"{'=' * 60}")
    print(f"  SFT (weak):    {results['sft']:.1f}%")
    print(f"  + GRPO:        {results['grpo']:.1f}% ({results['grpo'] - results['sft']:+.1f}%)")
    print(f"  + VCR-GRPO:    {results['vcr_grpo']:.1f}% ({results['vcr_grpo'] - results['sft']:+.1f}%)")
    print(f"\n  VCR-GRPO vs GRPO: {results['vcr_grpo'] - results['grpo']:+.1f}%")
    print(f"{'=' * 60}")

    return results
