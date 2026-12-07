"""
Gradient Cosine Similarity Analysis
====================================
Analyze gradient properties of collapsed-and-recovered batches vs
non-collapsed batches for Table XIII of the paper.

Key findings (paper claims):
- Recovered gradients have 0.73 cosine similarity with non-collapsed gradients
- 74% lower magnitude (norm ratio ~0.26)
- 0.24 advantage variance for recovered batches

Usage:
    # During training:
    analyzer = GradientAnalyzer()

    # After loss.backward() on a non-collapsed batch:
    analyzer.capture_gradient(model, 'non_collapsed', advantages)

    # After loss.backward() on a recovered batch:
    analyzer.capture_gradient(model, 'recovered', advantages)

    # After training:
    metrics = analyzer.compute_metrics()
    analyzer.save_results("results/gradient_analysis.json")
"""

import json
from typing import Dict, List, Optional

import torch
import torch.nn as nn


class GradientAnalyzer:
    """
    Captures and analyzes gradients from collapsed-and-recovered batches
    versus non-collapsed batches during VCR-GRPO training.
    """

    def __init__(self):
        self.non_collapsed_grads: List[torch.Tensor] = []
        self.recovered_grads: List[torch.Tensor] = []
        self.non_collapsed_advantages: List[torch.Tensor] = []
        self.recovered_advantages: List[torch.Tensor] = []

    def capture_gradient(
        self,
        model: nn.Module,
        batch_type: str,
        advantages: Optional[torch.Tensor] = None,
    ):
        """
        Capture current parameter gradients after loss.backward().

        Flattens all parameter gradients into a single vector and stores
        it along with the corresponding advantages.

        Args:
            model: The model whose gradients to capture.
            batch_type: Either 'non_collapsed' or 'recovered'.
            advantages: Optional advantage tensor for this batch.

        Raises:
            ValueError: If batch_type is not recognized.
        """
        if batch_type not in ("non_collapsed", "recovered"):
            raise ValueError(
                f"batch_type must be 'non_collapsed' or 'recovered', got '{batch_type}'"
            )

        # Flatten all parameter gradients into one vector
        grad_parts = []
        for param in model.parameters():
            if param.grad is not None:
                grad_parts.append(param.grad.detach().cpu().flatten())

        if not grad_parts:
            return

        flat_grad = torch.cat(grad_parts)

        if batch_type == "non_collapsed":
            self.non_collapsed_grads.append(flat_grad)
            if advantages is not None:
                self.non_collapsed_advantages.append(advantages.detach().cpu())
        else:
            self.recovered_grads.append(flat_grad)
            if advantages is not None:
                self.recovered_advantages.append(advantages.detach().cpu())

    def compute_metrics(self) -> Dict:
        """
        Compute gradient analysis metrics.

        Returns:
            Dict with keys:
                - cosine_similarity_mean: Mean cosine similarity between
                  recovered and non-collapsed gradient vectors.
                - cosine_similarity_std: Std of cosine similarities.
                - norm_ratio_mean: Mean ratio of recovered / non-collapsed
                  gradient norms (lower means smaller recovered gradients).
                - norm_ratio_std: Std of norm ratios.
                - non_collapsed_grad_norm_mean: Mean L2 norm of non-collapsed
                  gradients.
                - recovered_grad_norm_mean: Mean L2 norm of recovered gradients.
                - non_collapsed_advantage_variance: Variance of advantages for
                  non-collapsed batches.
                - recovered_advantage_variance: Variance of advantages for
                  recovered batches.
                - num_non_collapsed: Number of captured non-collapsed gradients.
                - num_recovered: Number of captured recovered gradients.
        """
        metrics: Dict = {
            "num_non_collapsed": len(self.non_collapsed_grads),
            "num_recovered": len(self.recovered_grads),
        }

        # Gradient norms
        if self.non_collapsed_grads:
            nc_norms = torch.tensor(
                [g.norm().item() for g in self.non_collapsed_grads]
            )
            metrics["non_collapsed_grad_norm_mean"] = nc_norms.mean().item()
            metrics["non_collapsed_grad_norm_std"] = nc_norms.std().item()
        else:
            metrics["non_collapsed_grad_norm_mean"] = 0.0
            metrics["non_collapsed_grad_norm_std"] = 0.0

        if self.recovered_grads:
            rec_norms = torch.tensor(
                [g.norm().item() for g in self.recovered_grads]
            )
            metrics["recovered_grad_norm_mean"] = rec_norms.mean().item()
            metrics["recovered_grad_norm_std"] = rec_norms.std().item()
        else:
            metrics["recovered_grad_norm_mean"] = 0.0
            metrics["recovered_grad_norm_std"] = 0.0

        # Cosine similarity and norm ratio (pairwise between recovered and
        # non-collapsed gradients)
        if self.non_collapsed_grads and self.recovered_grads:
            cosine_sims = []
            norm_ratios = []

            # Compare each recovered gradient against the mean non-collapsed
            # gradient for a stable comparison
            nc_stack = torch.stack(self.non_collapsed_grads)
            mean_nc_grad = nc_stack.mean(dim=0)
            mean_nc_norm = mean_nc_grad.norm().item()

            for rec_grad in self.recovered_grads:
                # Cosine similarity
                cos_sim = torch.nn.functional.cosine_similarity(
                    rec_grad.unsqueeze(0), mean_nc_grad.unsqueeze(0)
                ).item()
                cosine_sims.append(cos_sim)

                # Norm ratio
                rec_norm = rec_grad.norm().item()
                if mean_nc_norm > 0:
                    norm_ratios.append(rec_norm / mean_nc_norm)

            cosine_tensor = torch.tensor(cosine_sims)
            metrics["cosine_similarity_mean"] = cosine_tensor.mean().item()
            metrics["cosine_similarity_std"] = cosine_tensor.std().item()

            if norm_ratios:
                ratio_tensor = torch.tensor(norm_ratios)
                metrics["norm_ratio_mean"] = ratio_tensor.mean().item()
                metrics["norm_ratio_std"] = ratio_tensor.std().item()
                metrics["magnitude_reduction_pct"] = (
                    (1.0 - ratio_tensor.mean().item()) * 100
                )
            else:
                metrics["norm_ratio_mean"] = 0.0
                metrics["norm_ratio_std"] = 0.0
                metrics["magnitude_reduction_pct"] = 0.0
        else:
            metrics["cosine_similarity_mean"] = 0.0
            metrics["cosine_similarity_std"] = 0.0
            metrics["norm_ratio_mean"] = 0.0
            metrics["norm_ratio_std"] = 0.0
            metrics["magnitude_reduction_pct"] = 0.0

        # Advantage variance
        if self.non_collapsed_advantages:
            all_nc_adv = torch.cat(self.non_collapsed_advantages)
            metrics["non_collapsed_advantage_variance"] = all_nc_adv.var().item()
        else:
            metrics["non_collapsed_advantage_variance"] = 0.0

        if self.recovered_advantages:
            all_rec_adv = torch.cat(self.recovered_advantages)
            metrics["recovered_advantage_variance"] = all_rec_adv.var().item()
        else:
            metrics["recovered_advantage_variance"] = 0.0

        return metrics

    def save_results(self, path: str):
        """
        Save gradient analysis results to JSON.

        Args:
            path: Output file path for the JSON results.
        """
        metrics = self.compute_metrics()

        output = {
            "gradient_analysis": metrics,
            "paper_reference": {
                "table": "Table XIII",
                "expected_cosine_similarity": 0.73,
                "expected_magnitude_reduction_pct": 74.0,
                "expected_recovered_advantage_variance": 0.24,
            },
        }

        with open(path, "w") as f:
            json.dump(output, f, indent=2)

        print(f"Gradient analysis saved to: {path}")

    def print_summary(self):
        """Print a formatted summary of gradient analysis metrics."""
        metrics = self.compute_metrics()

        print("=" * 60)
        print("Gradient Analysis Summary (Table XIII)")
        print("=" * 60)
        print(f"Non-collapsed samples:  {metrics['num_non_collapsed']}")
        print(f"Recovered samples:      {metrics['num_recovered']}")
        print()
        print(f"Cosine Similarity:      {metrics['cosine_similarity_mean']:.4f} "
              f"(+/- {metrics['cosine_similarity_std']:.4f})")
        print(f"Norm Ratio (rec/nc):    {metrics['norm_ratio_mean']:.4f} "
              f"(+/- {metrics['norm_ratio_std']:.4f})")
        print(f"Magnitude Reduction:    {metrics['magnitude_reduction_pct']:.1f}%")
        print()
        print(f"NC Grad Norm (mean):    {metrics['non_collapsed_grad_norm_mean']:.4f}")
        print(f"Rec Grad Norm (mean):   {metrics['recovered_grad_norm_mean']:.4f}")
        print()
        print(f"NC Advantage Variance:  {metrics['non_collapsed_advantage_variance']:.4f}")
        print(f"Rec Advantage Variance: {metrics['recovered_advantage_variance']:.4f}")
        print("=" * 60)

    def reset(self):
        """Clear all captured gradients and advantages."""
        self.non_collapsed_grads.clear()
        self.recovered_grads.clear()
        self.non_collapsed_advantages.clear()
        self.recovered_advantages.clear()


# =============================================================================
# CLI / Demo
# =============================================================================

if __name__ == "__main__":
    print("Gradient Analysis - Synthetic Demo")
    print("=" * 60)

    # Create a small model for demonstration
    model = nn.Sequential(
        nn.Linear(64, 32),
        nn.ReLU(),
        nn.Linear(32, 16),
    )

    analyzer = GradientAnalyzer()

    # Simulate non-collapsed batches (higher loss, larger gradients)
    print("\nSimulating non-collapsed batches...")
    for i in range(20):
        model.zero_grad()
        x = torch.randn(8, 64)
        target = torch.randn(8, 16)
        output = model(x)
        loss = nn.functional.mse_loss(output, target)
        loss.backward()

        advantages = torch.randn(8) * 1.0  # Higher variance
        analyzer.capture_gradient(model, "non_collapsed", advantages)

    # Simulate recovered batches (smaller gradients, lower variance advantages)
    print("Simulating recovered batches...")
    for i in range(20):
        model.zero_grad()
        x = torch.randn(8, 64)
        target = torch.randn(8, 16)
        output = model(x)
        # Scale loss down to simulate smaller gradients from recovery
        loss = nn.functional.mse_loss(output, target) * 0.3
        loss.backward()

        advantages = torch.randn(8) * 0.5  # Lower variance
        analyzer.capture_gradient(model, "recovered", advantages)

    # Compute and display results
    analyzer.print_summary()

    # Save results
    import os
    os.makedirs("/tmp/gradient_analysis_demo", exist_ok=True)
    analyzer.save_results("/tmp/gradient_analysis_demo/results.json")
    print("\nDemo complete.")
