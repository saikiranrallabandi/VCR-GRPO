"""
VCR-GRPO: Verifier-Conditioned Recovery for GRPO
=================================================
Main algorithm combining recovery operators for collapsed batches.

When GRPO encounters zero-variance groups (collapse), VCR-GRPO:
1. Detects the collapse
2. Applies recovery operators (SRR, VGP, PSE)
3. Recovers training signal from partial successes
4. Provides non-zero advantages for learning

This enables stable GRPO training on small language models
where collapse rates can exceed 70%.
"""

import re
from typing import Dict, List, Tuple
from dataclasses import dataclass, field
import torch

from operators.srr import SyntaxRepairRecovery
from operators.vgp import VerifierGuidedPatch
from operators.pse import PartialSuccessExtraction


@dataclass
class RecoveryStats:
    """Statistics for VCR-GRPO recovery."""
    total_groups: int = 0
    collapsed_groups: int = 0
    recovered_groups: int = 0

    srr_repairs: int = 0
    vgp_patches: int = 0
    pse_extractions: int = 0

    original_zero_advantage: int = 0
    recovered_nonzero_advantage: int = 0

    reward_before: List[float] = field(default_factory=list)
    reward_after: List[float] = field(default_factory=list)

    @property
    def collapse_rate(self) -> float:
        if self.total_groups == 0:
            return 0.0
        return self.collapsed_groups / self.total_groups * 100

    @property
    def recovery_rate(self) -> float:
        if self.collapsed_groups == 0:
            return 0.0
        return self.recovered_groups / self.collapsed_groups * 100

    @property
    def avg_reward_improvement(self) -> float:
        if not self.reward_before:
            return 0.0
        before = sum(self.reward_before) / len(self.reward_before)
        after = sum(self.reward_after) / len(self.reward_after)
        return after - before

    def summary(self) -> Dict:
        return {
            "total_groups": self.total_groups,
            "collapsed_groups": self.collapsed_groups,
            "collapse_rate": f"{self.collapse_rate:.1f}%",
            "recovered_groups": self.recovered_groups,
            "recovery_rate": f"{self.recovery_rate:.1f}%",
            "srr_repairs": self.srr_repairs,
            "vgp_patches": self.vgp_patches,
            "pse_extractions": self.pse_extractions,
            "avg_reward_improvement": f"{self.avg_reward_improvement:.4f}",
        }


class VCRGRPO:
    """
    VCR-GRPO: Verifier-Conditioned Recovery for GRPO.

    Recovers training signal from collapsed GRPO batches using:
    - SRR: Syntax Repair Recovery
    - VGP: Verifier-Guided Patch
    - PSE: Partial Success Extraction
    """

    def __init__(
        self,
        collapse_threshold: float = 0.01,
        use_srr: bool = True,
        use_vgp: bool = True,
        use_pse: bool = True,
        srr_weight: float = 0.3,
        vgp_weight: float = 0.4,
        pse_weight: float = 0.3,
    ):
        """
        Initialize VCR-GRPO.

        Args:
            collapse_threshold: Std threshold below which group is collapsed
            use_srr: Whether to use Syntax Repair Recovery
            use_vgp: Whether to use Verifier-Guided Patch
            use_pse: Whether to use Partial Success Extraction
            srr_weight: Weight for SRR contribution
            vgp_weight: Weight for VGP contribution
            pse_weight: Weight for PSE contribution
        """
        self.collapse_threshold = collapse_threshold
        self.use_srr = use_srr
        self.use_vgp = use_vgp
        self.use_pse = use_pse

        # Normalize weights
        total_weight = srr_weight + vgp_weight + pse_weight
        self.srr_weight = srr_weight / total_weight
        self.vgp_weight = vgp_weight / total_weight
        self.pse_weight = pse_weight / total_weight

        # Initialize operators
        if use_srr:
            self.srr = SyntaxRepairRecovery()
        if use_vgp:
            self.vgp = VerifierGuidedPatch()
        if use_pse:
            self.pse = PartialSuccessExtraction()

        # Statistics
        self.stats = RecoveryStats()

    def is_collapsed(self, rewards: torch.Tensor) -> bool:
        """Check if a group is collapsed (zero variance)."""
        return rewards.std().item() < self.collapse_threshold

    def compute_advantages(
        self,
        responses: List[str],
        reference: str,
        original_rewards: torch.Tensor,
        reward_fn,
    ) -> Tuple[torch.Tensor, Dict]:
        """
        Compute advantages with VCR recovery for collapsed groups.

        Args:
            responses: List of generated responses
            reference: Reference/ground truth
            original_rewards: Original reward tensor
            reward_fn: Function to compute reward(generated, reference)

        Returns:
            Tuple of (advantages, recovery_info)
        """
        self.stats.total_groups += 1

        # Check for collapse
        is_collapsed = self.is_collapsed(original_rewards)

        if not is_collapsed:
            # Normal GRPO: standard advantage computation
            mean_r = original_rewards.mean()
            std_r = original_rewards.std()
            advantages = (original_rewards - mean_r) / (std_r + 1e-8)

            return advantages, {
                "collapsed": False,
                "recovered": False,
                "method": "standard_grpo",
            }

        # Group is collapsed - apply VCR recovery
        self.stats.collapsed_groups += 1
        self.stats.original_zero_advantage += len(responses)

        # Store original rewards for stats
        self.stats.reward_before.extend(original_rewards.tolist())

        # Apply recovery operators
        recovered_rewards = self._apply_recovery(
            responses, reference, original_rewards, reward_fn
        )

        # Store recovered rewards for stats
        self.stats.reward_after.extend(recovered_rewards)

        # Check if recovery succeeded
        recovered_std = torch.tensor(recovered_rewards).std().item()
        if recovered_std > self.collapse_threshold:
            self.stats.recovered_groups += 1
            self.stats.recovered_nonzero_advantage += len(responses)

            # Compute advantages with recovered rewards
            recovered_tensor = torch.tensor(recovered_rewards, device=original_rewards.device)
            mean_r = recovered_tensor.mean()
            std_r = recovered_tensor.std()
            advantages = (recovered_tensor - mean_r) / (std_r + 1e-8)

            return advantages, {
                "collapsed": True,
                "recovered": True,
                "method": "vcr_recovery",
                "original_std": original_rewards.std().item(),
                "recovered_std": recovered_std,
            }
        else:
            # Recovery failed - return small non-zero advantages based on absolute reward
            # This provides some signal even when all samples are similar
            mean_r = original_rewards.mean()
            if mean_r > 0.5:
                # All correct - positive but small advantage
                advantages = torch.ones_like(original_rewards) * 0.1
            else:
                # All incorrect - use recovered rewards for ranking
                recovered_tensor = torch.tensor(recovered_rewards, device=original_rewards.device)
                # Rank-based advantage
                ranks = torch.argsort(torch.argsort(recovered_tensor, descending=True)).float()
                advantages = (1.0 - ranks / len(ranks)) * 0.2 - 0.1  # Range: [-0.1, 0.1]

            return advantages, {
                "collapsed": True,
                "recovered": False,
                "method": "rank_based_fallback",
            }

    def _apply_recovery(
        self,
        responses: List[str],
        reference: str,
        original_rewards: torch.Tensor,
        reward_fn,
    ) -> List[float]:
        """Apply all enabled recovery operators."""
        recovered_rewards = original_rewards.tolist()

        # Apply SRR
        if self.use_srr:
            srr_rewards = []
            for i, response in enumerate(responses):
                reward, repair_result = self.srr.compute_repair_reward(
                    response, reference, reward_fn
                )
                srr_rewards.append(reward)
                if repair_result.was_repaired:
                    self.stats.srr_repairs += 1
            recovered_rewards = [
                r * (1 - self.srr_weight) + srr * self.srr_weight
                for r, srr in zip(recovered_rewards, srr_rewards)
            ]

        # Apply VGP
        if self.use_vgp:
            patch_result = self.vgp.patch_group(
                responses, reference, original_rewards.tolist()
            )
            if patch_result.recovered_signal:
                self.stats.vgp_patches += 1
            recovered_rewards = [
                r * (1 - self.vgp_weight) + vgp * self.vgp_weight
                for r, vgp in zip(recovered_rewards, patch_result.patched_rewards)
            ]

        # Apply PSE
        if self.use_pse:
            pse_rewards, pse_results = self.pse.extract_group(
                responses, reference, original_rewards.tolist()
            )
            if any(r.extracted_successes for r in pse_results):
                self.stats.pse_extractions += 1
            recovered_rewards = [
                r * (1 - self.pse_weight) + pse * self.pse_weight
                for r, pse in zip(recovered_rewards, pse_rewards)
            ]

        return recovered_rewards

    def reset_stats(self):
        """Reset recovery statistics."""
        self.stats = RecoveryStats()


def compute_tool_calling_reward(generated: str, reference: str) -> float:
    """
    Fine-grained reward for tool calling (ToolRL-inspired).

    5-component scoring produces natural within-group variance,
    reducing collapse AND giving VCR-GRPO better recovery signal.

    Components (sum to 1.0):
      - format_score  (0.10): valid tool-call syntax (parens, structure)
      - tool_score    (0.30): correct API/function name
      - param_names   (0.20): correct parameter names present
      - param_values  (0.25): correct parameter values
      - exact_bonus   (0.15): exact match bonus

    Inspired by: ToolRL (Qian et al., arXiv:2504.13958)
    """
    pattern = r"(\w+_?\w*)\((.*?)\)"

    gen_match = re.search(pattern, generated)
    ref_match = re.search(pattern, reference)

    # --- Component 1: Format score (0.10) ---
    # Check if output has valid tool-call-like structure
    format_score = 0.0
    if gen_match:
        format_score = 0.06  # has function_name(...)
        if "=" in generated:
            format_score = 0.08  # has keyword args
        if gen_match.group(2).strip():
            format_score = 0.10  # has non-empty args

    if not ref_match:
        return format_score

    if not gen_match:
        return 0.0

    gen_api = gen_match.group(1)
    ref_api = ref_match.group(1)

    # --- Component 2: Tool/API name score (0.30) ---
    tool_score = 0.0
    if gen_api == ref_api:
        tool_score = 0.30
    elif gen_api.lower() == ref_api.lower():
        tool_score = 0.20  # case-insensitive partial credit
    elif any(part in gen_api.lower() for part in ref_api.lower().split("_")):
        tool_score = 0.10  # partial name match (e.g., "weather" in "weather_api")

    # --- Parse parameters ---
    def parse_params(s):
        params = {}
        for m in re.finditer(r"(\w+)\s*=\s*['\"]?([^'\"=,\)]+)['\"]?", s):
            params[m.group(1).strip()] = m.group(2).strip().strip("'\"")
        return params

    gen_params = parse_params(gen_match.group(2))
    ref_params = parse_params(ref_match.group(2))

    # --- Component 3: Parameter names score (0.20) ---
    param_name_score = 0.0
    if not ref_params:
        param_name_score = 0.20  # no params expected, full credit
    else:
        correct_names = sum(1 for k in ref_params if k in gen_params)
        param_name_score = 0.20 * (correct_names / len(ref_params))

    # --- Component 4: Parameter values score (0.25) ---
    param_value_score = 0.0
    if not ref_params:
        param_value_score = 0.25
    else:
        value_matches = 0
        partial_matches = 0
        for k, v in ref_params.items():
            gen_v = gen_params.get(k, "")
            if gen_v == v:
                value_matches += 1
            elif gen_v.lower() == v.lower():
                partial_matches += 0.7  # case-insensitive partial
            elif gen_v and (gen_v in v or v in gen_v):
                partial_matches += 0.4  # substring partial
        param_value_score = 0.25 * ((value_matches + partial_matches) / len(ref_params))

    # --- Component 5: Exact match bonus (0.15) ---
    exact_bonus = 0.0
    gen_clean = re.sub(r'\s+', '', generated.strip())
    ref_clean = re.sub(r'\s+', '', reference.strip())
    if gen_clean == ref_clean:
        exact_bonus = 0.15

    total = format_score + tool_score + param_name_score + param_value_score + exact_bonus
    return min(total, 1.0)
