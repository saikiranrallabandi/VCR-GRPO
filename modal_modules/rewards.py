"""
Reward Functions Module (DEPRECATED)
=====================================
Reward computation for tool-calling tasks.

DEPRECATED: This module is superseded by modal_app.py and src/vcr_grpo.py.
The canonical implementation lives in src/vcr_grpo.py::compute_tool_calling_reward.
Do not use this module for new experiments.
"""

import re


def compute_tool_calling_reward(generated: str, reference: str) -> float:
    """
    Compute reward for tool calling task.

    Args:
        generated: Model-generated output
        reference: Ground truth output

    Returns:
        Reward score between 0 and 1
    """
    pattern = r"(\w+_?\w*)\((.*?)\)"

    gen_match = re.search(pattern, generated)
    ref_match = re.search(pattern, reference)

    if not gen_match or not ref_match:
        return 0.0

    gen_api = gen_match.group(1)
    ref_api = ref_match.group(1)

    # Tool selection (0.5)
    tool_reward = 0.5 if gen_api == ref_api else 0.0

    # Parameter matching (0.5)
    def parse_params(s):
        params = {}
        for m in re.finditer(r"(\w+)\s*=\s*['\"]?([^'\"=,]+)['\"]?", s):
            params[m.group(1)] = m.group(2).strip()
        return params

    gen_params = parse_params(gen_match.group(2))
    ref_params = parse_params(ref_match.group(2))

    if not ref_params:
        param_reward = 0.5
    else:
        correct = sum(1 for k, v in ref_params.items() if gen_params.get(k) == v)
        param_reward = 0.5 * (correct / len(ref_params))

    return tool_reward + param_reward


def compute_partial_rewards(generated: str, reference: str) -> dict:
    """
    Compute partial rewards for VCR-GRPO recovery operators.

    Returns:
        Dictionary with component scores
    """
    pattern = r"(\w+_?\w*)\((.*?)\)"

    gen_match = re.search(pattern, generated)
    ref_match = re.search(pattern, reference)

    result = {
        "tool_correct": 0.0,
        "params_correct": 0.0,
        "format_valid": 0.0,
        "total": 0.0,
    }

    # Check format validity
    if gen_match:
        result["format_valid"] = 0.1

    if not gen_match or not ref_match:
        result["total"] = result["format_valid"]
        return result

    gen_api = gen_match.group(1)
    ref_api = ref_match.group(1)

    # Tool selection
    if gen_api == ref_api:
        result["tool_correct"] = 0.4

    # Parameter matching
    def parse_params(s):
        params = {}
        for m in re.finditer(r"(\w+)\s*=\s*['\"]?([^'\"=,]+)['\"]?", s):
            params[m.group(1)] = m.group(2).strip()
        return params

    gen_params = parse_params(gen_match.group(2))
    ref_params = parse_params(ref_match.group(2))

    if ref_params:
        correct = sum(1 for k, v in ref_params.items() if gen_params.get(k) == v)
        result["params_correct"] = 0.5 * (correct / len(ref_params))
    else:
        result["params_correct"] = 0.5

    result["total"] = sum([
        result["tool_correct"],
        result["params_correct"],
        result["format_valid"],
    ])

    return result


def is_collapsed(rewards: list, threshold: float = 0.01) -> bool:
    """Check if a group of rewards has collapsed (zero variance)."""
    import torch
    rewards_tensor = torch.tensor(rewards)
    return rewards_tensor.std().item() < threshold


def get_collapse_type(rewards: list) -> str:
    """Determine the type of collapse (positive/negative/none)."""
    import torch
    rewards_tensor = torch.tensor(rewards)

    if rewards_tensor.std().item() >= 0.01:
        return "none"

    mean_reward = rewards_tensor.mean().item()
    if mean_reward > 0.5:
        return "positive"  # All correct
    else:
        return "negative"  # All incorrect
