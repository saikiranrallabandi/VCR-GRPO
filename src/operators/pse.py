"""
Partial Success Extraction (PSE)
=================================
Extracts partial successes from failed samples to provide gradient signal.

When a sample fails overall, PSE identifies what parts were correct
and provides reward signal for those components.

Components:
1. Tool Selection Success - Right tool, wrong params
2. Parameter Subset Success - Some params correct
3. Value Approximation Success - Values close but not exact
"""

import re
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass
from difflib import SequenceMatcher


@dataclass
class PartialSuccess:
    """Represents a partial success extracted from a failed sample."""
    component: str  # 'tool', 'param_name', 'param_value'
    description: str
    reward_contribution: float
    confidence: float


@dataclass
class ExtractionResult:
    """Result of partial success extraction."""
    original_reward: float
    extracted_successes: List[PartialSuccess]
    total_partial_reward: float
    recovery_ratio: float  # How much reward was recovered


class PartialSuccessExtraction:
    """
    Partial Success Extraction operator.

    Extracts partial successes from failed samples to provide learning signal.
    """

    # Reward contributions for different partial successes
    CONTRIBUTIONS = {
        "tool_correct": 0.4,
        "param_name_correct": 0.1,  # Per parameter
        "param_value_similar": 0.15,  # Per parameter
        "format_partial": 0.05,
    }

    def __init__(self, contributions: Optional[Dict[str, float]] = None):
        self.contributions = contributions or self.CONTRIBUTIONS

    def extract(
        self,
        generated: str,
        reference: str,
        original_reward: float = 0.0
    ) -> ExtractionResult:
        """
        Extract partial successes from a failed sample.

        Args:
            generated: Generated API call
            reference: Reference/ground truth
            original_reward: Original reward (usually 0 for failed samples)

        Returns:
            ExtractionResult with extracted partial successes
        """
        successes = []

        # Parse both calls
        gen_parsed = self._parse_api_call(generated)
        ref_parsed = self._parse_api_call(reference)

        # 1. Check tool selection
        if gen_parsed["api"] and ref_parsed["api"]:
            if gen_parsed["api"] == ref_parsed["api"]:
                successes.append(PartialSuccess(
                    component="tool",
                    description=f"Correct tool: {gen_parsed['api']}",
                    reward_contribution=self.contributions["tool_correct"],
                    confidence=1.0
                ))
            else:
                # Check if similar tool (typo or variation)
                similarity = SequenceMatcher(
                    None,
                    gen_parsed["api"].lower(),
                    ref_parsed["api"].lower()
                ).ratio()
                if similarity > 0.7:
                    successes.append(PartialSuccess(
                        component="tool",
                        description=f"Similar tool: {gen_parsed['api']} ≈ {ref_parsed['api']}",
                        reward_contribution=self.contributions["tool_correct"] * similarity,
                        confidence=similarity
                    ))

        # 2. Check parameter names
        gen_params = set(gen_parsed["params"].keys())
        ref_params = set(ref_parsed["params"].keys())
        correct_param_names = gen_params & ref_params

        for param in correct_param_names:
            successes.append(PartialSuccess(
                component="param_name",
                description=f"Correct param name: {param}",
                reward_contribution=self.contributions["param_name_correct"],
                confidence=1.0
            ))

        # 3. Check parameter values
        for param in correct_param_names:
            gen_val = str(gen_parsed["params"][param]).lower().strip("'\"")
            ref_val = str(ref_parsed["params"][param]).lower().strip("'\"")

            if gen_val == ref_val:
                # Exact match
                successes.append(PartialSuccess(
                    component="param_value",
                    description=f"Exact value: {param}={gen_val}",
                    reward_contribution=self.contributions["param_value_similar"],
                    confidence=1.0
                ))
            else:
                # Check similarity
                similarity = self._value_similarity(gen_val, ref_val)
                if similarity > 0.5:
                    successes.append(PartialSuccess(
                        component="param_value",
                        description=f"Similar value: {param}={gen_val} ≈ {ref_val}",
                        reward_contribution=self.contributions["param_value_similar"] * similarity,
                        confidence=similarity
                    ))

        # 4. Check format
        if gen_parsed["valid"]:
            successes.append(PartialSuccess(
                component="format",
                description="Valid API call format",
                reward_contribution=self.contributions["format_partial"],
                confidence=1.0
            ))

        # Compute total partial reward
        total_partial = sum(s.reward_contribution for s in successes)

        # Cap at 1.0
        total_partial = min(total_partial, 1.0)

        # Compute recovery ratio
        if original_reward < 0.01:  # Was essentially zero
            recovery_ratio = total_partial
        else:
            recovery_ratio = (total_partial - original_reward) / max(1.0 - original_reward, 0.01)

        return ExtractionResult(
            original_reward=original_reward,
            extracted_successes=successes,
            total_partial_reward=total_partial,
            recovery_ratio=recovery_ratio
        )

    def extract_group(
        self,
        responses: List[str],
        reference: str,
        original_rewards: List[float]
    ) -> Tuple[List[float], List[ExtractionResult]]:
        """
        Extract partial successes from a group of responses.

        Args:
            responses: List of generated responses
            reference: Reference/ground truth
            original_rewards: Original rewards for each response

        Returns:
            Tuple of (new_rewards, extraction_results)
        """
        new_rewards = []
        results = []

        for response, orig_reward in zip(responses, original_rewards):
            result = self.extract(response, reference, orig_reward)
            results.append(result)

            # Use partial reward if better than original
            new_reward = max(orig_reward, result.total_partial_reward)
            new_rewards.append(new_reward)

        return new_rewards, results

    def _parse_api_call(self, text: str) -> Dict:
        """Parse an API call into components."""
        result = {"api": None, "params": {}, "valid": False}

        # Pattern: api_name(param1=value1, param2=value2)
        pattern = r"(\w+_?\w*)\(([^)]*)\)"
        match = re.search(pattern, text)

        if match:
            result["api"] = match.group(1)
            result["valid"] = True

            # Parse parameters
            params_str = match.group(2)
            param_pattern = r"(\w+)\s*=\s*['\"]?([^'\"=,]+)['\"]?"
            for param_match in re.finditer(param_pattern, params_str):
                result["params"][param_match.group(1)] = param_match.group(2).strip()
        else:
            # Try to extract just the API name
            api_pattern = r"(\w+_api)"
            api_match = re.search(api_pattern, text, re.IGNORECASE)
            if api_match:
                result["api"] = api_match.group(1).lower()

        return result

    def _value_similarity(self, val1: str, val2: str) -> float:
        """Compute similarity between two values."""
        # Direct string similarity
        str_sim = SequenceMatcher(None, val1, val2).ratio()

        # Check for containment
        if val1 in val2 or val2 in val1:
            containment = len(min(val1, val2, key=len)) / len(max(val1, val2, key=len))
            str_sim = max(str_sim, containment)

        # Check for numeric similarity
        try:
            num1 = float(val1.replace(",", ""))
            num2 = float(val2.replace(",", ""))
            if num2 != 0:
                num_sim = 1.0 - min(abs(num1 - num2) / abs(num2), 1.0)
                str_sim = max(str_sim, num_sim)
        except ValueError:
            pass

        return str_sim
