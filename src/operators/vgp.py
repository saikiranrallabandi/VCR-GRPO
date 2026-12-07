"""
Verifier-Guided Patch (VGP)
============================
Uses partial verification to guide reward computation.

When all samples in a group fail, VGP analyzes WHY they failed
and provides gradient signal based on partial correctness.

Verification levels:
1. API Selection - Did it pick the right tool?
2. Parameter Names - Did it use correct parameter names?
3. Parameter Values - Are parameter values close to correct?
4. Format Compliance - Is the output well-formed?
"""

import re
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass, field
from difflib import SequenceMatcher


@dataclass
class VerificationResult:
    """Result of multi-level verification."""
    api_correct: bool
    api_score: float  # 0.0 to 1.0

    param_names_correct: List[str]
    param_names_score: float

    param_values_correct: Dict[str, bool]
    param_values_score: float

    format_valid: bool
    format_score: float

    total_score: float
    feedback: str


@dataclass
class PatchResult:
    """Result of applying VGP to a collapsed group."""
    original_rewards: List[float]
    patched_rewards: List[float]
    verifications: List[VerificationResult]
    recovered_signal: bool
    advantage_boost: float


class VerifierGuidedPatch:
    """
    Verifier-Guided Patch operator.

    Provides fine-grained verification to recover signal from failed samples.
    """

    # Weights for different verification levels
    WEIGHTS = {
        "api": 0.4,        # Correct tool selection
        "param_names": 0.2, # Correct parameter names
        "param_values": 0.3, # Correct parameter values
        "format": 0.1,      # Well-formed output
    }

    def __init__(self, weights: Optional[Dict[str, float]] = None):
        self.weights = weights or self.WEIGHTS

    def verify(self, generated: str, reference: str) -> VerificationResult:
        """
        Perform multi-level verification.

        Args:
            generated: Generated API call
            reference: Reference/ground truth API call

        Returns:
            VerificationResult with detailed scores
        """
        # Parse both calls
        gen_parsed = self._parse_api_call(generated)
        ref_parsed = self._parse_api_call(reference)

        # Level 1: API Selection
        api_correct = gen_parsed["api"] == ref_parsed["api"]
        api_score = 1.0 if api_correct else self._api_similarity(
            gen_parsed["api"], ref_parsed["api"]
        )

        # Level 2: Parameter Names
        gen_params = set(gen_parsed["params"].keys())
        ref_params = set(ref_parsed["params"].keys())
        correct_names = list(gen_params & ref_params)
        param_names_score = len(correct_names) / max(len(ref_params), 1)

        # Level 3: Parameter Values
        param_values_correct = {}
        value_scores = []
        for param in ref_params:
            if param in gen_parsed["params"]:
                gen_val = str(gen_parsed["params"][param]).lower().strip("'\"")
                ref_val = str(ref_parsed["params"][param]).lower().strip("'\"")
                is_correct = gen_val == ref_val
                param_values_correct[param] = is_correct
                # Partial credit for similar values
                if is_correct:
                    value_scores.append(1.0)
                else:
                    similarity = SequenceMatcher(None, gen_val, ref_val).ratio()
                    value_scores.append(similarity * 0.5)  # Half credit for similar
            else:
                param_values_correct[param] = False
                value_scores.append(0.0)

        param_values_score = sum(value_scores) / max(len(value_scores), 1)

        # Level 4: Format Compliance
        format_valid = gen_parsed["valid"]
        format_score = 1.0 if format_valid else 0.5 if gen_parsed["api"] else 0.0

        # Compute total score
        total_score = (
            self.weights["api"] * api_score +
            self.weights["param_names"] * param_names_score +
            self.weights["param_values"] * param_values_score +
            self.weights["format"] * format_score
        )

        # Generate feedback
        feedback = self._generate_feedback(
            api_correct, correct_names, param_values_correct, format_valid
        )

        return VerificationResult(
            api_correct=api_correct,
            api_score=api_score,
            param_names_correct=correct_names,
            param_names_score=param_names_score,
            param_values_correct=param_values_correct,
            param_values_score=param_values_score,
            format_valid=format_valid,
            format_score=format_score,
            total_score=total_score,
            feedback=feedback,
        )

    def patch_group(
        self,
        responses: List[str],
        reference: str,
        original_rewards: List[float],
    ) -> PatchResult:
        """
        Apply VGP to a group of responses.

        Args:
            responses: List of generated responses
            reference: Reference/ground truth
            original_rewards: Original binary rewards

        Returns:
            PatchResult with patched rewards and verification details
        """
        verifications = []
        patched_rewards = []

        for response, orig_reward in zip(responses, original_rewards):
            verification = self.verify(response, reference)
            verifications.append(verification)

            # Use verification score as patched reward
            # Scale to be in similar range as original rewards
            patched_reward = verification.total_score
            patched_rewards.append(patched_reward)

        # Check if we recovered signal
        orig_std = self._compute_std(original_rewards)
        patched_std = self._compute_std(patched_rewards)
        recovered_signal = patched_std > orig_std + 0.01

        # Compute advantage boost (how much variance we added)
        advantage_boost = patched_std - orig_std

        return PatchResult(
            original_rewards=original_rewards,
            patched_rewards=patched_rewards,
            verifications=verifications,
            recovered_signal=recovered_signal,
            advantage_boost=advantage_boost,
        )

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
            api_pattern = r"(\w+_api|\w+_?\w*api)"
            api_match = re.search(api_pattern, text, re.IGNORECASE)
            if api_match:
                result["api"] = api_match.group(1).lower()

        return result

    def _api_similarity(self, gen_api: Optional[str], ref_api: Optional[str]) -> float:
        """Compute similarity between API names."""
        if gen_api is None or ref_api is None:
            return 0.0
        return SequenceMatcher(None, gen_api.lower(), ref_api.lower()).ratio()

    def _compute_std(self, values: List[float]) -> float:
        """Compute standard deviation."""
        if len(values) < 2:
            return 0.0
        mean = sum(values) / len(values)
        variance = sum((x - mean) ** 2 for x in values) / len(values)
        return variance ** 0.5

    def _generate_feedback(
        self,
        api_correct: bool,
        correct_params: List[str],
        param_values: Dict[str, bool],
        format_valid: bool
    ) -> str:
        """Generate human-readable feedback."""
        parts = []

        if api_correct:
            parts.append("API: correct")
        else:
            parts.append("API: wrong")

        if correct_params:
            parts.append(f"Params: {len(correct_params)} correct")

        correct_values = sum(param_values.values())
        total_values = len(param_values)
        if total_values > 0:
            parts.append(f"Values: {correct_values}/{total_values}")

        if format_valid:
            parts.append("Format: valid")
        else:
            parts.append("Format: invalid")

        return ", ".join(parts)
