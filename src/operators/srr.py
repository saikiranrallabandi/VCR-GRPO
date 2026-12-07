"""
Syntax Repair Recovery (SRR)
=============================
Recovers training signal by repairing malformed API calls.

When a generated response has the right intent but wrong syntax,
SRR attempts to repair it and compute a partial reward.

Examples:
- "weather_api location='NYC'" -> "weather_api(location='NYC')"
- "search_api(query=test" -> "search_api(query='test')"
- "calculator 5+3" -> "calculator(expression='5+3')"
"""

import re
from typing import Tuple, Optional, List
from dataclasses import dataclass


@dataclass
class RepairResult:
    """Result of a syntax repair attempt."""
    original: str
    repaired: str
    was_repaired: bool
    repair_type: str  # 'parentheses', 'quotes', 'structure', 'none'
    confidence: float  # 0.0 to 1.0


class SyntaxRepairRecovery:
    """
    Syntax Repair Recovery operator.

    Attempts to repair malformed API calls to recover training signal.
    """

    # Known API names for tool-calling
    KNOWN_APIS = [
        "search_api", "weather_api", "calculator", "translate_api",
        "stock_api", "email_api", "calendar_api", "news_api",
        "maps_api", "database_api"
    ]

    def __init__(self, known_apis: Optional[List[str]] = None):
        self.known_apis = known_apis or self.KNOWN_APIS
        self.api_pattern = "|".join(re.escape(api) for api in self.known_apis)

    def repair(self, text: str) -> RepairResult:
        """
        Attempt to repair a malformed API call.

        Args:
            text: The generated text to repair

        Returns:
            RepairResult with repaired text and metadata
        """
        original = text.strip()

        # Try each repair strategy in order
        repairs = [
            self._repair_missing_parentheses,
            self._repair_missing_quotes,
            self._repair_structure,
            self._repair_spacing,
        ]

        for repair_fn in repairs:
            result = repair_fn(original)
            if result.was_repaired:
                return result

        return RepairResult(
            original=original,
            repaired=original,
            was_repaired=False,
            repair_type="none",
            confidence=0.0
        )

    def _repair_missing_parentheses(self, text: str) -> RepairResult:
        """Fix missing parentheses around arguments."""
        # Pattern: api_name param=value (missing parens)
        pattern = rf"({self.api_pattern})\s+(\w+\s*=)"
        match = re.search(pattern, text)

        if match:
            api_name = match.group(1)
            # Extract everything after api name as arguments
            after_api = text[match.end(1):].strip()

            # Add parentheses
            if not after_api.startswith("("):
                after_api = "(" + after_api
            if not after_api.endswith(")"):
                after_api = after_api + ")"

            repaired = api_name + after_api
            return RepairResult(
                original=text,
                repaired=repaired,
                was_repaired=True,
                repair_type="parentheses",
                confidence=0.8
            )

        # Pattern: api_name(args without closing paren
        pattern = rf"({self.api_pattern})\(([^)]+)$"
        match = re.search(pattern, text)
        if match:
            repaired = text + ")"
            return RepairResult(
                original=text,
                repaired=repaired,
                was_repaired=True,
                repair_type="parentheses",
                confidence=0.9
            )

        return RepairResult(text, text, False, "none", 0.0)

    def _repair_missing_quotes(self, text: str) -> RepairResult:
        """Fix missing quotes around string values."""
        # Pattern: param=value without quotes (where value has spaces or is clearly a string)
        pattern = rf"({self.api_pattern})\(([^)]*)\)"
        match = re.search(pattern, text)

        if match:
            api_name = match.group(1)
            args_str = match.group(2)

            # Find unquoted string values
            # param=value where value doesn't start with ' or "
            param_pattern = r"(\w+)\s*=\s*([^'\"=,][^,)]*)"

            def quote_value(m):
                param = m.group(1)
                value = m.group(2).strip()
                # Don't quote numbers
                if value.replace(".", "").replace("-", "").isdigit():
                    return f"{param}={value}"
                return f"{param}='{value}'"

            new_args = re.sub(param_pattern, quote_value, args_str)

            if new_args != args_str:
                repaired = f"{api_name}({new_args})"
                return RepairResult(
                    original=text,
                    repaired=repaired,
                    was_repaired=True,
                    repair_type="quotes",
                    confidence=0.7
                )

        return RepairResult(text, text, False, "none", 0.0)

    def _repair_structure(self, text: str) -> RepairResult:
        """Fix structural issues like api_name value instead of api_name(param=value)."""
        # Pattern: api_name followed by bare value (no param=)
        pattern = rf"({self.api_pattern})\s+([^(=]+)$"
        match = re.search(pattern, text)

        if match:
            api_name = match.group(1)
            value = match.group(2).strip()

            # Infer parameter name based on API
            param_map = {
                "search_api": "query",
                "weather_api": "location",
                "calculator": "expression",
                "translate_api": "text",
                "stock_api": "symbol",
                "news_api": "topic",
            }

            param = param_map.get(api_name, "input")
            repaired = f"{api_name}({param}='{value}')"

            return RepairResult(
                original=text,
                repaired=repaired,
                was_repaired=True,
                repair_type="structure",
                confidence=0.6
            )

        return RepairResult(text, text, False, "none", 0.0)

    def _repair_spacing(self, text: str) -> RepairResult:
        """Fix spacing issues around operators."""
        original = text

        # Normalize spaces around =
        text = re.sub(r"\s*=\s*", "=", text)

        # Normalize spaces around ,
        text = re.sub(r"\s*,\s*", ", ", text)

        if text != original:
            return RepairResult(
                original=original,
                repaired=text,
                was_repaired=True,
                repair_type="spacing",
                confidence=0.95
            )

        return RepairResult(text, text, False, "none", 0.0)

    def compute_repair_reward(
        self,
        generated: str,
        reference: str,
        base_reward_fn
    ) -> Tuple[float, RepairResult]:
        """
        Compute reward after attempting repair.

        Args:
            generated: The generated text
            reference: The reference/ground truth
            base_reward_fn: Function to compute reward(generated, reference)

        Returns:
            Tuple of (reward, repair_result)
        """
        # First compute base reward
        base_reward = base_reward_fn(generated, reference)

        # If base reward is already good, no need to repair
        if base_reward > 0.5:
            return base_reward, RepairResult(generated, generated, False, "none", 1.0)

        # Attempt repair
        repair_result = self.repair(generated)

        if repair_result.was_repaired:
            # Compute reward on repaired text
            repaired_reward = base_reward_fn(repair_result.repaired, reference)

            # Scale by confidence
            final_reward = repaired_reward * repair_result.confidence

            # Return the higher of base or repaired reward
            if final_reward > base_reward:
                return final_reward, repair_result

        return base_reward, repair_result
