"""
VCR-GRPO Recovery Operators
============================
Operators for recovering training signal from collapsed GRPO batches.

Operators:
- SRR: Syntax Repair Recovery - fixes malformed API calls
- VGP: Verifier-Guided Patch - uses partial matches for signal
- PSE: Partial Success Extraction - extracts correct components
"""

from .srr import SyntaxRepairRecovery
from .vgp import VerifierGuidedPatch
from .pse import PartialSuccessExtraction

__all__ = [
    "SyntaxRepairRecovery",
    "VerifierGuidedPatch",
    "PartialSuccessExtraction",
]
