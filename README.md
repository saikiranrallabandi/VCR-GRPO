# VCR-GRPO: Recovering Training Signal from Zero-Reward Collapse in Small Language Models

**Author:** Saikiran Rallabandi, Independent Researcher (saikiran_rallabandi@tideon.ai)
**Model:** facebook/opt-350m (350M parameters)
**Domain:** ToolBench-style tool-calling tasks (10 API tools, synthetic data)
**Baseline:** Jhandi et al. (2024) -- 77.55% on ToolBench with SFT

---

## Problem

When training OPT-350M with GRPO, **43--67% of training batches produce zero gradient** because all samples in a group receive identical rewards. In standard GRPO, advantages are computed as:

```
A_i = (r_i - mu_G) / (sigma_G + epsilon)
```

When all rewards are equal, `sigma_G = 0` and every advantage collapses to zero. This wastes compute and stalls learning. The problem is significantly worse in small language models than in 7B+ models, where collapse rates are typically only 10--15%.

---

## Solution: VCR-GRPO

VCR-GRPO detects collapsed batches (`sigma_G < tau`, where `tau = 0.01`) and applies three recovery operators to extract meaningful training signal:

### 1. SRR -- Syntax Repair Recovery (`srr.py`)

Fixes malformed model outputs (missing quotes, unclosed parentheses, trailing commas) and re-scores the repaired completions. Many zero-reward samples fail only due to minor syntax errors rather than fundamental misunderstanding.

### 2. VGP -- Verifier-Guided Patch (`vgp.py`)

Applies multi-level verification scoring instead of binary pass/fail:

| Component | Weight |
|-----------|--------|
| Correct API selected | 0.4 |
| Parameter names correct | 0.2 |
| Parameter values correct | 0.3 |
| Output format valid | 0.1 |

### 3. PSE -- Partial Success Extraction (`pse.py`)

Extracts partial credit from failed samples by recognizing correct sub-components:

| Component | Credit |
|-----------|--------|
| Correct tool selected | 0.4 |
| Each correct param name | 0.1 |
| Each correct param value | 0.15 |

### Combined Operator Weights

| Operator | Weight |
|----------|--------|
| SRR | 0.3 |
| VGP | 0.4 |
| PSE | 0.3 |

---

## Training Configuration

| Parameter | Value |
|-----------|-------|
| Base model | facebook/opt-350m |
| LoRA rank (r) | 32 |
| LoRA alpha | 64 |
| GRPO steps | 500 |
| Group size (G) | 4 |
| Collapse threshold (tau) | 0.01 |
| Hardware | NVIDIA A100 (80GB) via Modal |

---

## Key Results

- **83.5%** recovery of negatively collapsed batches
- **VGP drives 80.2%** of recovery on its own
- **15--20% overhead** compared to MURPHY's 100%

---

## Directory Structure

```
advantage-recovery-grpo/
├── README.md
├── RESEARCH_PLAN.md
├── src/
│   ├── vcr_grpo.py              # Main VCR-GRPO algorithm
│   ├── train_grpo_opt350m.py    # GRPO training script
│   ├── train_sft_opt350m.py     # SFT training script
│   ├── evaluate_toolbench.py    # Evaluation script
│   └── operators/
│       ├── srr.py               # Syntax Repair Recovery
│       ├── vgp.py               # Verifier-Guided Patch
│       └── pse.py               # Partial Success Extraction
├── modal_modules/               # Modal cloud training
│   ├── config.py
│   ├── training.py
│   ├── rewards.py
│   ├── data.py
│   └── evaluation.py
├── modal_app.py                 # Modal entrypoint
├── scripts/
│   └── setup_toolbench.py       # Data generation
├── data/
│   ├── toolbench_train.json     # Training data
│   └── toolbench_eval.json      # Evaluation data
├── paper/
│   └── vcr_grpo.tex
└── run.sh
```

---

## Quick Start

```bash
# Install dependencies
pip install -r requirements.txt

# Generate synthetic ToolBench data
python scripts/setup_toolbench.py

# Train SFT baseline
modal run modal_app.py::train_sft

# Train vanilla GRPO
modal run modal_app.py::train_grpo

# Train VCR-GRPO
modal run modal_app.py::train_vcr_grpo
```

---

## Citation

```bibtex
@article{rallabandi2026vcrgrpo,
  title={VCR-GRPO: Recovering Training Signal from Zero-Reward Collapse in Small Language Models},
  author={Rallabandi, Saikiran},
  year={2026}
}
```

---

## References

1. Shao et al. "DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models." arXiv:2402.03300, 2024.
2. Jhandi et al. "Small Language Models for Efficient Agentic Tool Calling." 2024.

---

**GitHub:** [github.com/saikiranrallabandi/vcr-grpo](https://github.com/saikiranrallabandi/vcr-grpo)
**License:** MIT
