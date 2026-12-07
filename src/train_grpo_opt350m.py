"""
OPT-350M GRPO Training for ToolBench
=====================================
GRPO (Group Relative Policy Optimization) with collapse detection.

This script:
1. Trains OPT-350M with GRPO on ToolBench
2. Measures zero-reward collapse frequency
3. Logs collapse patterns for VCR-GRPO development

Usage:
    python src/train_grpo_opt350m.py --local

    # Or with Modal (cloud GPU):
    modal run src/train_grpo_opt350m.py
"""

import os
import json
import random
from dataclasses import dataclass, field
from typing import List, Dict, Optional, Tuple
from collections import deque

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import LoraConfig, get_peft_model
from datasets import Dataset
from tqdm import tqdm


# =============================================================================
# Configuration
# =============================================================================

@dataclass
class GRPOConfig:
    """GRPO training configuration."""
    # Model
    model_name: str = "facebook/opt-350m"
    sft_model_path: Optional[str] = "./results/opt350m-sft"  # Start from SFT
    output_dir: str = "./results/opt350m-grpo"

    # GRPO params
    num_epochs: int = 1
    learning_rate: float = 1e-5
    group_size: int = 4  # G samples per prompt
    batch_size: int = 2  # Prompts per batch
    gradient_accumulation_steps: int = 4
    max_seq_length: int = 512
    max_new_tokens: int = 128

    # Advantage computation
    clip_ratio: float = 0.2  # PPO-style clipping
    kl_coef: float = 0.1  # KL penalty coefficient (β=0.1 per paper Table XIV)
    collapse_threshold: float = 0.01  # sigma < threshold = collapsed

    # LoRA (continue from SFT)
    use_lora: bool = True
    lora_r: int = 32
    lora_alpha: int = 64
    lora_dropout: float = 0.05

    # Data
    train_data_path: str = "data/toolbench_train.json"

    # Logging
    log_interval: int = 10
    save_interval: int = 100


@dataclass
class CollapseStats:
    """Track collapse statistics during training."""
    total_groups: int = 0
    collapsed_groups: int = 0
    all_correct_collapses: int = 0
    all_incorrect_collapses: int = 0

    # Per-step tracking
    collapse_history: List[float] = field(default_factory=list)
    reward_history: List[float] = field(default_factory=list)

    def update(self, rewards: torch.Tensor, threshold: float = 0.01):
        """Update stats based on group rewards."""
        mean_r = rewards.mean().item()
        std_r = rewards.std().item()

        self.total_groups += 1
        self.reward_history.append(mean_r)

        if std_r < threshold:
            self.collapsed_groups += 1
            if mean_r > 0.5:
                self.all_correct_collapses += 1
            else:
                self.all_incorrect_collapses += 1
            self.collapse_history.append(1.0)
            return True
        else:
            self.collapse_history.append(0.0)
            return False

    @property
    def collapse_rate(self) -> float:
        if self.total_groups == 0:
            return 0.0
        return self.collapsed_groups / self.total_groups * 100

    def summary(self) -> Dict:
        return {
            "total_groups": self.total_groups,
            "collapsed_groups": self.collapsed_groups,
            "collapse_rate": f"{self.collapse_rate:.2f}%",
            "all_correct_collapses": self.all_correct_collapses,
            "all_incorrect_collapses": self.all_incorrect_collapses,
            "avg_reward": sum(self.reward_history) / len(self.reward_history) if self.reward_history else 0,
        }


# =============================================================================
# Reward Function
# NOTE: Standalone copy for this script. Canonical version: src/vcr_grpo.py
# =============================================================================

def compute_tool_calling_reward(
    generated: str,
    reference: str,
) -> float:
    """
    Compute reward for tool calling task.

    Reward components:
    - Tool selection: Did it choose the right API?
    - Parameter accuracy: Are parameters correct?
    - Format: Is the output well-formed?
    """
    import re

    # Extract API calls
    pattern = r"(\w+_?\w*)\((.*?)\)"

    gen_match = re.search(pattern, generated)
    ref_match = re.search(pattern, reference)

    if not gen_match or not ref_match:
        # Format error
        return 0.0

    gen_api = gen_match.group(1)
    ref_api = ref_match.group(1)

    # Tool selection reward (0.5)
    tool_reward = 0.5 if gen_api == ref_api else 0.0

    # Parameter reward (0.5)
    def parse_params(params_str):
        params = {}
        param_pattern = r"(\w+)\s*=\s*['\"]?([^'\"=,]+)['\"]?"
        for match in re.finditer(param_pattern, params_str):
            params[match.group(1)] = match.group(2).strip()
        return params

    gen_params = parse_params(gen_match.group(2))
    ref_params = parse_params(ref_match.group(2))

    if not ref_params:
        param_reward = 0.5
    else:
        correct = sum(1 for k, v in ref_params.items()
                     if gen_params.get(k) == v)
        param_reward = 0.5 * (correct / len(ref_params))

    return tool_reward + param_reward


# =============================================================================
# GRPO Training
# =============================================================================

class GRPOTrainer:
    """GRPO Trainer with collapse detection."""

    def __init__(self, config: GRPOConfig):
        self.config = config
        self.collapse_stats = CollapseStats()

        # Load model
        self._load_model()

    def _load_model(self):
        """Load model (from SFT checkpoint if available)."""
        print(f"Loading model: {self.config.model_name}")

        # Load tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(self.config.model_name)
        self.tokenizer.pad_token = self.tokenizer.eos_token
        self.tokenizer.padding_side = "left"  # For generation

        # Check if SFT model exists
        if self.config.sft_model_path and os.path.exists(self.config.sft_model_path):
            print(f"Loading from SFT checkpoint: {self.config.sft_model_path}")
            # Check for LoRA adapter
            if os.path.exists(os.path.join(self.config.sft_model_path, "adapter_config.json")):
                base_model = AutoModelForCausalLM.from_pretrained(
                    self.config.model_name,
                    torch_dtype=torch.float16,
                    device_map="auto",
                )
                from peft import PeftModel
                self.model = PeftModel.from_pretrained(base_model, self.config.sft_model_path)
            else:
                self.model = AutoModelForCausalLM.from_pretrained(
                    self.config.sft_model_path,
                    torch_dtype=torch.float16,
                    device_map="auto",
                )
        else:
            print("No SFT checkpoint found, starting from base model")
            self.model = AutoModelForCausalLM.from_pretrained(
                self.config.model_name,
                torch_dtype=torch.float16,
                device_map="auto",
            )

            # Add LoRA if needed
            if self.config.use_lora:
                lora_config = LoraConfig(
                    r=self.config.lora_r,
                    lora_alpha=self.config.lora_alpha,
                    lora_dropout=self.config.lora_dropout,
                    target_modules=["q_proj", "v_proj", "k_proj", "out_proj"],  # OPT uses out_proj
                    bias="none",
                    task_type="CAUSAL_LM",
                )
                self.model = get_peft_model(self.model, lora_config)

        # Reference model for KL penalty (frozen)
        self.ref_model = AutoModelForCausalLM.from_pretrained(
            self.config.model_name,
            torch_dtype=torch.float16,
            device_map="auto",
        )
        self.ref_model.eval()
        for param in self.ref_model.parameters():
            param.requires_grad = False

    def format_prompt(self, example: Dict) -> str:
        """Format example into prompt."""
        instruction = example.get("instruction", "")
        input_text = example.get("input", "")

        if input_text:
            return f"""### Instruction:
{instruction}

### Input:
{input_text}

### Response:
"""
        return f"""### Instruction:
{instruction}

### Response:
"""

    def generate_group(self, prompt: str) -> List[str]:
        """Generate G responses for a prompt."""
        inputs = self.tokenizer(
            prompt,
            return_tensors="pt",
            truncation=True,
            max_length=self.config.max_seq_length - self.config.max_new_tokens,
        ).to(self.model.device)

        responses = []
        for _ in range(self.config.group_size):
            with torch.no_grad():
                outputs = self.model.generate(
                    **inputs,
                    max_new_tokens=self.config.max_new_tokens,
                    do_sample=True,
                    temperature=0.7,
                    top_p=0.9,
                    pad_token_id=self.tokenizer.eos_token_id,
                )
            response = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
            # Extract response part
            if "### Response:" in response:
                response = response.split("### Response:")[-1].strip()
            else:
                response = response[len(prompt):].strip()
            responses.append(response)

        return responses

    def compute_grpo_loss(
        self,
        prompt: str,
        responses: List[str],
        rewards: torch.Tensor,
    ) -> Tuple[torch.Tensor, Dict]:
        """
        Compute GRPO loss for a group.

        GRPO advantage: A_i = (r_i - mean(r)) / (std(r) + eps)
        """
        eps = 1e-8

        # Check for collapse
        mean_r = rewards.mean()
        std_r = rewards.std()

        is_collapsed = self.collapse_stats.update(rewards, self.config.collapse_threshold)

        if is_collapsed:
            # Zero advantage - this is the collapse problem!
            advantages = torch.zeros_like(rewards)
            collapse_info = {
                "collapsed": True,
                "mean_reward": mean_r.item(),
                "std_reward": std_r.item(),
            }
        else:
            # Normal GRPO advantage
            advantages = (rewards - mean_r) / (std_r + eps)
            collapse_info = {
                "collapsed": False,
                "mean_reward": mean_r.item(),
                "std_reward": std_r.item(),
            }

        # Compute policy gradient loss
        total_loss = torch.tensor(0.0, device=self.model.device)

        for i, (response, advantage) in enumerate(zip(responses, advantages)):
            if advantage.abs() < eps:
                continue  # Skip zero advantage (collapsed)

            # Full sequence: prompt + response
            full_text = prompt + response + self.tokenizer.eos_token
            inputs = self.tokenizer(
                full_text,
                return_tensors="pt",
                truncation=True,
                max_length=self.config.max_seq_length,
            ).to(self.model.device)
            input_ids = inputs["input_ids"]

            # Find prompt length for response-only masking
            prompt_ids = self.tokenizer(
                prompt, return_tensors="pt", truncation=True,
                max_length=self.config.max_seq_length,
            )["input_ids"]
            prompt_len = prompt_ids.shape[1]

            # Per-token log probs over response tokens only (not prompt)
            outputs = self.model(**inputs)
            logits = outputs.logits
            shift_logits = logits[:, :-1, :]
            shift_labels = input_ids[:, 1:]
            log_probs = torch.nn.functional.log_softmax(shift_logits, dim=-1)
            token_log_probs = log_probs.gather(2, shift_labels.unsqueeze(-1)).squeeze(-1)
            response_start = max(prompt_len - 1, 0)
            log_prob = token_log_probs[:, response_start:].sum()

            # Reference model log probs for KL penalty
            with torch.no_grad():
                ref_logits = self.ref_model(**inputs).logits
                ref_shift = ref_logits[:, :-1, :]
                ref_log_probs = torch.nn.functional.log_softmax(ref_shift, dim=-1)
                ref_token_lp = ref_log_probs.gather(2, shift_labels.unsqueeze(-1)).squeeze(-1)
                ref_log_prob = ref_token_lp[:, response_start:].sum()

            # KL penalty: β * (log π_θ - log π_ref) over response tokens
            kl_penalty = self.config.kl_coef * (log_prob - ref_log_prob)

            # GRPO loss: -advantage * log_prob + kl_penalty
            loss = -advantage * log_prob + kl_penalty
            total_loss += loss

        return total_loss / len(responses), collapse_info

    def train(self, train_data: List[Dict]):
        """Run GRPO training."""
        print("=" * 60)
        print("GRPO Training (with Collapse Detection)")
        print("=" * 60)

        optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=self.config.learning_rate,
        )

        self.model.train()

        # Training loop
        global_step = 0
        for epoch in range(self.config.num_epochs):
            print(f"\nEpoch {epoch + 1}/{self.config.num_epochs}")

            random.shuffle(train_data)

            pbar = tqdm(train_data, desc="Training")
            accumulated_loss = 0.0

            for i, example in enumerate(pbar):
                # Format prompt
                prompt = self.format_prompt(example)
                reference = example.get("output", "")

                # Generate group of responses
                responses = self.generate_group(prompt)

                # Compute rewards
                rewards = torch.tensor([
                    compute_tool_calling_reward(r, reference)
                    for r in responses
                ], device=self.model.device)

                # Compute GRPO loss
                loss, collapse_info = self.compute_grpo_loss(prompt, responses, rewards)

                # Backward
                loss = loss / self.config.gradient_accumulation_steps
                loss.backward()
                accumulated_loss += loss.item()

                # Update weights
                if (i + 1) % self.config.gradient_accumulation_steps == 0:
                    optimizer.step()
                    optimizer.zero_grad()
                    global_step += 1

                    # Log
                    if global_step % self.config.log_interval == 0:
                        pbar.set_postfix({
                            "loss": f"{accumulated_loss:.4f}",
                            "collapse_rate": f"{self.collapse_stats.collapse_rate:.1f}%",
                        })
                        accumulated_loss = 0.0

                    # Save checkpoint
                    if global_step % self.config.save_interval == 0:
                        self._save_checkpoint(global_step)

        # Final save
        self._save_checkpoint("final")

        # Print collapse stats
        print("\n" + "=" * 60)
        print("Collapse Statistics")
        print("=" * 60)
        for k, v in self.collapse_stats.summary().items():
            print(f"  {k}: {v}")
        print("=" * 60)

        # Save collapse stats
        stats_path = os.path.join(self.config.output_dir, "collapse_stats.json")
        with open(stats_path, 'w') as f:
            json.dump(self.collapse_stats.summary(), f, indent=2)
        print(f"\nCollapse stats saved to: {stats_path}")

        return self.collapse_stats

    def _save_checkpoint(self, step):
        """Save model checkpoint."""
        save_path = os.path.join(self.config.output_dir, f"checkpoint-{step}")
        os.makedirs(save_path, exist_ok=True)

        self.model.save_pretrained(save_path)
        self.tokenizer.save_pretrained(save_path)
        print(f"\nCheckpoint saved to: {save_path}")


# =============================================================================
# Main
# =============================================================================

def train_grpo_local(config: GRPOConfig):
    """Train GRPO locally."""
    # Load data
    print(f"Loading data from: {config.train_data_path}")
    if os.path.exists(config.train_data_path):
        with open(config.train_data_path, 'r') as f:
            train_data = json.load(f)
    else:
        print("No training data found. Run setup_toolbench.py first.")
        return None

    print(f"Loaded {len(train_data)} training examples")

    # Create trainer
    trainer = GRPOTrainer(config)

    # Train
    collapse_stats = trainer.train(train_data[:500])  # Limit for testing

    return collapse_stats


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Train OPT-350M with GRPO")
    parser.add_argument("--local", action="store_true", help="Run locally")
    parser.add_argument("--sft-model", type=str, default="./results/opt350m-sft",
                        help="Path to SFT model to start from")
    parser.add_argument("--output-dir", type=str, default="./results/opt350m-grpo",
                        help="Output directory")
    parser.add_argument("--group-size", type=int, default=4,
                        help="Number of samples per group (G)")

    args = parser.parse_args()

    config = GRPOConfig(
        sft_model_path=args.sft_model,
        output_dir=args.output_dir,
        group_size=args.group_size,
    )

    os.makedirs(config.output_dir, exist_ok=True)

    train_grpo_local(config)
