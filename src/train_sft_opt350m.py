"""
OPT-350M SFT Training for ToolBench
====================================
Replicates Jhandi et al. (2024) baseline: 77.55% on ToolBench

Usage:
    python src/train_sft_opt350m.py

    # Or with Modal (cloud GPU):
    modal run src/train_sft_opt350m.py
"""

import os
import json
from dataclasses import dataclass
from typing import Optional

# Check if running on Modal
try:
    import modal
    MODAL_AVAILABLE = True
except ImportError:
    MODAL_AVAILABLE = False


@dataclass
class TrainingConfig:
    """Training configuration matching Jhandi et al."""
    model_name: str = "facebook/opt-350m"
    output_dir: str = "./results/opt350m-sft"

    # Training params (from Jhandi paper)
    num_epochs: int = 1  # Single epoch as per paper
    learning_rate: float = 2e-5
    batch_size: int = 4
    gradient_accumulation_steps: int = 8
    max_seq_length: int = 512

    # LoRA params for efficiency
    use_lora: bool = True
    lora_r: int = 32
    lora_alpha: int = 64
    lora_dropout: float = 0.05

    # Data
    train_data_path: str = "data/toolbench_train.json"
    eval_data_path: str = "data/toolbench_eval.json"


def load_toolbench_data(data_path: str):
    """
    Load ToolBench data in Alpaca format.

    Expected format:
    {
        "instruction": "Call the weather API to get temperature",
        "input": "Location: New York",
        "output": "api_call(weather_api, {location: 'New York'})"
    }
    """
    if os.path.exists(data_path):
        with open(data_path, 'r') as f:
            return json.load(f)
    else:
        print(f"Warning: {data_path} not found. Using placeholder data.")
        # Placeholder for testing
        return [
            {
                "instruction": "Call the search API to find restaurants",
                "input": "Query: Italian restaurants in San Francisco",
                "output": "api_call(search_api, {query: 'Italian restaurants', location: 'San Francisco'})"
            }
        ] * 100  # Placeholder


def format_prompt(example: dict) -> str:
    """Format example into prompt for training."""
    instruction = example.get("instruction", "")
    input_text = example.get("input", "")

    if input_text:
        prompt = f"""### Instruction:
{instruction}

### Input:
{input_text}

### Response:
"""
    else:
        prompt = f"""### Instruction:
{instruction}

### Response:
"""
    return prompt


def train_local(config: TrainingConfig):
    """Train OPT-350M locally with SFT."""
    import torch
    from transformers import (
        AutoModelForCausalLM,
        AutoTokenizer,
        TrainingArguments,
    )
    from peft import LoraConfig, get_peft_model
    from trl import SFTTrainer
    from datasets import Dataset

    print("=" * 60)
    print("OPT-350M SFT Training (Replicating Jhandi et al.)")
    print("=" * 60)

    # Load tokenizer and model
    print(f"\nLoading model: {config.model_name}")
    tokenizer = AutoTokenizer.from_pretrained(config.model_name)
    tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        config.model_name,
        torch_dtype=torch.float16,
        device_map="auto",
    )

    # Add LoRA for efficient training
    if config.use_lora:
        print(f"Adding LoRA (r={config.lora_r}, alpha={config.lora_alpha})")
        lora_config = LoraConfig(
            r=config.lora_r,
            lora_alpha=config.lora_alpha,
            lora_dropout=config.lora_dropout,
            target_modules=["q_proj", "v_proj", "k_proj", "out_proj"],  # OPT uses out_proj
            bias="none",
            task_type="CAUSAL_LM",
        )
        model = get_peft_model(model, lora_config)
        model.print_trainable_parameters()

    # Load data
    print(f"\nLoading training data from: {config.train_data_path}")
    train_data = load_toolbench_data(config.train_data_path)
    print(f"Loaded {len(train_data)} training examples")

    # Format data
    def formatting_func(examples):
        texts = []
        for i in range(len(examples["instruction"])):
            example = {
                "instruction": examples["instruction"][i],
                "input": examples["input"][i] if "input" in examples else "",
                "output": examples["output"][i],
            }
            prompt = format_prompt(example)
            text = prompt + example["output"] + tokenizer.eos_token
            texts.append(text)
        return texts

    # Convert to Dataset
    dataset = Dataset.from_list(train_data)

    # Training arguments
    training_args = TrainingArguments(
        output_dir=config.output_dir,
        num_train_epochs=config.num_epochs,
        per_device_train_batch_size=config.batch_size,
        gradient_accumulation_steps=config.gradient_accumulation_steps,
        learning_rate=config.learning_rate,
        fp16=True,
        logging_steps=10,
        save_strategy="epoch",
        report_to="none",
    )

    # Create trainer
    trainer = SFTTrainer(
        model=model,
        args=training_args,
        train_dataset=dataset,
        formatting_func=formatting_func,
        max_seq_length=config.max_seq_length,
        tokenizer=tokenizer,
    )

    # Train
    print("\nStarting SFT training...")
    trainer.train()

    # Save
    print(f"\nSaving model to: {config.output_dir}")
    trainer.save_model(config.output_dir)
    tokenizer.save_pretrained(config.output_dir)

    print("\n" + "=" * 60)
    print("SFT Training Complete!")
    print(f"Model saved to: {config.output_dir}")
    print("=" * 60)

    return config.output_dir


# =============================================================================
# Modal Cloud Training (Optional)
# =============================================================================

if MODAL_AVAILABLE:
    app = modal.App("vcr-grpo-sft")

    image = (
        modal.Image.debian_slim(python_version="3.11")
        .pip_install(
            "torch",
            "transformers>=4.40.0",
            "accelerate>=0.27.0",
            "peft>=0.10.0",
            "trl>=0.8.0",
            "datasets",
            "bitsandbytes",
        )
    )

    volume = modal.Volume.from_name("vcr-grpo-models", create_if_missing=True)

    @app.function(
        image=image,
        gpu="A100",
        timeout=3600,
        volumes={"/models": volume},
    )
    def train_modal():
        """Train on Modal with A100 GPU."""
        config = TrainingConfig(
            output_dir="/models/opt350m-sft",
        )
        return train_local(config)

    @app.local_entrypoint()
    def main():
        result = train_modal.remote()
        print(f"Training complete: {result}")


# =============================================================================
# Local Entrypoint
# =============================================================================

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Train OPT-350M with SFT on ToolBench")
    parser.add_argument("--local", action="store_true", help="Run locally instead of Modal")
    parser.add_argument("--output-dir", type=str, default="./results/opt350m-sft")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=4)

    args = parser.parse_args()

    config = TrainingConfig(
        output_dir=args.output_dir,
        num_epochs=args.epochs,
        batch_size=args.batch_size,
    )

    if args.local or not MODAL_AVAILABLE:
        train_local(config)
    else:
        print("Use 'modal run src/train_sft_opt350m.py' for cloud training")
        print("Or add --local flag for local training")
