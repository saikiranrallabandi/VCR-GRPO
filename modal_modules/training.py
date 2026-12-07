"""
Training Module (DEPRECATED)
=============================
SFT, GRPO, and VCR-GRPO training functions.

DEPRECATED: This module is superseded by modal_app.py which is the canonical
training script. modal_app.py includes KL penalties, per-token log probs,
reference model loading, and all 5 training variants. This module is missing
KL penalty computation and has inconsistent hyperparameters.
Do not use this module for new experiments.
"""

# Config imported at runtime to avoid Modal issues
# All heavy imports (torch, transformers, tqdm) are done inside functions

from .config import (
    app, image, model_volume, MODEL_DIR,
    BASE_MODEL, LORA_R, LORA_ALPHA, LORA_DROPOUT,
    SFT_EPOCHS, GRPO_STEPS, GROUP_SIZE, MAX_LENGTH,
    LEARNING_RATE, BATCH_SIZE, COLLAPSE_THRESHOLD
)
from .data import load_training_data, format_prompt
from .rewards import compute_tool_calling_reward, is_collapsed


def setup_model_and_tokenizer(model_path=None, use_lora=True):
    """Load model and tokenizer with optional LoRA."""
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM
    from peft import LoraConfig, get_peft_model, PeftModel

    base_path = model_path or BASE_MODEL

    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # Load base or fine-tuned model
    if model_path and "sft" in model_path.lower():
        # Load SFT model with LoRA
        base_model = AutoModelForCausalLM.from_pretrained(
            BASE_MODEL,
            torch_dtype=torch.float16,
            device_map="auto",
        )
        model = PeftModel.from_pretrained(base_model, model_path)
    else:
        model = AutoModelForCausalLM.from_pretrained(
            BASE_MODEL,
            torch_dtype=torch.float16,
            device_map="auto",
        )

        if use_lora:
            lora_config = LoraConfig(
                r=LORA_R,
                lora_alpha=LORA_ALPHA,
                lora_dropout=LORA_DROPOUT,
                target_modules=["q_proj", "v_proj", "k_proj", "out_proj"],  # OPT uses out_proj
                bias="none",
                task_type="CAUSAL_LM",
            )
            model = get_peft_model(model, lora_config)

    return model, tokenizer


def generate_responses(model, tokenizer, prompt, num_responses=4, max_length=256):
    """Generate multiple responses for GRPO."""
    import torch

    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

    responses = []
    for _ in range(num_responses):
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=max_length,
                do_sample=True,
                temperature=0.8,
                top_p=0.9,
                pad_token_id=tokenizer.pad_token_id,
            )
        response = tokenizer.decode(outputs[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
        responses.append(response)

    return responses


def compute_grpo_loss(model, tokenizer, prompt, responses, advantages):
    """Compute GRPO policy gradient loss using per-token log probs over response only."""
    import torch

    # Find prompt length for masking
    prompt_ids = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=384)["input_ids"]
    prompt_len = prompt_ids.shape[1]

    total_loss = 0.0

    for response, advantage in zip(responses, advantages):
        if abs(advantage) < 1e-8:
            continue

        full_text = prompt + response + tokenizer.eos_token
        inputs = tokenizer(full_text, return_tensors="pt", truncation=True, max_length=512).to(model.device)
        input_ids = inputs["input_ids"]

        outputs = model(**inputs)
        logits = outputs.logits

        # Per-token log probs over response tokens only
        shift_logits = logits[:, :-1, :]
        shift_labels = input_ids[:, 1:]
        log_probs = torch.nn.functional.log_softmax(shift_logits, dim=-1)
        token_log_probs = log_probs.gather(2, shift_labels.unsqueeze(-1)).squeeze(-1)

        response_start = max(prompt_len - 1, 0)
        log_prob = token_log_probs[:, response_start:].sum()

        loss = -log_prob * advantage
        total_loss += loss

    n_active = sum(1 for a in advantages if abs(a) >= 1e-8)
    return total_loss / max(n_active, 1)


@app.function(gpu="A100", image=image, timeout=3600, volumes={MODEL_DIR: model_volume})
def train_sft(epochs: int = SFT_EPOCHS, save_name: str = "sft"):
    """Train SFT model (Jhandi baseline replication)."""
    import torch
    from transformers import TrainingArguments, Trainer, DataCollatorForLanguageModeling
    from peft import LoraConfig, get_peft_model

    print("=" * 60)
    print(f"SFT TRAINING ({epochs} epochs)")
    print("=" * 60)

    # Load data
    print("\n[1/4] Loading training data...")
    train_data = load_training_data()

    # Load model
    print("\n[2/4] Loading model...")
    model, tokenizer = setup_model_and_tokenizer(use_lora=True)

    # Prepare dataset
    print("\n[3/4] Preparing dataset...")
    from .data import prepare_sft_dataset
    dataset = prepare_sft_dataset(train_data, tokenizer, MAX_LENGTH)

    # Training arguments
    training_args = TrainingArguments(
        output_dir=f"{MODEL_DIR}/{save_name}",
        num_train_epochs=epochs,
        per_device_train_batch_size=BATCH_SIZE,
        gradient_accumulation_steps=4,
        learning_rate=2e-4,
        warmup_steps=100,
        logging_steps=50,
        save_strategy="epoch",
        fp16=True,
    )

    # Train
    print(f"\n[4/4] Training ({epochs} epochs)...")
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=dataset,
        data_collator=DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False),
    )

    trainer.train()

    # Save
    model.save_pretrained(f"{MODEL_DIR}/{save_name}")
    tokenizer.save_pretrained(f"{MODEL_DIR}/{save_name}")
    model_volume.commit()

    print(f"\n✓ SFT model saved to {MODEL_DIR}/{save_name}")
    return {"status": "success", "model_path": f"{MODEL_DIR}/{save_name}"}


@app.function(gpu="A100", image=image, timeout=7200, volumes={MODEL_DIR: model_volume})
def train_grpo(sft_path: str = None, num_steps: int = GRPO_STEPS, save_name: str = "grpo"):
    """Train with GRPO (vanilla, no recovery)."""
    import torch
    import random
    from tqdm import tqdm

    print("=" * 60)
    print(f"GRPO TRAINING ({num_steps} steps)")
    print("=" * 60)

    # Load SFT model
    sft_path = sft_path or f"{MODEL_DIR}/sft"
    print(f"\n[1/3] Loading SFT model from {sft_path}...")
    model, tokenizer = setup_model_and_tokenizer(sft_path)
    model.train()

    # Load data
    print("\n[2/3] Loading training data...")
    train_data = load_training_data()

    # Optimizer
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)

    # Stats
    stats = {
        "total_groups": 0,
        "collapsed_groups": 0,
        "all_correct": 0,
        "all_incorrect": 0,
    }

    # Training loop
    print(f"\n[3/3] GRPO training ({num_steps} steps, G={GROUP_SIZE})...")
    for step in tqdm(range(num_steps)):
        sample = random.choice(train_data)
        prompt = format_prompt(sample["instruction"], sample["input"])
        reference = sample["output"]

        # Generate group
        responses = generate_responses(model, tokenizer, prompt, GROUP_SIZE)

        # Compute rewards
        rewards = [compute_tool_calling_reward(r, reference) for r in responses]
        rewards_tensor = torch.tensor(rewards)

        stats["total_groups"] += 1

        # Check collapse
        if is_collapsed(rewards):
            stats["collapsed_groups"] += 1
            if rewards_tensor.mean() > 0.5:
                stats["all_correct"] += 1
            else:
                stats["all_incorrect"] += 1
            continue  # Skip collapsed batch

        # Compute advantages
        mean_r = rewards_tensor.mean()
        std_r = rewards_tensor.std()
        advantages = (rewards_tensor - mean_r) / (std_r + 1e-8)

        # Compute loss and update
        loss = compute_grpo_loss(model, tokenizer, prompt, responses, advantages)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        if (step + 1) % 100 == 0:
            collapse_rate = stats["collapsed_groups"] / stats["total_groups"] * 100
            print(f"\n  Step {step+1}: Collapse={collapse_rate:.1f}%")

    # Save
    model.save_pretrained(f"{MODEL_DIR}/{save_name}")
    tokenizer.save_pretrained(f"{MODEL_DIR}/{save_name}")
    model_volume.commit()

    # Print results
    collapse_rate = stats["collapsed_groups"] / stats["total_groups"] * 100
    print(f"\n{'=' * 60}")
    print(f"GRPO RESULTS")
    print(f"{'=' * 60}")
    print(f"  Collapse rate: {collapse_rate:.1f}%")
    print(f"  All correct: {stats['all_correct']}")
    print(f"  All incorrect: {stats['all_incorrect']}")
    print(f"  Model saved to {MODEL_DIR}/{save_name}")

    return stats


@app.function(gpu="A100", image=image, timeout=7200, volumes={MODEL_DIR: model_volume})
def train_vcr_grpo(sft_path: str = None, num_steps: int = GRPO_STEPS, save_name: str = "vcr-grpo",
                   use_srr: bool = True, use_vgp: bool = True, use_pse: bool = True):
    """Train with VCR-GRPO (with recovery operators)."""
    import sys
    import torch
    import random
    from tqdm import tqdm
    sys.path.insert(0, "/root")
    from vcr_grpo import VCRGRPO, compute_tool_calling_reward as vcr_reward

    print("=" * 60)
    print(f"VCR-GRPO TRAINING ({num_steps} steps)")
    print(f"  SRR: {use_srr}, VGP: {use_vgp}, PSE: {use_pse}")
    print("=" * 60)

    # Load SFT model
    sft_path = sft_path or f"{MODEL_DIR}/sft"
    print(f"\n[1/4] Loading SFT model from {sft_path}...")
    model, tokenizer = setup_model_and_tokenizer(sft_path)
    model.train()

    # Load data
    print("\n[2/4] Loading training data...")
    train_data = load_training_data()

    # Initialize VCR-GRPO
    print("\n[3/4] Initializing VCR-GRPO...")
    vcr = VCRGRPO(
        collapse_threshold=COLLAPSE_THRESHOLD,
        use_srr=use_srr,
        use_vgp=use_vgp,
        use_pse=use_pse,
    )

    # Optimizer
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)

    # Training loop
    print(f"\n[4/4] VCR-GRPO training ({num_steps} steps, G={GROUP_SIZE})...")
    for step in tqdm(range(num_steps)):
        sample = random.choice(train_data)
        prompt = format_prompt(sample["instruction"], sample["input"])
        reference = sample["output"]

        # Generate group
        responses = generate_responses(model, tokenizer, prompt, GROUP_SIZE)

        # Compute rewards
        rewards = [vcr_reward(r, reference) for r in responses]
        rewards_tensor = torch.tensor(rewards)

        # VCR-GRPO: compute advantages with recovery
        advantages, recovery_info = vcr.compute_advantages(
            responses, reference, rewards_tensor, vcr_reward
        )

        # Skip if no valid advantages
        if advantages.abs().max() < 1e-6:
            continue

        # Compute loss and update
        loss = compute_grpo_loss(model, tokenizer, prompt, responses, advantages)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        if (step + 1) % 100 == 0:
            stats = vcr.stats.summary()
            print(f"\n  Step {step+1}: Collapse={stats['collapse_rate']}, Recovery={stats['recovery_rate']}")

    # Save
    model.save_pretrained(f"{MODEL_DIR}/{save_name}")
    tokenizer.save_pretrained(f"{MODEL_DIR}/{save_name}")
    model_volume.commit()

    # Print results
    stats = vcr.stats.summary()
    print(f"\n{'=' * 60}")
    print(f"VCR-GRPO RESULTS")
    print(f"{'=' * 60}")
    print(f"  Collapse rate: {stats['collapse_rate']}")
    print(f"  Recovery rate: {stats['recovery_rate']}")
    print(f"  SRR repairs: {stats['srr_repairs']}")
    print(f"  VGP patches: {stats['vgp_patches']}")
    print(f"  PSE extractions: {stats['pse_extractions']}")
    print(f"  Model saved to {MODEL_DIR}/{save_name}")

    return stats
