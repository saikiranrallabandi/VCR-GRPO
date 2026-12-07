"""
VCR-GRPO Modal App - Training on A100.

Self-contained training script for Modal.

Usage:
    modal run modal_app.py              # Run SFT + GRPO training
    modal run modal_app.py::train_sft   # SFT only
    modal run modal_app.py::train_grpo  # GRPO only (requires SFT model)
"""

import modal

app = modal.App("vcr-grpo")

# Persistent volume for trained models
model_volume = modal.Volume.from_name("vcr-grpo-models", create_if_missing=True)
MODEL_DIR = "/models"

# Build image with all dependencies + training data
image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("git")
    .pip_install(
        "torch",
        "transformers>=4.40.0",
        "accelerate>=0.27.0",
        "bitsandbytes>=0.42.0",
        "peft>=0.10.0",
        "trl>=0.8.0",
        "datasets",
        "tqdm",
        "numpy",
        "wandb",
    )
    .add_local_file("data/toolbench_train.json", "/root/toolbench_train.json")
    .add_local_file("data/toolbench_eval.json", "/root/toolbench_eval.json")
    .add_local_file("src/operators/__init__.py", "/root/operators/__init__.py")
    .add_local_file("src/operators/srr.py", "/root/operators/srr.py")
    .add_local_file("src/operators/vgp.py", "/root/operators/vgp.py")
    .add_local_file("src/operators/pse.py", "/root/operators/pse.py")
    .add_local_file("src/vcr_grpo.py", "/root/vcr_grpo.py")
    .add_local_file("src/gradient_analysis.py", "/root/gradient_analysis.py")
    .add_local_file("src/per_tool_eval.py", "/root/per_tool_eval.py")
    .add_local_file("src/wandb_logger.py", "/root/wandb_logger.py")
    .add_local_file("src/sensitivity_analysis.py", "/root/sensitivity_analysis.py")
    .add_local_file("src/run_experiments.py", "/root/run_experiments.py")
)


# =============================================================================
# EMBEDDED SAMPLE DATA (fallback if file not found)
# =============================================================================

SAMPLE_TOOLBENCH_DATA = [
    {
        "instruction": "You are a helpful assistant with access to various APIs. Call the appropriate API to complete the user's request.\n\nAvailable tools: search_api, weather_api, calculator, translate_api, stock_api",
        "input": "What's the weather in New York?",
        "output": "weather_api(location='New York', units='fahrenheit')"
    },
    {
        "instruction": "You are a helpful assistant with access to various APIs. Call the appropriate API to complete the user's request.\n\nAvailable tools: search_api, weather_api, calculator, translate_api, stock_api",
        "input": "Search for Python tutorials",
        "output": "search_api(query='Python tutorials', num_results=5)"
    },
    {
        "instruction": "You are a helpful assistant with access to various APIs. Call the appropriate API to complete the user's request.\n\nAvailable tools: search_api, weather_api, calculator, translate_api, stock_api",
        "input": "Calculate 25 * 4 + 10",
        "output": "calculator(expression='25 * 4 + 10')"
    },
    {
        "instruction": "You are a helpful assistant with access to various APIs. Call the appropriate API to complete the user's request.\n\nAvailable tools: search_api, weather_api, calculator, translate_api, stock_api",
        "input": "Get the stock price for AAPL",
        "output": "stock_api(symbol='AAPL', date_range='1d')"
    },
    {
        "instruction": "You are a helpful assistant with access to various APIs. Call the appropriate API to complete the user's request.\n\nAvailable tools: search_api, weather_api, calculator, translate_api, stock_api",
        "input": "Translate 'Hello world' to Spanish",
        "output": "translate_api(text='Hello world', source_lang='English', target_lang='Spanish')"
    },
]


def compute_response_log_probs(model, tokenizer, prompt: str, response: str, device):
    """
    Compute log π(response|prompt) — sum of per-token log probs over response tokens only.

    This is the correct quantity for GRPO's policy gradient, NOT the average NLL
    that model.loss provides (which averages over all tokens including the prompt).
    """
    import torch

    # Tokenize prompt and full sequence separately to find response start
    prompt_ids = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=384)["input_ids"]
    prompt_len = prompt_ids.shape[1]

    full_text = prompt + response + tokenizer.eos_token
    enc = tokenizer(full_text, return_tensors="pt", truncation=True, max_length=512).to(device)
    input_ids = enc["input_ids"]

    # Forward pass
    outputs = model(**enc)
    logits = outputs.logits  # [1, seq_len, vocab_size]

    # Shift: predict token t+1 from position t
    shift_logits = logits[:, :-1, :]  # [1, seq_len-1, vocab_size]
    shift_labels = input_ids[:, 1:]   # [1, seq_len-1]

    # Per-token log probs
    log_probs = torch.nn.functional.log_softmax(shift_logits, dim=-1)
    token_log_probs = log_probs.gather(2, shift_labels.unsqueeze(-1)).squeeze(-1)  # [1, seq_len-1]

    # Sum only over response tokens (skip prompt tokens)
    # prompt_len-1 because of the shift
    response_start = max(prompt_len - 1, 0)
    response_log_prob = token_log_probs[:, response_start:].sum()

    return response_log_prob


def compute_kl_penalty(model, ref_model, tokenizer, prompt: str, response: str, device, kl_coef: float = 0.1):
    """
    Compute KL penalty: β * KL(π_θ || π_ref) over response tokens.

    Uses the approximation: KL ≈ Σ_t [log π_θ(y_t|y_<t, x) - log π_ref(y_t|y_<t, x)]
    per token, summed over response tokens. This is the standard GRPO KL penalty (Table XIV: β=0.1).

    Policy model runs WITH gradients so the penalty provides gradient signal.
    Reference model runs without gradients (frozen).
    """
    import torch

    prompt_ids = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=384)["input_ids"]
    prompt_len = prompt_ids.shape[1]

    full_text = prompt + response + tokenizer.eos_token
    enc = tokenizer(full_text, return_tensors="pt", truncation=True, max_length=512).to(device)
    input_ids = enc["input_ids"]

    # Policy model WITH gradients
    policy_logits = model(**enc).logits

    # Reference model WITHOUT gradients (frozen)
    with torch.no_grad():
        ref_logits = ref_model(**enc).logits

    shift_policy = policy_logits[:, :-1, :]
    shift_ref = ref_logits[:, :-1, :]
    shift_labels = input_ids[:, 1:]

    policy_log_probs = torch.nn.functional.log_softmax(shift_policy, dim=-1)
    ref_log_probs = torch.nn.functional.log_softmax(shift_ref.detach(), dim=-1)

    # Per-token log probs for actual tokens
    policy_token_lp = policy_log_probs.gather(2, shift_labels.unsqueeze(-1)).squeeze(-1)
    ref_token_lp = ref_log_probs.gather(2, shift_labels.unsqueeze(-1)).squeeze(-1)

    # KL approximation over response tokens only
    response_start = max(prompt_len - 1, 0)
    kl_per_token = policy_token_lp[:, response_start:] - ref_token_lp[:, response_start:]
    kl_sum = kl_per_token.sum()

    return kl_coef * kl_sum


def load_training_data():
    """Load training data from JSON file or fallback to embedded data."""
    import json
    import os

    paths_to_try = [
        "/root/toolbench_train.json",
        "data/toolbench_train.json",
    ]

    for path in paths_to_try:
        if os.path.exists(path):
            print(f"  Loading training data from: {path}")
            with open(path) as f:
                data = json.load(f)
            print(f"  Loaded {len(data)} samples")
            return data

    print("  Using embedded sample data (5 samples)")
    return SAMPLE_TOOLBENCH_DATA * 20  # Repeat for minimum training


def load_eval_data():
    """Load evaluation data."""
    import json
    import os

    paths_to_try = [
        "/root/toolbench_eval.json",
        "data/toolbench_eval.json",
    ]

    for path in paths_to_try:
        if os.path.exists(path):
            with open(path) as f:
                return json.load(f)

    return SAMPLE_TOOLBENCH_DATA[:5]


# =============================================================================
# SFT TRAINING (Replicate Jhandi et al. baseline)
# =============================================================================

@app.function(gpu="A100", image=image, timeout=3600, volumes={MODEL_DIR: model_volume})
def train_sft():
    """
    SFT training for OPT-350M on ToolBench.

    Replicates Jhandi et al. (2024) baseline: 77.55%
    """
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import LoraConfig
    from trl import SFTTrainer, SFTConfig
    from datasets import Dataset

    print("=" * 60)
    print("VCR-GRPO: SFT Training (Jhandi et al. Baseline)")
    print("=" * 60)

    MODEL_NAME = "facebook/opt-350m"
    OUTPUT_DIR = f"{MODEL_DIR}/opt350m-sft"

    # Load model
    print(f"\n[1/4] Loading model: {MODEL_NAME}")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        torch_dtype=torch.float16,
        device_map="auto",
    )
    print(f"  Model loaded: {sum(p.numel() for p in model.parameters())/1e6:.1f}M params")

    # LoRA config
    print("\n[2/4] Configuring LoRA (r=32, alpha=64)...")
    peft_config = LoraConfig(
        r=32,
        lora_alpha=64,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "out_proj"],  # OPT uses out_proj (not o_proj)
    )

    # Load dataset
    print("\n[3/4] Loading ToolBench dataset...")
    train_data = load_training_data()

    def format_sample(sample):
        """Format to Alpaca-style prompt."""
        instruction = sample.get("instruction", "")
        input_text = sample.get("input", "")
        output = sample.get("output", "")

        if input_text:
            text = f"""### Instruction:
{instruction}

### Input:
{input_text}

### Response:
{output}{tokenizer.eos_token}"""
        else:
            text = f"""### Instruction:
{instruction}

### Response:
{output}{tokenizer.eos_token}"""

        return {"text": text}

    formatted = [format_sample(s) for s in train_data]
    hf_dataset = Dataset.from_list(formatted)
    split_data = hf_dataset.train_test_split(test_size=0.1, seed=42)

    print(f"  Train: {len(split_data['train'])} samples")
    print(f"  Eval: {len(split_data['test'])} samples")

    # SFT config (matching Jhandi et al.)
    print("\n[4/4] Starting SFT training...")
    sft_config = SFTConfig(
        output_dir=OUTPUT_DIR,
        num_train_epochs=3,  # Increased from 1 to 3
        per_device_train_batch_size=8,  # Increased batch size
        per_device_eval_batch_size=8,
        gradient_accumulation_steps=4,
        learning_rate=5e-5,  # Slightly higher LR
        lr_scheduler_type="cosine",
        warmup_ratio=0.1,
        dataset_text_field="text",
        max_length=512,
        fp16=True,
        logging_steps=20,
        eval_strategy="steps",
        eval_steps=100,
        save_strategy="epoch",
        report_to="none",
    )

    trainer = SFTTrainer(
        model=model,
        train_dataset=split_data["train"],
        eval_dataset=split_data["test"],
        args=sft_config,
        processing_class=tokenizer,
        peft_config=peft_config,
    )

    trainer.train()

    # Evaluate
    eval_result = trainer.evaluate()
    print(f"\nFinal eval loss: {eval_result['eval_loss']:.4f}")

    # Save
    trainer.save_model(f"{OUTPUT_DIR}/final")
    tokenizer.save_pretrained(f"{OUTPUT_DIR}/final")
    model_volume.commit()

    print(f"\nSFT model saved to: {OUTPUT_DIR}/final")
    print("\nBaseline target: 77.55% (Jhandi et al.)")

    return {"status": "success", "eval_loss": eval_result['eval_loss']}


# =============================================================================
# GRPO TRAINING (with Collapse Detection)
# =============================================================================

@app.function(gpu="A100", image=image, timeout=14400, volumes={MODEL_DIR: model_volume})
def train_grpo():
    """
    GRPO training with collapse detection.

    This measures the zero-reward collapse rate for VCR-GRPO development.
    """
    import sys
    sys.path.insert(0, "/root")

    import torch
    import json
    import random
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import PeftModel
    from tqdm import tqdm
    from vcr_grpo import compute_tool_calling_reward

    print("=" * 60)
    print("VCR-GRPO: GRPO Training (Collapse Detection)")
    print("=" * 60)

    MODEL_NAME = "facebook/opt-350m"
    SFT_PATH = f"{MODEL_DIR}/opt350m-sft/final"
    OUTPUT_DIR = f"{MODEL_DIR}/opt350m-grpo"

    # Config
    GROUP_SIZE = 4
    LEARNING_RATE = 1e-5
    COLLAPSE_THRESHOLD = 0.01
    NUM_STEPS = 500  # Increased for 10K samples

    # Load SFT model
    print(f"\n[1/3] Loading SFT model from: {SFT_PATH}")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    import os
    if os.path.exists(SFT_PATH):
        base_model = AutoModelForCausalLM.from_pretrained(
            MODEL_NAME, torch_dtype=torch.float16, device_map="auto"
        )
        model = PeftModel.from_pretrained(base_model, SFT_PATH)
        print("  Loaded SFT checkpoint with LoRA")
    else:
        print("  WARNING: No SFT model found, using base model")
        model = AutoModelForCausalLM.from_pretrained(
            MODEL_NAME, torch_dtype=torch.float16, device_map="auto"
        )

    # Reference model (frozen)
    ref_model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME, torch_dtype=torch.float16, device_map="auto"
    )
    ref_model.eval()
    for p in ref_model.parameters():
        p.requires_grad = False

    # Load data
    print("\n[2/3] Loading training data...")
    train_data = load_training_data()
    random.shuffle(train_data)
    print(f"  {len(train_data)} training samples")

    # Collapse tracking
    collapse_stats = {
        "total_groups": 0,
        "collapsed_groups": 0,
        "all_correct": 0,
        "all_incorrect": 0,
        "rewards": [],
    }

    def format_prompt(example):
        instruction = example.get("instruction", "")
        input_text = example.get("input", "")
        if input_text:
            return f"### Instruction:\n{instruction}\n\n### Input:\n{input_text}\n\n### Response:\n"
        return f"### Instruction:\n{instruction}\n\n### Response:\n"

    # GRPO training loop
    print(f"\n[3/3] GRPO training ({NUM_STEPS} steps, G={GROUP_SIZE})...")
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)
    model.train()

    for step in tqdm(range(NUM_STEPS)):
        example = train_data[step % len(train_data)]
        prompt = format_prompt(example)
        reference = example.get("output", "")

        # Generate group
        inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=384).to(model.device)
        responses = []

        for _ in range(GROUP_SIZE):
            with torch.no_grad():
                outputs = model.generate(
                    **inputs, max_new_tokens=128, do_sample=True,
                    temperature=0.7, top_p=0.9, pad_token_id=tokenizer.eos_token_id
                )
            resp = tokenizer.decode(outputs[0], skip_special_tokens=True)
            if "### Response:" in resp:
                resp = resp.split("### Response:")[-1].strip()
            else:
                resp = resp[len(prompt):].strip()
            responses.append(resp)

        # Compute rewards
        rewards = torch.tensor([compute_tool_calling_reward(r, reference) for r in responses], device=model.device)
        mean_r = rewards.mean().item()
        std_r = rewards.std().item()

        # Track collapse
        collapse_stats["total_groups"] += 1
        collapse_stats["rewards"].append(mean_r)

        if std_r < COLLAPSE_THRESHOLD:
            collapse_stats["collapsed_groups"] += 1
            if mean_r > 0.5:
                collapse_stats["all_correct"] += 1
            else:
                collapse_stats["all_incorrect"] += 1
            # Zero advantage - COLLAPSE!
            advantages = torch.zeros_like(rewards)
        else:
            # Normal GRPO advantage
            advantages = (rewards - mean_r) / (std_r + 1e-8)

        # Policy gradient using per-token log probs over response only + KL penalty
        loss = torch.tensor(0.0, device=model.device, requires_grad=True)
        for resp, adv in zip(responses, advantages):
            if adv.abs() < 1e-8:
                continue
            log_prob = compute_response_log_probs(model, tokenizer, prompt, resp, model.device)
            kl = compute_kl_penalty(model, ref_model, tokenizer, prompt, resp, model.device, kl_coef=0.1)
            loss = loss - adv * log_prob + kl

        if loss.requires_grad:
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        # Log every 50 steps
        if (step + 1) % 50 == 0:
            cr = collapse_stats["collapsed_groups"] / collapse_stats["total_groups"] * 100
            print(f"\n  Step {step+1}: collapse_rate={cr:.1f}%, avg_reward={sum(collapse_stats['rewards'][-50:])/50:.3f}")

    # Final stats
    collapse_rate = collapse_stats["collapsed_groups"] / collapse_stats["total_groups"] * 100

    print("\n" + "=" * 60)
    print("COLLAPSE STATISTICS")
    print("=" * 60)
    print(f"  Total groups:     {collapse_stats['total_groups']}")
    print(f"  Collapsed groups: {collapse_stats['collapsed_groups']}")
    print(f"  Collapse rate:    {collapse_rate:.1f}%")
    print(f"  All correct:      {collapse_stats['all_correct']}")
    print(f"  All incorrect:    {collapse_stats['all_incorrect']}")
    print(f"  Avg reward:       {sum(collapse_stats['rewards'])/len(collapse_stats['rewards']):.3f}")
    print("=" * 60)

    # Save
    import os
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    model.save_pretrained(f"{OUTPUT_DIR}/final")
    tokenizer.save_pretrained(f"{OUTPUT_DIR}/final")

    with open(f"{OUTPUT_DIR}/collapse_stats.json", "w") as f:
        json.dump({
            "total_groups": collapse_stats["total_groups"],
            "collapsed_groups": collapse_stats["collapsed_groups"],
            "collapse_rate": collapse_rate,
            "all_correct": collapse_stats["all_correct"],
            "all_incorrect": collapse_stats["all_incorrect"],
        }, f, indent=2)

    model_volume.commit()
    print(f"\nGRPO model saved to: {OUTPUT_DIR}/final")

    return {
        "collapse_rate": collapse_rate,
        "total_groups": collapse_stats["total_groups"],
        "collapsed_groups": collapse_stats["collapsed_groups"],
    }


# =============================================================================
# VCR-GRPO TRAINING (with Recovery Operators)
# =============================================================================

@app.function(gpu="A100", image=image, timeout=14400, volumes={MODEL_DIR: model_volume})
def train_vcr_grpo():
    """
    VCR-GRPO training with recovery operators.

    Uses SRR, VGP, and PSE to recover training signal from collapsed batches.
    """
    import sys
    sys.path.insert(0, "/root")

    import torch
    import json
    import random
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import PeftModel
    from tqdm import tqdm

    # Import VCR-GRPO components
    from vcr_grpo import VCRGRPO, compute_tool_calling_reward

    print("=" * 60)
    print("VCR-GRPO: Training with Recovery Operators")
    print("=" * 60)

    MODEL_NAME = "facebook/opt-350m"
    SFT_PATH = f"{MODEL_DIR}/opt350m-sft/final"
    OUTPUT_DIR = f"{MODEL_DIR}/opt350m-vcr-grpo"

    # Config
    GROUP_SIZE = 4
    LEARNING_RATE = 1e-5
    COLLAPSE_THRESHOLD = 0.01
    NUM_STEPS = 500  # Increased for 10K samples

    # Load SFT model
    print(f"\n[1/4] Loading SFT model from: {SFT_PATH}")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    import os
    if os.path.exists(SFT_PATH):
        base_model = AutoModelForCausalLM.from_pretrained(
            MODEL_NAME, torch_dtype=torch.float16, device_map="auto"
        )
        model = PeftModel.from_pretrained(base_model, SFT_PATH)
        print("  Loaded SFT checkpoint with LoRA")
    else:
        print("  WARNING: No SFT model found, using base model")
        model = AutoModelForCausalLM.from_pretrained(
            MODEL_NAME, torch_dtype=torch.float16, device_map="auto"
        )

    # Reference model (frozen)
    ref_model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME, torch_dtype=torch.float16, device_map="auto"
    )
    ref_model.eval()
    for p in ref_model.parameters():
        p.requires_grad = False

    # Load data
    print("\n[2/4] Loading training data...")
    train_data = load_training_data()
    random.shuffle(train_data)
    print(f"  {len(train_data)} training samples")

    # Initialize VCR-GRPO
    print("\n[3/4] Initializing VCR-GRPO...")
    vcr = VCRGRPO(
        collapse_threshold=COLLAPSE_THRESHOLD,
        use_srr=True,
        use_vgp=True,
        use_pse=True,
        srr_weight=0.3,
        vgp_weight=0.4,
        pse_weight=0.3,
    )
    print("  Recovery operators: SRR + VGP + PSE")

    # Additional tracking
    training_stats = {
        "steps": [],
        "rewards": [],
        "advantages": [],
        "methods": [],
    }

    def format_prompt(example):
        instruction = example.get("instruction", "")
        input_text = example.get("input", "")
        if input_text:
            return f"### Instruction:\n{instruction}\n\n### Input:\n{input_text}\n\n### Response:\n"
        return f"### Instruction:\n{instruction}\n\n### Response:\n"

    # VCR-GRPO training loop
    print(f"\n[4/4] VCR-GRPO training ({NUM_STEPS} steps, G={GROUP_SIZE})...")
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)
    model.train()

    for step in tqdm(range(NUM_STEPS)):
        example = train_data[step % len(train_data)]
        prompt = format_prompt(example)
        reference = example.get("output", "")

        # Generate group
        inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=384).to(model.device)
        responses = []

        for _ in range(GROUP_SIZE):
            with torch.no_grad():
                outputs = model.generate(
                    **inputs, max_new_tokens=128, do_sample=True,
                    temperature=0.7, top_p=0.9, pad_token_id=tokenizer.eos_token_id
                )
            resp = tokenizer.decode(outputs[0], skip_special_tokens=True)
            if "### Response:" in resp:
                resp = resp.split("### Response:")[-1].strip()
            else:
                resp = resp[len(prompt):].strip()
            responses.append(resp)

        # Compute original rewards
        original_rewards = torch.tensor(
            [compute_tool_calling_reward(r, reference) for r in responses],
            device=model.device
        )

        # Apply VCR-GRPO recovery
        advantages, recovery_info = vcr.compute_advantages(
            responses=responses,
            reference=reference,
            original_rewards=original_rewards,
            reward_fn=compute_tool_calling_reward,
        )

        # Track
        training_stats["steps"].append(step)
        training_stats["rewards"].append(original_rewards.mean().item())
        training_stats["advantages"].append(advantages.abs().mean().item())
        training_stats["methods"].append(recovery_info["method"])

        # Policy gradient using per-token log probs over response only + KL penalty
        loss = torch.tensor(0.0, device=model.device, requires_grad=True)
        for resp, adv in zip(responses, advantages):
            if adv.abs() < 1e-8:
                continue
            log_prob = compute_response_log_probs(model, tokenizer, prompt, resp, model.device)
            kl = compute_kl_penalty(model, ref_model, tokenizer, prompt, resp, model.device, kl_coef=0.1)
            loss = loss - adv * log_prob + kl

        if loss.requires_grad:
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        # Log every 50 steps
        if (step + 1) % 50 == 0:
            stats = vcr.stats.summary()
            print(f"\n  Step {step+1}:")
            print(f"    Collapse rate: {stats['collapse_rate']}")
            print(f"    Recovery rate: {stats['recovery_rate']}")
            print(f"    SRR repairs: {stats['srr_repairs']}, VGP patches: {stats['vgp_patches']}")
            print(f"    Avg reward improvement: {stats['avg_reward_improvement']}")

    # Final stats
    final_stats = vcr.stats.summary()

    print("\n" + "=" * 60)
    print("VCR-GRPO RECOVERY STATISTICS")
    print("=" * 60)
    print(f"  Total groups:       {final_stats['total_groups']}")
    print(f"  Collapsed groups:   {final_stats['collapsed_groups']}")
    print(f"  Collapse rate:      {final_stats['collapse_rate']}")
    print(f"  Recovered groups:   {final_stats['recovered_groups']}")
    print(f"  Recovery rate:      {final_stats['recovery_rate']}")
    print(f"  SRR repairs:        {final_stats['srr_repairs']}")
    print(f"  VGP patches:        {final_stats['vgp_patches']}")
    print(f"  PSE extractions:    {final_stats['pse_extractions']}")
    print(f"  Reward improvement: {final_stats['avg_reward_improvement']}")
    print("=" * 60)

    # Save
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    model.save_pretrained(f"{OUTPUT_DIR}/final")
    tokenizer.save_pretrained(f"{OUTPUT_DIR}/final")

    with open(f"{OUTPUT_DIR}/vcr_stats.json", "w") as f:
        json.dump({
            "recovery_stats": final_stats,
            "training_stats": {
                "avg_reward": sum(training_stats["rewards"]) / len(training_stats["rewards"]),
                "avg_advantage": sum(training_stats["advantages"]) / len(training_stats["advantages"]),
                "method_counts": {m: training_stats["methods"].count(m) for m in set(training_stats["methods"])},
            },
        }, f, indent=2)

    model_volume.commit()
    print(f"\nVCR-GRPO model saved to: {OUTPUT_DIR}/final")

    return {
        "collapse_rate": vcr.stats.collapse_rate,
        "recovery_rate": vcr.stats.recovery_rate,
        "srr_repairs": vcr.stats.srr_repairs,
        "vgp_patches": vcr.stats.vgp_patches,
        "pse_extractions": vcr.stats.pse_extractions,
    }


# =============================================================================
# EVALUATION
# =============================================================================

@app.function(gpu="A100", image=image, timeout=3600, volumes={MODEL_DIR: model_volume})
def evaluate(model_type: str = "sft"):
    """Evaluate trained model on ToolBench."""
    import torch
    import re
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import PeftModel
    from tqdm import tqdm

    MODEL_NAME = "facebook/opt-350m"

    if model_type == "sft":
        MODEL_PATH = f"{MODEL_DIR}/opt350m-sft/final"
    elif model_type == "vcr-grpo":
        MODEL_PATH = f"{MODEL_DIR}/opt350m-vcr-grpo/final"
    else:
        MODEL_PATH = f"{MODEL_DIR}/opt350m-grpo/final"

    print(f"Evaluating: {MODEL_PATH}")

    # Load model
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    tokenizer.pad_token = tokenizer.eos_token

    import os
    if os.path.exists(MODEL_PATH):
        base = AutoModelForCausalLM.from_pretrained(MODEL_NAME, torch_dtype=torch.float16, device_map="auto")
        model = PeftModel.from_pretrained(base, MODEL_PATH)
    else:
        print("Model not found, using base")
        model = AutoModelForCausalLM.from_pretrained(MODEL_NAME, torch_dtype=torch.float16, device_map="auto")

    model.eval()

    # Load eval data
    eval_data = load_eval_data()
    print(f"Evaluating on {len(eval_data)} samples...")

    correct = 0
    tool_correct = 0

    for example in tqdm(eval_data):
        instruction = example.get("instruction", "")
        input_text = example.get("input", "")
        reference = example.get("output", "")

        if input_text:
            prompt = f"### Instruction:\n{instruction}\n\n### Input:\n{input_text}\n\n### Response:\n"
        else:
            prompt = f"### Instruction:\n{instruction}\n\n### Response:\n"

        inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=384).to(model.device)

        with torch.no_grad():
            outputs = model.generate(**inputs, max_new_tokens=128, do_sample=False, pad_token_id=tokenizer.eos_token_id)

        generated = tokenizer.decode(outputs[0], skip_special_tokens=True)
        if "### Response:" in generated:
            generated = generated.split("### Response:")[-1].strip()
        else:
            generated = generated[len(prompt):].strip()

        # Check exact match
        if generated.strip() == reference.strip():
            correct += 1

        # Check tool selection
        pattern = r"(\w+_?\w*)\("
        gen_match = re.search(pattern, generated)
        ref_match = re.search(pattern, reference)
        if gen_match and ref_match and gen_match.group(1) == ref_match.group(1):
            tool_correct += 1

    accuracy = correct / len(eval_data) * 100
    tool_acc = tool_correct / len(eval_data) * 100

    print("\n" + "=" * 60)
    print("EVALUATION RESULTS")
    print("=" * 60)
    print(f"  Exact Match:     {accuracy:.2f}%")
    print(f"  Tool Accuracy:   {tool_acc:.2f}%")
    print(f"  Jhandi Baseline: 77.55%")
    print("=" * 60)

    return {"exact_match": accuracy, "tool_accuracy": tool_acc}


# =============================================================================
# ABLATION: WEAK SFT (1 epoch) to test VCR-GRPO recovery
# =============================================================================

@app.function(gpu="A100", image=image, timeout=3600, volumes={MODEL_DIR: model_volume})
def train_sft_weak():
    """
    Weak SFT training (1 epoch only) to create harder scenario for VCR-GRPO.
    """
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import LoraConfig
    from trl import SFTTrainer, SFTConfig
    from datasets import Dataset

    print("=" * 60)
    print("ABLATION: Weak SFT Training (1 epoch)")
    print("=" * 60)

    MODEL_NAME = "facebook/opt-350m"
    OUTPUT_DIR = f"{MODEL_DIR}/opt350m-sft-weak"

    # Load model
    print(f"\n[1/4] Loading model: {MODEL_NAME}")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        torch_dtype=torch.float16,
        device_map="auto",
    )

    # LoRA config
    print("\n[2/4] Configuring LoRA...")
    peft_config = LoraConfig(
        r=32,
        lora_alpha=64,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "out_proj"],  # OPT uses out_proj (not o_proj)
    )

    # Load dataset
    print("\n[3/4] Loading ToolBench dataset...")
    train_data = load_training_data()

    def format_sample(sample):
        instruction = sample.get("instruction", "")
        input_text = sample.get("input", "")
        output = sample.get("output", "")

        if input_text:
            text = f"""### Instruction:
{instruction}

### Input:
{input_text}

### Response:
{output}{tokenizer.eos_token}"""
        else:
            text = f"""### Instruction:
{instruction}

### Response:
{output}{tokenizer.eos_token}"""

        return {"text": text}

    formatted = [format_sample(s) for s in train_data]
    hf_dataset = Dataset.from_list(formatted)
    split_data = hf_dataset.train_test_split(test_size=0.1, seed=42)

    # Weak SFT config: 1 epoch only
    print("\n[4/4] Starting WEAK SFT training (1 epoch)...")
    sft_config = SFTConfig(
        output_dir=OUTPUT_DIR,
        num_train_epochs=1,  # Only 1 epoch!
        per_device_train_batch_size=8,
        per_device_eval_batch_size=8,
        gradient_accumulation_steps=4,
        learning_rate=2e-5,  # Lower LR
        lr_scheduler_type="cosine",
        warmup_ratio=0.1,
        dataset_text_field="text",
        max_length=512,
        fp16=True,
        logging_steps=20,
        eval_strategy="steps",
        eval_steps=100,
        save_strategy="epoch",
        report_to="none",
    )

    trainer = SFTTrainer(
        model=model,
        train_dataset=split_data["train"],
        eval_dataset=split_data["test"],
        args=sft_config,
        processing_class=tokenizer,
        peft_config=peft_config,
    )

    trainer.train()

    eval_result = trainer.evaluate()
    print(f"\nWeak SFT eval loss: {eval_result['eval_loss']:.4f}")

    trainer.save_model(f"{OUTPUT_DIR}/final")
    tokenizer.save_pretrained(f"{OUTPUT_DIR}/final")
    model_volume.commit()

    print(f"\nWeak SFT model saved to: {OUTPUT_DIR}/final")

    return {"status": "success", "eval_loss": eval_result['eval_loss']}


@app.function(gpu="A100", image=image, timeout=14400, volumes={MODEL_DIR: model_volume})
def train_grpo_ablation():
    """GRPO training using weak SFT model."""
    import sys
    sys.path.insert(0, "/root")

    import torch
    import json
    import random
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import PeftModel
    from tqdm import tqdm
    from vcr_grpo import compute_tool_calling_reward

    print("=" * 60)
    print("ABLATION: GRPO Training (weak SFT baseline)")
    print("=" * 60)

    MODEL_NAME = "facebook/opt-350m"
    SFT_PATH = f"{MODEL_DIR}/opt350m-sft-weak/final"
    OUTPUT_DIR = f"{MODEL_DIR}/opt350m-grpo-weak"

    # Config
    GROUP_SIZE = 4
    LEARNING_RATE = 1e-5
    COLLAPSE_THRESHOLD = 0.01
    NUM_STEPS = 500

    # Load weak SFT model
    print(f"\n[1/3] Loading weak SFT model from: {SFT_PATH}")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    import os
    if os.path.exists(SFT_PATH):
        base_model = AutoModelForCausalLM.from_pretrained(
            MODEL_NAME, torch_dtype=torch.float16, device_map="auto"
        )
        model = PeftModel.from_pretrained(base_model, SFT_PATH)
        print("  Loaded weak SFT checkpoint")
    else:
        print("  ERROR: Weak SFT model not found!")
        return {"error": "No weak SFT model"}

    # Reference model
    ref_model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME, torch_dtype=torch.float16, device_map="auto"
    )
    ref_model.eval()
    for p in ref_model.parameters():
        p.requires_grad = False

    # Load data
    print("\n[2/3] Loading training data...")
    train_data = load_training_data()
    random.shuffle(train_data)

    # Collapse tracking
    collapse_stats = {
        "total_groups": 0,
        "collapsed_groups": 0,
        "all_correct": 0,
        "all_incorrect": 0,
        "rewards": [],
    }

    def format_prompt(example):
        instruction = example.get("instruction", "")
        input_text = example.get("input", "")
        if input_text:
            return f"### Instruction:\n{instruction}\n\n### Input:\n{input_text}\n\n### Response:\n"
        return f"### Instruction:\n{instruction}\n\n### Response:\n"

    # GRPO training loop
    print(f"\n[3/3] GRPO training ({NUM_STEPS} steps)...")
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)
    model.train()

    for step in tqdm(range(NUM_STEPS)):
        example = train_data[step % len(train_data)]
        prompt = format_prompt(example)
        reference = example.get("output", "")

        inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=384).to(model.device)
        responses = []

        for _ in range(GROUP_SIZE):
            with torch.no_grad():
                outputs = model.generate(
                    **inputs, max_new_tokens=128, do_sample=True,
                    temperature=0.7, top_p=0.9, pad_token_id=tokenizer.eos_token_id
                )
            resp = tokenizer.decode(outputs[0], skip_special_tokens=True)
            if "### Response:" in resp:
                resp = resp.split("### Response:")[-1].strip()
            else:
                resp = resp[len(prompt):].strip()
            responses.append(resp)

        rewards = torch.tensor([compute_tool_calling_reward(r, reference) for r in responses], device=model.device)
        mean_r = rewards.mean().item()
        std_r = rewards.std().item()

        collapse_stats["total_groups"] += 1
        collapse_stats["rewards"].append(mean_r)

        if std_r < COLLAPSE_THRESHOLD:
            collapse_stats["collapsed_groups"] += 1
            if mean_r > 0.5:
                collapse_stats["all_correct"] += 1
            else:
                collapse_stats["all_incorrect"] += 1
            advantages = torch.zeros_like(rewards)
        else:
            advantages = (rewards - mean_r) / (std_r + 1e-8)

        # Policy gradient using per-token log probs over response only + KL penalty
        loss = torch.tensor(0.0, device=model.device, requires_grad=True)
        for resp, adv in zip(responses, advantages):
            if adv.abs() < 1e-8:
                continue
            log_prob = compute_response_log_probs(model, tokenizer, prompt, resp, model.device)
            kl = compute_kl_penalty(model, ref_model, tokenizer, prompt, resp, model.device, kl_coef=0.1)
            loss = loss - adv * log_prob + kl

        if loss.requires_grad:
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        if (step + 1) % 100 == 0:
            cr = collapse_stats["collapsed_groups"] / collapse_stats["total_groups"] * 100
            print(f"\n  Step {step+1}: collapse={cr:.1f}%, avg_reward={sum(collapse_stats['rewards'][-100:])/100:.3f}")

    collapse_rate = collapse_stats["collapsed_groups"] / collapse_stats["total_groups"] * 100

    print("\n" + "=" * 60)
    print("ABLATION GRPO COLLAPSE STATS")
    print("=" * 60)
    print(f"  Collapse rate:  {collapse_rate:.1f}%")
    print(f"  All correct:    {collapse_stats['all_correct']}")
    print(f"  All incorrect:  {collapse_stats['all_incorrect']}")
    print("=" * 60)

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    model.save_pretrained(f"{OUTPUT_DIR}/final")
    tokenizer.save_pretrained(f"{OUTPUT_DIR}/final")

    with open(f"{OUTPUT_DIR}/collapse_stats.json", "w") as f:
        json.dump(collapse_stats, f, indent=2)

    model_volume.commit()

    return {
        "collapse_rate": collapse_rate,
        "all_correct": collapse_stats["all_correct"],
        "all_incorrect": collapse_stats["all_incorrect"],
    }


@app.function(gpu="A100", image=image, timeout=14400, volumes={MODEL_DIR: model_volume})
def train_vcr_grpo_ablation():
    """VCR-GRPO training using weak SFT model."""
    import sys
    sys.path.insert(0, "/root")

    import torch
    import json
    import random
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import PeftModel
    from tqdm import tqdm

    from vcr_grpo import VCRGRPO, compute_tool_calling_reward

    print("=" * 60)
    print("ABLATION: VCR-GRPO Training (weak SFT baseline)")
    print("=" * 60)

    MODEL_NAME = "facebook/opt-350m"
    SFT_PATH = f"{MODEL_DIR}/opt350m-sft-weak/final"
    OUTPUT_DIR = f"{MODEL_DIR}/opt350m-vcr-grpo-weak"

    # Config
    GROUP_SIZE = 4
    LEARNING_RATE = 1e-5
    COLLAPSE_THRESHOLD = 0.01
    NUM_STEPS = 500

    # Load weak SFT model
    print(f"\n[1/4] Loading weak SFT model from: {SFT_PATH}")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    import os
    if os.path.exists(SFT_PATH):
        base_model = AutoModelForCausalLM.from_pretrained(
            MODEL_NAME, torch_dtype=torch.float16, device_map="auto"
        )
        model = PeftModel.from_pretrained(base_model, SFT_PATH)
        print("  Loaded weak SFT checkpoint")
    else:
        print("  ERROR: Weak SFT model not found!")
        return {"error": "No weak SFT model"}

    # Reference model
    ref_model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME, torch_dtype=torch.float16, device_map="auto"
    )
    ref_model.eval()
    for p in ref_model.parameters():
        p.requires_grad = False

    # Load data
    print("\n[2/4] Loading training data...")
    train_data = load_training_data()
    random.shuffle(train_data)

    # Initialize VCR-GRPO
    print("\n[3/4] Initializing VCR-GRPO...")
    vcr = VCRGRPO(
        collapse_threshold=COLLAPSE_THRESHOLD,
        use_srr=True,
        use_vgp=True,
        use_pse=True,
    )
    print("  Recovery operators: SRR + VGP + PSE")

    training_stats = {"rewards": [], "advantages": [], "methods": []}

    def format_prompt(example):
        instruction = example.get("instruction", "")
        input_text = example.get("input", "")
        if input_text:
            return f"### Instruction:\n{instruction}\n\n### Input:\n{input_text}\n\n### Response:\n"
        return f"### Instruction:\n{instruction}\n\n### Response:\n"

    # VCR-GRPO training loop
    print(f"\n[4/4] VCR-GRPO training ({NUM_STEPS} steps)...")
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)
    model.train()

    for step in tqdm(range(NUM_STEPS)):
        example = train_data[step % len(train_data)]
        prompt = format_prompt(example)
        reference = example.get("output", "")

        inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=384).to(model.device)
        responses = []

        for _ in range(GROUP_SIZE):
            with torch.no_grad():
                outputs = model.generate(
                    **inputs, max_new_tokens=128, do_sample=True,
                    temperature=0.7, top_p=0.9, pad_token_id=tokenizer.eos_token_id
                )
            resp = tokenizer.decode(outputs[0], skip_special_tokens=True)
            if "### Response:" in resp:
                resp = resp.split("### Response:")[-1].strip()
            else:
                resp = resp[len(prompt):].strip()
            responses.append(resp)

        original_rewards = torch.tensor(
            [compute_tool_calling_reward(r, reference) for r in responses],
            device=model.device
        )

        advantages, recovery_info = vcr.compute_advantages(
            responses=responses,
            reference=reference,
            original_rewards=original_rewards,
            reward_fn=compute_tool_calling_reward,
        )

        training_stats["rewards"].append(original_rewards.mean().item())
        training_stats["advantages"].append(advantages.abs().mean().item())
        training_stats["methods"].append(recovery_info["method"])

        # Policy gradient using per-token log probs over response only + KL penalty
        loss = torch.tensor(0.0, device=model.device, requires_grad=True)
        for resp, adv in zip(responses, advantages):
            if adv.abs() < 1e-8:
                continue
            log_prob = compute_response_log_probs(model, tokenizer, prompt, resp, model.device)
            kl = compute_kl_penalty(model, ref_model, tokenizer, prompt, resp, model.device, kl_coef=0.1)
            loss = loss - adv * log_prob + kl

        if loss.requires_grad:
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        if (step + 1) % 100 == 0:
            stats = vcr.stats.summary()
            print(f"\n  Step {step+1}:")
            print(f"    Collapse: {stats['collapse_rate']}, Recovery: {stats['recovery_rate']}")
            print(f"    SRR: {stats['srr_repairs']}, VGP: {stats['vgp_patches']}, PSE: {stats['pse_extractions']}")

    final_stats = vcr.stats.summary()

    print("\n" + "=" * 60)
    print("ABLATION VCR-GRPO RECOVERY STATS")
    print("=" * 60)
    print(f"  Collapse rate:   {final_stats['collapse_rate']}")
    print(f"  Recovery rate:   {final_stats['recovery_rate']}")
    print(f"  SRR repairs:     {final_stats['srr_repairs']}")
    print(f"  VGP patches:     {final_stats['vgp_patches']}")
    print(f"  PSE extractions: {final_stats['pse_extractions']}")
    print("=" * 60)

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    model.save_pretrained(f"{OUTPUT_DIR}/final")
    tokenizer.save_pretrained(f"{OUTPUT_DIR}/final")

    with open(f"{OUTPUT_DIR}/vcr_stats.json", "w") as f:
        json.dump(final_stats, f, indent=2)

    model_volume.commit()

    return {
        "collapse_rate": vcr.stats.collapse_rate,
        "recovery_rate": vcr.stats.recovery_rate,
        "srr_repairs": vcr.stats.srr_repairs,
        "vgp_patches": vcr.stats.vgp_patches,
        "pse_extractions": vcr.stats.pse_extractions,
    }


@app.function(gpu="A100", image=image, timeout=3600, volumes={MODEL_DIR: model_volume})
def evaluate_ablation(model_type: str = "grpo-weak"):
    """Evaluate ablation models."""
    import torch
    import re
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import PeftModel
    from tqdm import tqdm

    MODEL_NAME = "facebook/opt-350m"

    # Map model_type to path
    model_paths = {
        "sft-weak": f"{MODEL_DIR}/opt350m-sft-weak/final",
        "grpo-weak": f"{MODEL_DIR}/opt350m-grpo-weak/final",
        "vcr-grpo-weak": f"{MODEL_DIR}/opt350m-vcr-grpo-weak/final",
        "sft-medium": f"{MODEL_DIR}/opt350m-sft-medium/final",
        "grpo-medium": f"{MODEL_DIR}/opt350m-grpo-medium/final",
        "vcr-grpo-medium": f"{MODEL_DIR}/opt350m-vcr-grpo-medium/final",
    }
    MODEL_PATH = model_paths.get(model_type, f"{MODEL_DIR}/opt350m-grpo-weak/final")

    print(f"Evaluating ablation model: {MODEL_PATH}")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    tokenizer.pad_token = tokenizer.eos_token

    import os
    if os.path.exists(MODEL_PATH):
        base = AutoModelForCausalLM.from_pretrained(MODEL_NAME, torch_dtype=torch.float16, device_map="auto")
        model = PeftModel.from_pretrained(base, MODEL_PATH)
    else:
        print("Model not found!")
        return {"exact_match": 0, "tool_accuracy": 0}

    model.eval()

    eval_data = load_eval_data()
    correct = 0
    tool_correct = 0

    for example in tqdm(eval_data):
        instruction = example.get("instruction", "")
        input_text = example.get("input", "")
        reference = example.get("output", "")

        if input_text:
            prompt = f"### Instruction:\n{instruction}\n\n### Input:\n{input_text}\n\n### Response:\n"
        else:
            prompt = f"### Instruction:\n{instruction}\n\n### Response:\n"

        inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=384).to(model.device)

        with torch.no_grad():
            outputs = model.generate(**inputs, max_new_tokens=128, do_sample=False, pad_token_id=tokenizer.eos_token_id)

        generated = tokenizer.decode(outputs[0], skip_special_tokens=True)
        if "### Response:" in generated:
            generated = generated.split("### Response:")[-1].strip()
        else:
            generated = generated[len(prompt):].strip()

        if generated.strip() == reference.strip():
            correct += 1

        pattern = r"(\w+_?\w*)\("
        gen_match = re.search(pattern, generated)
        ref_match = re.search(pattern, reference)
        if gen_match and ref_match and gen_match.group(1) == ref_match.group(1):
            tool_correct += 1

    accuracy = correct / len(eval_data) * 100
    tool_acc = tool_correct / len(eval_data) * 100

    print("\n" + "=" * 60)
    print(f"ABLATION EVALUATION: {model_type}")
    print("=" * 60)
    print(f"  Exact Match:   {accuracy:.2f}%")
    print(f"  Tool Accuracy: {tool_acc:.2f}%")
    print("=" * 60)

    return {"exact_match": accuracy, "tool_accuracy": tool_acc}


# =============================================================================
# ABLATION: MEDIUM SFT (2 epochs) — sweet spot for VCR-GRPO
# =============================================================================

@app.function(gpu="A100", image=image, timeout=3600, volumes={MODEL_DIR: model_volume})
def train_sft_medium():
    """
    Medium SFT training (2 epochs) to create the sweet spot for VCR-GRPO.

    1-epoch was too weak (2.10% accuracy), 3-epoch too strong (94.61%).
    2 epochs should land ~40-70% — weak enough for meaningful collapse
    but strong enough for GRPO to learn from recovered signal.
    """
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import LoraConfig
    from trl import SFTTrainer, SFTConfig
    from datasets import Dataset

    print("=" * 60)
    print("ABLATION: Medium SFT Training (2 epochs)")
    print("=" * 60)

    MODEL_NAME = "facebook/opt-350m"
    OUTPUT_DIR = f"{MODEL_DIR}/opt350m-sft-medium"

    # Load model
    print(f"\n[1/4] Loading model: {MODEL_NAME}")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        torch_dtype=torch.float16,
        device_map="auto",
    )

    # LoRA config
    print("\n[2/4] Configuring LoRA...")
    peft_config = LoraConfig(
        r=32,
        lora_alpha=64,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "out_proj"],  # OPT uses out_proj (not o_proj)
    )

    # Load dataset
    print("\n[3/4] Loading ToolBench dataset...")
    train_data = load_training_data()

    def format_sample(sample):
        instruction = sample.get("instruction", "")
        input_text = sample.get("input", "")
        output = sample.get("output", "")

        if input_text:
            text = f"""### Instruction:
{instruction}

### Input:
{input_text}

### Response:
{output}{tokenizer.eos_token}"""
        else:
            text = f"""### Instruction:
{instruction}

### Response:
{output}{tokenizer.eos_token}"""

        return {"text": text}

    formatted = [format_sample(s) for s in train_data]
    hf_dataset = Dataset.from_list(formatted)
    split_data = hf_dataset.train_test_split(test_size=0.1, seed=42)

    # Medium SFT config: 2 epochs
    print("\n[4/4] Starting MEDIUM SFT training (2 epochs)...")
    sft_config = SFTConfig(
        output_dir=OUTPUT_DIR,
        num_train_epochs=2,  # 2 epochs — the sweet spot
        per_device_train_batch_size=8,
        per_device_eval_batch_size=8,
        gradient_accumulation_steps=4,
        learning_rate=2e-5,
        lr_scheduler_type="cosine",
        warmup_ratio=0.1,
        dataset_text_field="text",
        max_length=512,
        fp16=True,
        logging_steps=20,
        eval_strategy="steps",
        eval_steps=100,
        save_strategy="epoch",
        report_to="none",
    )

    trainer = SFTTrainer(
        model=model,
        train_dataset=split_data["train"],
        eval_dataset=split_data["test"],
        args=sft_config,
        processing_class=tokenizer,
        peft_config=peft_config,
    )

    trainer.train()

    eval_result = trainer.evaluate()
    print(f"\nMedium SFT eval loss: {eval_result['eval_loss']:.4f}")

    trainer.save_model(f"{OUTPUT_DIR}/final")
    tokenizer.save_pretrained(f"{OUTPUT_DIR}/final")
    model_volume.commit()

    print(f"\nMedium SFT model saved to: {OUTPUT_DIR}/final")

    return {"status": "success", "eval_loss": eval_result['eval_loss']}


@app.function(gpu="A100", image=image, timeout=14400, volumes={MODEL_DIR: model_volume})
def train_grpo_medium():
    """GRPO training using medium (2-epoch) SFT model."""
    import sys
    sys.path.insert(0, "/root")

    import torch
    import json
    import random
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import PeftModel
    from tqdm import tqdm
    from vcr_grpo import compute_tool_calling_reward

    print("=" * 60)
    print("ABLATION: GRPO Training (medium SFT baseline, 2 epochs)")
    print("=" * 60)

    MODEL_NAME = "facebook/opt-350m"
    SFT_PATH = f"{MODEL_DIR}/opt350m-sft-medium/final"
    OUTPUT_DIR = f"{MODEL_DIR}/opt350m-grpo-medium"

    # Config
    GROUP_SIZE = 4
    LEARNING_RATE = 1e-5
    COLLAPSE_THRESHOLD = 0.01
    NUM_STEPS = 500

    # Load medium SFT model
    print(f"\n[1/3] Loading medium SFT model from: {SFT_PATH}")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    import os
    if os.path.exists(SFT_PATH):
        base_model = AutoModelForCausalLM.from_pretrained(
            MODEL_NAME, torch_dtype=torch.float16, device_map="auto"
        )
        model = PeftModel.from_pretrained(base_model, SFT_PATH)
        print("  Loaded medium SFT checkpoint")
    else:
        print("  ERROR: Medium SFT model not found!")
        return {"error": "No medium SFT model"}

    # Reference model
    ref_model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME, torch_dtype=torch.float16, device_map="auto"
    )
    ref_model.eval()
    for p in ref_model.parameters():
        p.requires_grad = False

    # Load data
    print("\n[2/3] Loading training data...")
    train_data = load_training_data()
    random.shuffle(train_data)

    # Collapse tracking
    collapse_stats = {
        "total_groups": 0,
        "collapsed_groups": 0,
        "all_correct": 0,
        "all_incorrect": 0,
        "rewards": [],
    }

    def format_prompt(example):
        instruction = example.get("instruction", "")
        input_text = example.get("input", "")
        if input_text:
            return f"### Instruction:\n{instruction}\n\n### Input:\n{input_text}\n\n### Response:\n"
        return f"### Instruction:\n{instruction}\n\n### Response:\n"

    # GRPO training loop
    print(f"\n[3/3] GRPO training ({NUM_STEPS} steps)...")
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)
    model.train()

    for step in tqdm(range(NUM_STEPS)):
        example = train_data[step % len(train_data)]
        prompt = format_prompt(example)
        reference = example.get("output", "")

        inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=384).to(model.device)
        responses = []

        for _ in range(GROUP_SIZE):
            with torch.no_grad():
                outputs = model.generate(
                    **inputs, max_new_tokens=128, do_sample=True,
                    temperature=0.7, top_p=0.9, pad_token_id=tokenizer.eos_token_id
                )
            resp = tokenizer.decode(outputs[0], skip_special_tokens=True)
            if "### Response:" in resp:
                resp = resp.split("### Response:")[-1].strip()
            else:
                resp = resp[len(prompt):].strip()
            responses.append(resp)

        rewards = torch.tensor([compute_tool_calling_reward(r, reference) for r in responses], device=model.device)
        mean_r = rewards.mean().item()
        std_r = rewards.std().item()

        collapse_stats["total_groups"] += 1
        collapse_stats["rewards"].append(mean_r)

        if std_r < COLLAPSE_THRESHOLD:
            collapse_stats["collapsed_groups"] += 1
            if mean_r > 0.5:
                collapse_stats["all_correct"] += 1
            else:
                collapse_stats["all_incorrect"] += 1
            advantages = torch.zeros_like(rewards)
        else:
            advantages = (rewards - mean_r) / (std_r + 1e-8)

        # Policy gradient using per-token log probs over response only + KL penalty
        loss = torch.tensor(0.0, device=model.device, requires_grad=True)
        for resp, adv in zip(responses, advantages):
            if adv.abs() < 1e-8:
                continue
            log_prob = compute_response_log_probs(model, tokenizer, prompt, resp, model.device)
            kl = compute_kl_penalty(model, ref_model, tokenizer, prompt, resp, model.device, kl_coef=0.1)
            loss = loss - adv * log_prob + kl

        if loss.requires_grad:
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        if (step + 1) % 100 == 0:
            cr = collapse_stats["collapsed_groups"] / collapse_stats["total_groups"] * 100
            print(f"\n  Step {step+1}: collapse={cr:.1f}%, avg_reward={sum(collapse_stats['rewards'][-100:])/100:.3f}")

    collapse_rate = collapse_stats["collapsed_groups"] / collapse_stats["total_groups"] * 100

    print("\n" + "=" * 60)
    print("MEDIUM GRPO COLLAPSE STATS")
    print("=" * 60)
    print(f"  Collapse rate:  {collapse_rate:.1f}%")
    print(f"  All correct:    {collapse_stats['all_correct']}")
    print(f"  All incorrect:  {collapse_stats['all_incorrect']}")
    print("=" * 60)

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    model.save_pretrained(f"{OUTPUT_DIR}/final")
    tokenizer.save_pretrained(f"{OUTPUT_DIR}/final")

    with open(f"{OUTPUT_DIR}/collapse_stats.json", "w") as f:
        json.dump(collapse_stats, f, indent=2)

    model_volume.commit()

    return {
        "collapse_rate": collapse_rate,
        "all_correct": collapse_stats["all_correct"],
        "all_incorrect": collapse_stats["all_incorrect"],
    }


@app.function(gpu="A100", image=image, timeout=14400, volumes={MODEL_DIR: model_volume})
def train_vcr_grpo_medium():
    """VCR-GRPO training using medium (2-epoch) SFT model."""
    import sys
    sys.path.insert(0, "/root")

    import torch
    import json
    import random
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import PeftModel
    from tqdm import tqdm

    from vcr_grpo import VCRGRPO, compute_tool_calling_reward

    print("=" * 60)
    print("ABLATION: VCR-GRPO Training (medium SFT baseline, 2 epochs)")
    print("=" * 60)

    MODEL_NAME = "facebook/opt-350m"
    SFT_PATH = f"{MODEL_DIR}/opt350m-sft-medium/final"
    OUTPUT_DIR = f"{MODEL_DIR}/opt350m-vcr-grpo-medium"

    # Config
    GROUP_SIZE = 4
    LEARNING_RATE = 1e-5
    COLLAPSE_THRESHOLD = 0.01
    NUM_STEPS = 500

    # Load medium SFT model
    print(f"\n[1/4] Loading medium SFT model from: {SFT_PATH}")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    import os
    if os.path.exists(SFT_PATH):
        base_model = AutoModelForCausalLM.from_pretrained(
            MODEL_NAME, torch_dtype=torch.float16, device_map="auto"
        )
        model = PeftModel.from_pretrained(base_model, SFT_PATH)
        print("  Loaded medium SFT checkpoint")
    else:
        print("  ERROR: Medium SFT model not found!")
        return {"error": "No medium SFT model"}

    # Reference model
    ref_model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME, torch_dtype=torch.float16, device_map="auto"
    )
    ref_model.eval()
    for p in ref_model.parameters():
        p.requires_grad = False

    # Load data
    print("\n[2/4] Loading training data...")
    train_data = load_training_data()
    random.shuffle(train_data)

    # Initialize VCR-GRPO
    print("\n[3/4] Initializing VCR-GRPO...")
    vcr = VCRGRPO(
        collapse_threshold=COLLAPSE_THRESHOLD,
        use_srr=True,
        use_vgp=True,
        use_pse=True,
    )
    print("  Recovery operators: SRR + VGP + PSE")

    training_stats = {"rewards": [], "advantages": [], "methods": []}

    def format_prompt(example):
        instruction = example.get("instruction", "")
        input_text = example.get("input", "")
        if input_text:
            return f"### Instruction:\n{instruction}\n\n### Input:\n{input_text}\n\n### Response:\n"
        return f"### Instruction:\n{instruction}\n\n### Response:\n"

    # VCR-GRPO training loop
    print(f"\n[4/4] VCR-GRPO training ({NUM_STEPS} steps)...")
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)
    model.train()

    for step in tqdm(range(NUM_STEPS)):
        example = train_data[step % len(train_data)]
        prompt = format_prompt(example)
        reference = example.get("output", "")

        inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=384).to(model.device)
        responses = []

        for _ in range(GROUP_SIZE):
            with torch.no_grad():
                outputs = model.generate(
                    **inputs, max_new_tokens=128, do_sample=True,
                    temperature=0.7, top_p=0.9, pad_token_id=tokenizer.eos_token_id
                )
            resp = tokenizer.decode(outputs[0], skip_special_tokens=True)
            if "### Response:" in resp:
                resp = resp.split("### Response:")[-1].strip()
            else:
                resp = resp[len(prompt):].strip()
            responses.append(resp)

        original_rewards = torch.tensor(
            [compute_tool_calling_reward(r, reference) for r in responses],
            device=model.device
        )

        advantages, recovery_info = vcr.compute_advantages(
            responses=responses,
            reference=reference,
            original_rewards=original_rewards,
            reward_fn=compute_tool_calling_reward,
        )

        training_stats["rewards"].append(original_rewards.mean().item())
        training_stats["advantages"].append(advantages.abs().mean().item())
        training_stats["methods"].append(recovery_info["method"])

        # Policy gradient using per-token log probs over response only + KL penalty
        loss = torch.tensor(0.0, device=model.device, requires_grad=True)
        for resp, adv in zip(responses, advantages):
            if adv.abs() < 1e-8:
                continue
            log_prob = compute_response_log_probs(model, tokenizer, prompt, resp, model.device)
            kl = compute_kl_penalty(model, ref_model, tokenizer, prompt, resp, model.device, kl_coef=0.1)
            loss = loss - adv * log_prob + kl

        if loss.requires_grad:
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        if (step + 1) % 100 == 0:
            stats = vcr.stats.summary()
            print(f"\n  Step {step+1}:")
            print(f"    Collapse: {stats['collapse_rate']}, Recovery: {stats['recovery_rate']}")
            print(f"    SRR: {stats['srr_repairs']}, VGP: {stats['vgp_patches']}, PSE: {stats['pse_extractions']}")

    final_stats = vcr.stats.summary()

    print("\n" + "=" * 60)
    print("MEDIUM VCR-GRPO RECOVERY STATS")
    print("=" * 60)
    print(f"  Collapse rate:   {final_stats['collapse_rate']}")
    print(f"  Recovery rate:   {final_stats['recovery_rate']}")
    print(f"  SRR repairs:     {final_stats['srr_repairs']}")
    print(f"  VGP patches:     {final_stats['vgp_patches']}")
    print(f"  PSE extractions: {final_stats['pse_extractions']}")
    print("=" * 60)

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    model.save_pretrained(f"{OUTPUT_DIR}/final")
    tokenizer.save_pretrained(f"{OUTPUT_DIR}/final")

    with open(f"{OUTPUT_DIR}/vcr_stats.json", "w") as f:
        json.dump(final_stats, f, indent=2)

    model_volume.commit()

    return {
        "collapse_rate": vcr.stats.collapse_rate,
        "recovery_rate": vcr.stats.recovery_rate,
        "srr_repairs": vcr.stats.srr_repairs,
        "vgp_patches": vcr.stats.vgp_patches,
        "pse_extractions": vcr.stats.pse_extractions,
    }


@app.function(gpu="A100", image=image, timeout=14400, volumes={MODEL_DIR: model_volume})
def train_operator_ablation(operator: str = "all"):
    """
    Operator ablation: test each recovery operator individually.

    Args:
        operator: "srr", "vgp", "pse", or "all"
    """
    import sys
    sys.path.insert(0, "/root")

    import torch
    import json
    import random
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import PeftModel
    from tqdm import tqdm

    from vcr_grpo import VCRGRPO, compute_tool_calling_reward

    # Set operator flags
    use_srr = operator in ["srr", "all"]
    use_vgp = operator in ["vgp", "all"]
    use_pse = operator in ["pse", "all"]

    print("=" * 60)
    print(f"OPERATOR ABLATION: {operator.upper()}")
    print(f"  SRR: {use_srr}, VGP: {use_vgp}, PSE: {use_pse}")
    print("=" * 60)

    MODEL_NAME = "facebook/opt-350m"
    SFT_PATH = f"{MODEL_DIR}/opt350m-sft-weak/final"
    OUTPUT_DIR = f"{MODEL_DIR}/opt350m-{operator}-only"

    # Config
    GROUP_SIZE = 4
    LEARNING_RATE = 1e-5
    COLLAPSE_THRESHOLD = 0.01
    NUM_STEPS = 300  # Shorter for ablation

    # Load weak SFT model
    print(f"\n[1/3] Loading weak SFT model...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    import os
    if os.path.exists(SFT_PATH):
        base_model = AutoModelForCausalLM.from_pretrained(
            MODEL_NAME, torch_dtype=torch.float16, device_map="auto"
        )
        model = PeftModel.from_pretrained(base_model, SFT_PATH)
        print("  Loaded weak SFT checkpoint")
    else:
        print("  ERROR: Weak SFT model not found! Run weak ablation first.")
        return {"error": "No weak SFT model"}

    # Reference model (frozen) for KL penalty
    ref_model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME, torch_dtype=torch.float16, device_map="auto"
    )
    ref_model.eval()
    for p in ref_model.parameters():
        p.requires_grad = False

    # Load data
    print("\n[2/3] Loading training data...")
    train_data = load_training_data()
    random.shuffle(train_data)

    # Initialize VCR-GRPO with specific operators
    print(f"\n[3/3] Initializing VCR-GRPO ({operator} only)...")
    vcr = VCRGRPO(
        collapse_threshold=COLLAPSE_THRESHOLD,
        use_srr=use_srr,
        use_vgp=use_vgp,
        use_pse=use_pse,
    )

    def format_prompt(example):
        instruction = example.get("instruction", "")
        input_text = example.get("input", "")
        if input_text:
            return f"### Instruction:\n{instruction}\n\n### Input:\n{input_text}\n\n### Response:\n"
        return f"### Instruction:\n{instruction}\n\n### Response:\n"

    # Training loop
    print(f"\nTraining with {operator.upper()} ({NUM_STEPS} steps)...")
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)
    model.train()

    for step in tqdm(range(NUM_STEPS)):
        example = train_data[step % len(train_data)]
        prompt = format_prompt(example)
        reference = example.get("output", "")

        inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=384).to(model.device)
        responses = []

        for _ in range(GROUP_SIZE):
            with torch.no_grad():
                outputs = model.generate(
                    **inputs, max_new_tokens=128, do_sample=True,
                    temperature=0.7, top_p=0.9, pad_token_id=tokenizer.eos_token_id
                )
            resp = tokenizer.decode(outputs[0], skip_special_tokens=True)
            if "### Response:" in resp:
                resp = resp.split("### Response:")[-1].strip()
            else:
                resp = resp[len(prompt):].strip()
            responses.append(resp)

        original_rewards = torch.tensor(
            [compute_tool_calling_reward(r, reference) for r in responses],
            device=model.device
        )

        advantages, recovery_info = vcr.compute_advantages(
            responses=responses,
            reference=reference,
            original_rewards=original_rewards,
            reward_fn=compute_tool_calling_reward,
        )

        # Policy gradient using per-token log probs over response only + KL penalty
        loss = torch.tensor(0.0, device=model.device, requires_grad=True)
        for resp, adv in zip(responses, advantages):
            if adv.abs() < 1e-8:
                continue
            log_prob = compute_response_log_probs(model, tokenizer, prompt, resp, model.device)
            kl = compute_kl_penalty(model, ref_model, tokenizer, prompt, resp, model.device, kl_coef=0.1)
            loss = loss - adv * log_prob + kl

        if loss.requires_grad:
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        if (step + 1) % 100 == 0:
            stats = vcr.stats.summary()
            print(f"\n  Step {step+1}: Collapse={stats['collapse_rate']}, Recovery={stats['recovery_rate']}")

    final_stats = vcr.stats.summary()

    print("\n" + "=" * 60)
    print(f"OPERATOR ABLATION RESULTS: {operator.upper()}")
    print("=" * 60)
    print(f"  Collapse rate:   {final_stats['collapse_rate']}")
    print(f"  Recovery rate:   {final_stats['recovery_rate']}")
    print(f"  SRR repairs:     {final_stats['srr_repairs']}")
    print(f"  VGP patches:     {final_stats['vgp_patches']}")
    print(f"  PSE extractions: {final_stats['pse_extractions']}")
    print("=" * 60)

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    with open(f"{OUTPUT_DIR}/stats.json", "w") as f:
        json.dump({"operator": operator, "stats": final_stats}, f, indent=2)

    model_volume.commit()

    return {
        "operator": operator,
        "collapse_rate": vcr.stats.collapse_rate,
        "recovery_rate": vcr.stats.recovery_rate,
        "srr_repairs": vcr.stats.srr_repairs,
        "vgp_patches": vcr.stats.vgp_patches,
        "pse_extractions": vcr.stats.pse_extractions,
    }


@app.function(image=image, timeout=21600)
def run_operator_ablations():
    """Run all operator ablations: SRR only, VGP only, PSE only."""
    print("\n" + "=" * 60)
    print("OPERATOR ABLATION STUDY")
    print("=" * 60)

    # Run all three operator ablations
    print("\n[1/3] Running SRR-only ablation...")
    srr_result = train_operator_ablation.remote("srr")

    print("\n[2/3] Running VGP-only ablation...")
    vgp_result = train_operator_ablation.remote("vgp")

    print("\n[3/3] Running PSE-only ablation...")
    pse_result = train_operator_ablation.remote("pse")

    print("\n" + "=" * 60)
    print("OPERATOR ABLATION RESULTS")
    print("=" * 60)
    print(f"{'Operator':<12} {'Collapse':<12} {'Recovery':<12} {'SRR':<8} {'VGP':<8} {'PSE':<8}")
    print("-" * 60)
    print(f"{'SRR only':<12} {srr_result['collapse_rate']:<12.1f} {srr_result['recovery_rate']:<12.1f} {srr_result['srr_repairs']:<8} {srr_result['vgp_patches']:<8} {srr_result['pse_extractions']:<8}")
    print(f"{'VGP only':<12} {vgp_result['collapse_rate']:<12.1f} {vgp_result['recovery_rate']:<12.1f} {vgp_result['srr_repairs']:<8} {vgp_result['vgp_patches']:<8} {vgp_result['pse_extractions']:<8}")
    print(f"{'PSE only':<12} {pse_result['collapse_rate']:<12.1f} {pse_result['recovery_rate']:<12.1f} {pse_result['srr_repairs']:<8} {pse_result['vgp_patches']:<8} {pse_result['pse_extractions']:<8}")
    print("-" * 60)
    print("All (VCR-GRPO): 43.0% collapse, 82.9% recovery (from previous run)")
    print("=" * 60)

    return {
        "srr": srr_result,
        "vgp": vgp_result,
        "pse": pse_result,
    }


@app.function(image=image, timeout=21600)
def run_ablation():
    """Run ablation study with weak SFT baseline."""
    print("\n" + "=" * 60)
    print("ABLATION STUDY: Weak SFT (1 epoch) Baseline")
    print("=" * 60)

    # Step 1: Weak SFT Training
    print("\n[PHASE 1] Weak SFT Training (1 epoch)...")
    sft_result = train_sft_weak.remote()
    print(f"Weak SFT complete: eval_loss={sft_result['eval_loss']:.4f}")

    # Step 2: GRPO Training
    print("\n[PHASE 2] GRPO Training (weak baseline)...")
    grpo_result = train_grpo_ablation.remote()
    print(f"GRPO complete: collapse_rate={grpo_result['collapse_rate']:.1f}%")
    print(f"  All correct: {grpo_result['all_correct']}, All incorrect: {grpo_result['all_incorrect']}")

    # Step 3: VCR-GRPO Training
    print("\n[PHASE 3] VCR-GRPO Training (weak baseline)...")
    vcr_result = train_vcr_grpo_ablation.remote()
    print(f"VCR-GRPO complete: recovery_rate={vcr_result['recovery_rate']:.1f}%")

    # Step 4: Evaluation
    print("\n[PHASE 4] Evaluation...")
    sft_eval = evaluate_ablation.remote("sft-weak")
    grpo_eval = evaluate_ablation.remote("grpo-weak")
    vcr_eval = evaluate_ablation.remote("vcr-grpo-weak")

    print("\n" + "=" * 60)
    print("ABLATION RESULTS (Weak SFT Baseline)")
    print("=" * 60)
    print(f"Weak SFT Accuracy:  {sft_eval['exact_match']:.2f}%")
    print(f"GRPO Accuracy:      {grpo_eval['exact_match']:.2f}%")
    print(f"VCR-GRPO Accuracy:  {vcr_eval['exact_match']:.2f}%")
    print("-" * 60)
    print(f"GRPO Collapse:      {grpo_result['collapse_rate']:.1f}%")
    print(f"  - All correct:    {grpo_result['all_correct']}")
    print(f"  - All incorrect:  {grpo_result['all_incorrect']}")
    print(f"VCR-GRPO Recovery:  {vcr_result['recovery_rate']:.1f}%")
    print(f"  - SRR repairs:    {vcr_result['srr_repairs']}")
    print(f"  - VGP patches:    {vcr_result['vgp_patches']}")
    print(f"  - PSE extracts:   {vcr_result['pse_extractions']}")
    print("=" * 60)

    # Compare with strong baseline
    print("\nCOMPARISON WITH STRONG BASELINE (3 epochs):")
    print("  Strong SFT: 92.60%, GRPO collapse: 66.8%, VCR recovery: 0.3%")
    print("=" * 60)

    return {
        "sft_weak": sft_eval,
        "grpo_weak": grpo_eval,
        "vcr_grpo_weak": vcr_eval,
        "grpo_collapse": grpo_result["collapse_rate"],
        "vcr_recovery": vcr_result["recovery_rate"],
    }


@app.function(image=image, timeout=21600)
def run_ablation_medium():
    """Run ablation study with medium SFT baseline (2 epochs)."""
    print("\n" + "=" * 60)
    print("ABLATION STUDY: Medium SFT (2 epochs) Baseline")
    print("=" * 60)

    # Step 1: Medium SFT Training
    print("\n[PHASE 1] Medium SFT Training (2 epochs)...")
    sft_result = train_sft_medium.remote()
    print(f"Medium SFT complete: eval_loss={sft_result['eval_loss']:.4f}")

    # Step 2: GRPO Training
    print("\n[PHASE 2] GRPO Training (medium baseline)...")
    grpo_result = train_grpo_medium.remote()
    print(f"GRPO complete: collapse_rate={grpo_result['collapse_rate']:.1f}%")
    print(f"  All correct: {grpo_result['all_correct']}, All incorrect: {grpo_result['all_incorrect']}")

    # Step 3: VCR-GRPO Training
    print("\n[PHASE 3] VCR-GRPO Training (medium baseline)...")
    vcr_result = train_vcr_grpo_medium.remote()
    print(f"VCR-GRPO complete: recovery_rate={vcr_result['recovery_rate']:.1f}%")

    # Step 4: Evaluation
    print("\n[PHASE 4] Evaluation...")
    sft_eval = evaluate_ablation.remote("sft-medium")
    grpo_eval = evaluate_ablation.remote("grpo-medium")
    vcr_eval = evaluate_ablation.remote("vcr-grpo-medium")

    print("\n" + "=" * 60)
    print("ABLATION RESULTS (Medium SFT Baseline — 2 epochs)")
    print("=" * 60)
    print(f"Medium SFT Accuracy:  {sft_eval['exact_match']:.2f}% (tool: {sft_eval['tool_accuracy']:.2f}%)")
    print(f"GRPO Accuracy:        {grpo_eval['exact_match']:.2f}% (tool: {grpo_eval['tool_accuracy']:.2f}%)")
    print(f"VCR-GRPO Accuracy:    {vcr_eval['exact_match']:.2f}% (tool: {vcr_eval['tool_accuracy']:.2f}%)")
    print("-" * 60)
    print(f"GRPO Collapse:        {grpo_result['collapse_rate']:.1f}%")
    print(f"  - All correct:      {grpo_result['all_correct']}")
    print(f"  - All incorrect:    {grpo_result['all_incorrect']}")
    print(f"VCR-GRPO Recovery:    {vcr_result['recovery_rate']:.1f}%")
    print(f"  - SRR repairs:      {vcr_result['srr_repairs']}")
    print(f"  - VGP patches:      {vcr_result['vgp_patches']}")
    print(f"  - PSE extracts:     {vcr_result['pse_extractions']}")
    print("=" * 60)

    # Compare with all baselines
    print("\nCOMPARISON ACROSS ALL BASELINES:")
    print(f"  Strong SFT (3ep): 94.61% acc, 69.6% collapse, 0.3% recovery")
    print(f"  Weak SFT   (1ep): 2.10% acc,  28.6% collapse, 69.9% recovery")
    print(f"  Medium SFT (2ep): {sft_eval['exact_match']:.2f}% acc, {grpo_result['collapse_rate']:.1f}% collapse, {vcr_result['recovery_rate']:.1f}% recovery")
    print("=" * 60)

    return {
        "sft_medium": sft_eval,
        "grpo_medium": grpo_eval,
        "vcr_grpo_medium": vcr_eval,
        "grpo_collapse": grpo_result["collapse_rate"],
        "grpo_all_correct": grpo_result["all_correct"],
        "grpo_all_incorrect": grpo_result["all_incorrect"],
        "vcr_recovery": vcr_result["recovery_rate"],
        "vcr_srr_repairs": vcr_result["srr_repairs"],
        "vcr_vgp_patches": vcr_result["vgp_patches"],
        "vcr_pse_extractions": vcr_result["pse_extractions"],
    }


# =============================================================================
# ACCURACY EXPERIMENT (for arXiv submission)
# =============================================================================

@app.function(gpu="A100", image=image, timeout=21600, volumes={MODEL_DIR: model_volume})
def run_accuracy_experiment():
    """
    Run experiment to show VCR-GRPO improves final accuracy, not just recovery.

    Compares:
    - SFT baseline (weak, 1 epoch)
    - SFT + GRPO (vanilla)
    - SFT + VCR-GRPO (with recovery)

    Returns accuracy for each approach.
    """
    print("=" * 60)
    print("ACCURACY EXPERIMENT")
    print("  Goal: Show VCR-GRPO improves final accuracy")
    print("=" * 60)

    results = {}

    # Step 1: Weak SFT baseline (1 epoch)
    print("\n[1/6] Training weak SFT (1 epoch)...")
    sft_result = train_sft_weak.remote()
    print(f"  SFT complete: {sft_result}")

    # Step 2: Evaluate SFT
    print("\n[2/6] Evaluating SFT...")
    sft_eval = evaluate_ablation.remote("sft-weak")
    results["sft"] = sft_eval["exact_match"]
    print(f"  SFT Accuracy: {results['sft']:.1f}%")

    # Step 3: GRPO (vanilla) - uses sft-weak as base
    print("\n[3/6] Training GRPO...")
    grpo_result = train_grpo_ablation.remote()
    print(f"  GRPO complete: collapse_rate={grpo_result['collapse_rate']:.1f}%")

    # Step 4: Evaluate GRPO
    print("\n[4/6] Evaluating GRPO...")
    grpo_eval = evaluate_ablation.remote("grpo-weak")
    results["grpo"] = grpo_eval["exact_match"]
    print(f"  GRPO Accuracy: {results['grpo']:.1f}%")

    # Step 5: VCR-GRPO (with recovery) - uses sft-weak as base
    print("\n[5/6] Training VCR-GRPO...")
    vcr_result = train_vcr_grpo_ablation.remote()
    print(f"  VCR-GRPO complete: recovery_rate={vcr_result['recovery_rate']:.1f}%")

    # Step 6: Evaluate VCR-GRPO
    print("\n[6/6] Evaluating VCR-GRPO...")
    vcr_eval = evaluate_ablation.remote("vcr-grpo-weak")
    results["vcr_grpo"] = vcr_eval["exact_match"]
    print(f"  VCR-GRPO Accuracy: {results['vcr_grpo']:.1f}%")

    # Summary
    print(f"\n{'=' * 60}")
    print("ACCURACY EXPERIMENT RESULTS")
    print(f"{'=' * 60}")
    print(f"  SFT (weak):    {results['sft']:.1f}%")
    print(f"  + GRPO:        {results['grpo']:.1f}% ({results['grpo'] - results['sft']:+.1f}%)")
    print(f"  + VCR-GRPO:    {results['vcr_grpo']:.1f}% ({results['vcr_grpo'] - results['sft']:+.1f}%)")
    print(f"\n  VCR-GRPO vs GRPO: {results['vcr_grpo'] - results['grpo']:+.1f}%")
    print(f"{'=' * 60}")

    # Also include training stats
    results["grpo_collapse_rate"] = grpo_result["collapse_rate"]
    results["vcr_recovery_rate"] = vcr_result["recovery_rate"]
    results["vcr_srr_repairs"] = vcr_result.get("srr_repairs", 0)
    results["vcr_vgp_patches"] = vcr_result.get("vgp_patches", 0)
    results["vcr_pse_extractions"] = vcr_result.get("pse_extractions", 0)

    # Save results to volume for later retrieval
    import json, os
    results_dir = f"{MODEL_DIR}/results"
    os.makedirs(results_dir, exist_ok=True)
    with open(f"{results_dir}/accuracy_experiment.json", "w") as f:
        json.dump(results, f, indent=2)
    model_volume.commit()
    print(f"\nResults saved to {results_dir}/accuracy_experiment.json")

    return results


@app.function(image=image, timeout=21600)
def run_full_pipeline():
    """Full pipeline: SFT -> GRPO -> VCR-GRPO -> Evaluate (runs on Modal)."""
    print("\n" + "=" * 60)
    print("VCR-GRPO Training Pipeline on Modal (A100)")
    print("=" * 60)

    # Step 1: SFT Training
    print("\n[PHASE 1] SFT Training...")
    sft_result = train_sft.remote()
    print(f"SFT complete: eval_loss={sft_result['eval_loss']:.4f}")

    # Step 2: GRPO Training (baseline with collapse)
    print("\n[PHASE 2] GRPO Training (baseline with collapse)...")
    grpo_result = train_grpo.remote()
    print(f"GRPO complete: collapse_rate={grpo_result['collapse_rate']:.1f}%")

    # Step 3: VCR-GRPO Training (with recovery)
    print("\n[PHASE 3] VCR-GRPO Training (with recovery operators)...")
    vcr_result = train_vcr_grpo.remote()
    print(f"VCR-GRPO complete: recovery_rate={vcr_result['recovery_rate']:.1f}%")

    # Step 4: Evaluation
    print("\n[PHASE 4] Evaluation...")
    sft_eval = evaluate.remote("sft")
    grpo_eval = evaluate.remote("grpo")
    vcr_eval = evaluate.remote("vcr-grpo")

    print("\n" + "=" * 60)
    print("FINAL RESULTS")
    print("=" * 60)
    print(f"SFT Accuracy:      {sft_eval['exact_match']:.2f}% (Jhandi baseline: 77.55%)")
    print(f"GRPO Accuracy:     {grpo_eval['exact_match']:.2f}%")
    print(f"VCR-GRPO Accuracy: {vcr_eval['exact_match']:.2f}%")
    print("-" * 60)
    print(f"GRPO Collapse Rate:    {grpo_result['collapse_rate']:.1f}%")
    print(f"VCR-GRPO Recovery:     {vcr_result['recovery_rate']:.1f}%")
    print(f"  - SRR repairs:       {vcr_result['srr_repairs']}")
    print(f"  - VGP patches:       {vcr_result['vgp_patches']}")
    print(f"  - PSE extractions:   {vcr_result['pse_extractions']}")
    print("=" * 60)

    return {
        "sft": sft_eval,
        "grpo": grpo_eval,
        "vcr_grpo": vcr_eval,
        "grpo_collapse_rate": grpo_result['collapse_rate'],
        "vcr_recovery_rate": vcr_result['recovery_rate'],
    }


# =============================================================================
# ACCURACY EXPERIMENT v2 — ToolRL-inspired fine-grained reward + longer training
# =============================================================================

@app.function(image=image, gpu="A100", volumes={MODEL_DIR: model_volume}, timeout=28800)
def train_grpo_accuracy_v2():
    """
    GRPO with fine-grained reward, G=8, 5000 steps on medium SFT baseline.
    This is the control arm — no VCR-GRPO recovery.
    """
    import torch, json, random, os, re
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import PeftModel
    from tqdm import tqdm

    MODEL_NAME = "facebook/opt-350m"
    SFT_PATH = f"{MODEL_DIR}/opt350m-sft-medium/final"
    GROUP_SIZE = 8
    LEARNING_RATE = 1e-5
    COLLAPSE_THRESHOLD = 0.01
    NUM_STEPS = 5000
    EVAL_EVERY = 500

    from vcr_grpo import compute_tool_calling_reward

    print("=" * 60)
    print("GRPO v2 — Fine-grained reward, G=8, 5000 steps")
    print("=" * 60)

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    base_model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME, torch_dtype=torch.float16, device_map="auto"
    )
    if os.path.exists(SFT_PATH):
        model = PeftModel.from_pretrained(base_model, SFT_PATH)
        print(f"  Loaded medium SFT checkpoint from {SFT_PATH}")
    else:
        print("  ERROR: Medium SFT model not found!")
        return {"error": "no SFT model"}

    ref_model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME, torch_dtype=torch.float16, device_map="auto"
    )
    ref_model.eval()
    for p in ref_model.parameters():
        p.requires_grad = False

    def load_training_data():
        with open("/root/toolbench_train.json", "r") as f:
            return json.load(f)

    def load_eval_data():
        with open("/root/toolbench_eval.json", "r") as f:
            return json.load(f)

    def format_prompt(example):
        instruction = example.get("instruction", "")
        input_text = example.get("input", "")
        if input_text:
            return f"### Instruction:\n{instruction}\n\n### Input:\n{input_text}\n\n### Response:\n"
        return f"### Instruction:\n{instruction}\n\n### Response:\n"

    def compute_response_log_probs(mdl, tok, prompt_text, response_text, device):
        full_text = prompt_text + response_text
        enc = tok(full_text, return_tensors="pt", truncation=True, max_length=512).to(device)
        prompt_enc = tok(prompt_text, return_tensors="pt", truncation=True, max_length=384)
        prompt_len = prompt_enc.input_ids.shape[1]
        with torch.amp.autocast("cuda"):
            outputs = mdl(**enc)
        logits = outputs.logits[:, prompt_len - 1:-1, :]
        target_ids = enc.input_ids[:, prompt_len:]
        log_probs = torch.log_softmax(logits, dim=-1)
        token_log_probs = log_probs.gather(2, target_ids.unsqueeze(-1)).squeeze(-1)
        return token_log_probs.sum()

    def compute_kl_penalty(mdl, ref_mdl, tok, prompt_text, response_text, device, kl_coef=0.1):
        full_text = prompt_text + response_text
        enc = tok(full_text, return_tensors="pt", truncation=True, max_length=512).to(device)
        prompt_enc = tok(prompt_text, return_tensors="pt", truncation=True, max_length=384)
        prompt_len = prompt_enc.input_ids.shape[1]
        with torch.no_grad():
            ref_out = ref_mdl(**enc)
        with torch.amp.autocast("cuda"):
            mdl_out = mdl(**enc)
        mdl_logp = torch.log_softmax(mdl_out.logits[:, prompt_len - 1:-1, :], dim=-1)
        ref_logp = torch.log_softmax(ref_out.logits[:, prompt_len - 1:-1, :], dim=-1)
        target_ids = enc.input_ids[:, prompt_len:]
        mdl_tok = mdl_logp.gather(2, target_ids.unsqueeze(-1)).squeeze(-1)
        ref_tok = ref_logp.gather(2, target_ids.unsqueeze(-1)).squeeze(-1)
        kl = (mdl_tok - ref_tok).mean()
        return kl_coef * kl

    def quick_eval(mdl, tok, eval_data, n=200):
        """Quick accuracy evaluation on n samples."""
        mdl.eval()
        correct = 0
        total = min(n, len(eval_data))
        for i in range(total):
            ex = eval_data[i]
            prompt = format_prompt(ex)
            reference = ex.get("output", "")
            inputs = tok(prompt, return_tensors="pt", truncation=True, max_length=384).to(mdl.device)
            with torch.no_grad():
                outputs = mdl.generate(
                    **inputs, max_new_tokens=128, do_sample=False,
                    pad_token_id=tok.eos_token_id
                )
            resp = tok.decode(outputs[0], skip_special_tokens=True)
            if "### Response:" in resp:
                resp = resp.split("### Response:")[-1].strip()
            gen_clean = re.sub(r'\s+', '', resp)
            ref_clean = re.sub(r'\s+', '', reference)
            if gen_clean == ref_clean:
                correct += 1
        mdl.train()
        return 100.0 * correct / total

    train_data = load_training_data()
    eval_data = load_eval_data()
    random.shuffle(train_data)
    print(f"  {len(train_data)} train, {len(eval_data)} eval samples")

    collapse_stats = {
        "total_groups": 0, "collapsed_groups": 0,
        "all_correct": 0, "all_incorrect": 0, "rewards": [],
    }
    accuracy_log = []

    # Initial eval
    init_acc = quick_eval(model, tokenizer, eval_data)
    accuracy_log.append({"step": 0, "accuracy": init_acc})
    print(f"  Initial accuracy: {init_acc:.2f}%")

    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)
    model.train()

    for step in tqdm(range(NUM_STEPS)):
        example = train_data[step % len(train_data)]
        prompt = format_prompt(example)
        reference = example.get("output", "")

        inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=384).to(model.device)
        responses = []
        for _ in range(GROUP_SIZE):
            with torch.no_grad():
                outputs = model.generate(
                    **inputs, max_new_tokens=128, do_sample=True,
                    temperature=0.7, top_p=0.9, pad_token_id=tokenizer.eos_token_id
                )
            resp = tokenizer.decode(outputs[0], skip_special_tokens=True)
            if "### Response:" in resp:
                resp = resp.split("### Response:")[-1].strip()
            else:
                resp = resp[len(prompt):].strip()
            responses.append(resp)

        rewards = torch.tensor(
            [compute_tool_calling_reward(r, reference) for r in responses],
            device=model.device
        )
        mean_r = rewards.mean().item()
        std_r = rewards.std().item()

        collapse_stats["total_groups"] += 1
        collapse_stats["rewards"].append(mean_r)

        if std_r < COLLAPSE_THRESHOLD:
            collapse_stats["collapsed_groups"] += 1
            if mean_r > 0.5:
                collapse_stats["all_correct"] += 1
            else:
                collapse_stats["all_incorrect"] += 1
            advantages = torch.zeros_like(rewards)
        else:
            advantages = (rewards - mean_r) / (std_r + 1e-8)

        loss = torch.tensor(0.0, device=model.device, requires_grad=True)
        for resp, adv in zip(responses, advantages):
            if adv.abs() < 1e-8:
                continue
            log_prob = compute_response_log_probs(model, tokenizer, prompt, resp, model.device)
            kl = compute_kl_penalty(model, ref_model, tokenizer, prompt, resp, model.device, kl_coef=0.1)
            loss = loss - adv * log_prob + kl

        if loss.requires_grad:
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        if (step + 1) % 100 == 0:
            cr = collapse_stats["collapsed_groups"] / collapse_stats["total_groups"] * 100
            print(f"\n  Step {step+1}: collapse={cr:.1f}%, avg_reward={sum(collapse_stats['rewards'][-100:])/100:.3f}")

        # Periodic evaluation
        if (step + 1) % EVAL_EVERY == 0:
            acc = quick_eval(model, tokenizer, eval_data)
            accuracy_log.append({"step": step + 1, "accuracy": acc})
            print(f"  >>> Accuracy at step {step+1}: {acc:.2f}%")

    # Save model
    save_path = f"{MODEL_DIR}/opt350m-grpo-v2/final"
    model.save_pretrained(save_path)
    tokenizer.save_pretrained(save_path)
    model_volume.commit()
    print(f"  Saved GRPO v2 model to {save_path}")

    collapse_rate = collapse_stats["collapsed_groups"] / collapse_stats["total_groups"] * 100

    print("\n" + "=" * 60)
    print("GRPO v2 RESULTS")
    print("=" * 60)
    print(f"  Collapse rate: {collapse_rate:.1f}%")
    print(f"  All correct: {collapse_stats['all_correct']}")
    print(f"  All incorrect: {collapse_stats['all_incorrect']}")
    print(f"  Accuracy progression:")
    for entry in accuracy_log:
        print(f"    Step {entry['step']:5d}: {entry['accuracy']:.2f}%")
    print("=" * 60)

    return {
        "collapse_rate": collapse_rate,
        "collapsed_groups": collapse_stats["collapsed_groups"],
        "all_correct": collapse_stats["all_correct"],
        "all_incorrect": collapse_stats["all_incorrect"],
        "accuracy_log": accuracy_log,
    }


@app.function(image=image, gpu="A100", volumes={MODEL_DIR: model_volume}, timeout=28800)
def train_vcr_grpo_accuracy_v2():
    """
    VCR-GRPO with fine-grained reward, G=8, 5000 steps on medium SFT baseline.
    This is the treatment arm — with VCR-GRPO recovery.
    """
    import torch, json, random, os, re
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import PeftModel
    from tqdm import tqdm

    MODEL_NAME = "facebook/opt-350m"
    SFT_PATH = f"{MODEL_DIR}/opt350m-sft-medium/final"
    GROUP_SIZE = 8
    LEARNING_RATE = 1e-5
    COLLAPSE_THRESHOLD = 0.01
    NUM_STEPS = 5000
    EVAL_EVERY = 500

    from vcr_grpo import VCRGRPO, compute_tool_calling_reward

    print("=" * 60)
    print("VCR-GRPO v2 — Fine-grained reward + recovery, G=8, 5000 steps")
    print("=" * 60)

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    base_model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME, torch_dtype=torch.float16, device_map="auto"
    )
    if os.path.exists(SFT_PATH):
        model = PeftModel.from_pretrained(base_model, SFT_PATH)
        print(f"  Loaded medium SFT checkpoint from {SFT_PATH}")
    else:
        print("  ERROR: Medium SFT model not found!")
        return {"error": "no SFT model"}

    ref_model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME, torch_dtype=torch.float16, device_map="auto"
    )
    ref_model.eval()
    for p in ref_model.parameters():
        p.requires_grad = False

    def load_training_data():
        with open("/root/toolbench_train.json", "r") as f:
            return json.load(f)

    def load_eval_data():
        with open("/root/toolbench_eval.json", "r") as f:
            return json.load(f)

    def format_prompt(example):
        instruction = example.get("instruction", "")
        input_text = example.get("input", "")
        if input_text:
            return f"### Instruction:\n{instruction}\n\n### Input:\n{input_text}\n\n### Response:\n"
        return f"### Instruction:\n{instruction}\n\n### Response:\n"

    def compute_response_log_probs(mdl, tok, prompt_text, response_text, device):
        full_text = prompt_text + response_text
        enc = tok(full_text, return_tensors="pt", truncation=True, max_length=512).to(device)
        prompt_enc = tok(prompt_text, return_tensors="pt", truncation=True, max_length=384)
        prompt_len = prompt_enc.input_ids.shape[1]
        with torch.amp.autocast("cuda"):
            outputs = mdl(**enc)
        logits = outputs.logits[:, prompt_len - 1:-1, :]
        target_ids = enc.input_ids[:, prompt_len:]
        log_probs = torch.log_softmax(logits, dim=-1)
        token_log_probs = log_probs.gather(2, target_ids.unsqueeze(-1)).squeeze(-1)
        return token_log_probs.sum()

    def compute_kl_penalty(mdl, ref_mdl, tok, prompt_text, response_text, device, kl_coef=0.1):
        full_text = prompt_text + response_text
        enc = tok(full_text, return_tensors="pt", truncation=True, max_length=512).to(device)
        prompt_enc = tok(prompt_text, return_tensors="pt", truncation=True, max_length=384)
        prompt_len = prompt_enc.input_ids.shape[1]
        with torch.no_grad():
            ref_out = ref_mdl(**enc)
        with torch.amp.autocast("cuda"):
            mdl_out = mdl(**enc)
        mdl_logp = torch.log_softmax(mdl_out.logits[:, prompt_len - 1:-1, :], dim=-1)
        ref_logp = torch.log_softmax(ref_out.logits[:, prompt_len - 1:-1, :], dim=-1)
        target_ids = enc.input_ids[:, prompt_len:]
        mdl_tok = mdl_logp.gather(2, target_ids.unsqueeze(-1)).squeeze(-1)
        ref_tok = ref_logp.gather(2, target_ids.unsqueeze(-1)).squeeze(-1)
        kl = (mdl_tok - ref_tok).mean()
        return kl_coef * kl

    def quick_eval(mdl, tok, eval_data, n=200):
        mdl.eval()
        correct = 0
        total = min(n, len(eval_data))
        for i in range(total):
            ex = eval_data[i]
            prompt = format_prompt(ex)
            reference = ex.get("output", "")
            inputs = tok(prompt, return_tensors="pt", truncation=True, max_length=384).to(mdl.device)
            with torch.no_grad():
                outputs = mdl.generate(
                    **inputs, max_new_tokens=128, do_sample=False,
                    pad_token_id=tok.eos_token_id
                )
            resp = tok.decode(outputs[0], skip_special_tokens=True)
            if "### Response:" in resp:
                resp = resp.split("### Response:")[-1].strip()
            gen_clean = re.sub(r'\s+', '', resp)
            ref_clean = re.sub(r'\s+', '', reference)
            if gen_clean == ref_clean:
                correct += 1
        mdl.train()
        return 100.0 * correct / total

    train_data = load_training_data()
    eval_data = load_eval_data()
    random.shuffle(train_data)

    # Initialize VCR-GRPO
    vcr = VCRGRPO(
        srr_weight=0.3, vgp_weight=0.4, pse_weight=0.3,
        collapse_threshold=COLLAPSE_THRESHOLD,
    )

    accuracy_log = []

    init_acc = quick_eval(model, tokenizer, eval_data)
    accuracy_log.append({"step": 0, "accuracy": init_acc})
    print(f"  Initial accuracy: {init_acc:.2f}%")

    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)
    model.train()

    for step in tqdm(range(NUM_STEPS)):
        example = train_data[step % len(train_data)]
        prompt = format_prompt(example)
        reference = example.get("output", "")

        inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=384).to(model.device)
        responses = []
        for _ in range(GROUP_SIZE):
            with torch.no_grad():
                outputs = model.generate(
                    **inputs, max_new_tokens=128, do_sample=True,
                    temperature=0.7, top_p=0.9, pad_token_id=tokenizer.eos_token_id
                )
            resp = tokenizer.decode(outputs[0], skip_special_tokens=True)
            if "### Response:" in resp:
                resp = resp.split("### Response:")[-1].strip()
            else:
                resp = resp[len(prompt):].strip()
            responses.append(resp)

        rewards = torch.tensor(
            [compute_tool_calling_reward(r, reference) for r in responses],
            device=model.device
        )

        # VCR-GRPO: compute advantages with recovery
        advantages, recovery_info = vcr.compute_advantages(
            responses=responses,
            rewards=rewards.tolist(),
            reference=reference,
            reward_fn=compute_tool_calling_reward,
            group_size=GROUP_SIZE,
        )
        advantages = advantages.to(model.device)

        loss = torch.tensor(0.0, device=model.device, requires_grad=True)
        for resp, adv in zip(responses, advantages):
            if adv.abs() < 1e-8:
                continue
            log_prob = compute_response_log_probs(model, tokenizer, prompt, resp, model.device)
            kl = compute_kl_penalty(model, ref_model, tokenizer, prompt, resp, model.device, kl_coef=0.1)
            loss = loss - adv * log_prob + kl

        if loss.requires_grad:
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        if (step + 1) % 100 == 0:
            stats = vcr.stats
            cr = stats.collapsed_groups / max(stats.total_groups, 1) * 100
            rr = stats.recovered_groups / max(stats.collapsed_groups, 1) * 100
            print(f"\n  Step {step+1}: collapse={cr:.1f}%, recovery={rr:.1f}%")

        if (step + 1) % EVAL_EVERY == 0:
            acc = quick_eval(model, tokenizer, eval_data)
            accuracy_log.append({"step": step + 1, "accuracy": acc})
            print(f"  >>> Accuracy at step {step+1}: {acc:.2f}%")

    # Save model
    save_path = f"{MODEL_DIR}/opt350m-vcr-grpo-v2/final"
    model.save_pretrained(save_path)
    tokenizer.save_pretrained(save_path)
    model_volume.commit()

    final_stats = vcr.stats
    collapse_rate = final_stats.collapsed_groups / max(final_stats.total_groups, 1) * 100
    recovery_rate = final_stats.recovered_groups / max(final_stats.collapsed_groups, 1) * 100

    print("\n" + "=" * 60)
    print("VCR-GRPO v2 RESULTS")
    print("=" * 60)
    print(f"  Collapse rate: {collapse_rate:.1f}%")
    print(f"  Recovery rate: {recovery_rate:.1f}%")
    print(f"  Accuracy progression:")
    for entry in accuracy_log:
        print(f"    Step {entry['step']:5d}: {entry['accuracy']:.2f}%")
    print("=" * 60)

    return {
        "collapse_rate": collapse_rate,
        "recovery_rate": recovery_rate,
        "collapsed_groups": final_stats.collapsed_groups,
        "recovered_groups": final_stats.recovered_groups,
        "accuracy_log": accuracy_log,
    }


@app.function(image=image, gpu="A100", volumes={MODEL_DIR: model_volume}, timeout=57600)
def run_accuracy_v2():
    """
    Orchestrator: runs GRPO v2 then VCR-GRPO v2 sequentially.
    Both start from the same medium SFT checkpoint.

    Runs everything in a SINGLE function (no .remote()) so it survives
    laptop disconnection when launched with --detach.
    """
    print("=" * 60)
    print("ACCURACY EXPERIMENT v2")
    print("Fine-grained reward + G=8 + 5000 steps")
    print("=" * 60)

    print("\n[1/2] Training GRPO v2 (control)...")
    grpo_result = train_grpo_accuracy_v2.local()

    print("\n[2/2] Training VCR-GRPO v2 (treatment)...")
    vcr_result = train_vcr_grpo_accuracy_v2.local()

    print("\n" + "=" * 60)
    print("ACCURACY EXPERIMENT v2 — FINAL COMPARISON")
    print("=" * 60)

    grpo_log = grpo_result["accuracy_log"]
    vcr_log = vcr_result["accuracy_log"]

    print(f"\n{'Step':>6} | {'GRPO':>10} | {'VCR-GRPO':>10} | {'Delta':>8}")
    print("-" * 42)
    for g, v in zip(grpo_log, vcr_log):
        delta = v["accuracy"] - g["accuracy"]
        sign = "+" if delta > 0 else ""
        print(f"{g['step']:>6} | {g['accuracy']:>9.2f}% | {v['accuracy']:>9.2f}% | {sign}{delta:.2f}%")

    print(f"\nGRPO collapse rate:    {grpo_result['collapse_rate']:.1f}%")
    print(f"VCR-GRPO collapse:     {vcr_result['collapse_rate']:.1f}%")
    print(f"VCR-GRPO recovery:     {vcr_result['recovery_rate']:.1f}%")
    print("=" * 60)

    return {
        "grpo": grpo_result,
        "vcr_grpo": vcr_result,
    }


# =============================================================================
# MAIN ENTRYPOINT
# =============================================================================

@app.local_entrypoint()
def main(mode: str = "full"):
    """
    Run VCR-GRPO training pipeline on Modal (A100).

    Modes:
      full           - Full pipeline: SFT -> GRPO -> VCR-GRPO -> Evaluate
      ablation       - Ablation study with weak SFT baseline (1 epoch)
      ablation2      - Ablation study with medium SFT baseline (2 epochs)
      operator       - Operator ablation study (SRR/VGP/PSE individually)
      accuracy       - Full accuracy experiment for arXiv submission
      accuracy2      - Accuracy v2: fine-grained reward + G=8 + 5000 steps
    """
    if mode == "ablation":
        return run_ablation.remote()
    elif mode == "ablation2":
        return run_ablation_medium.remote()
    elif mode == "operator":
        return run_operator_ablations.remote()
    elif mode == "accuracy":
        return run_accuracy_experiment.remote()
    elif mode == "accuracy2":
        return run_accuracy_v2.remote()
    elif mode == "full":
        return run_full_pipeline.remote()
    else:
        print(f"Unknown mode: {mode}")
        print("Valid modes: full, ablation, ablation2, operator, accuracy, accuracy2")
        return None
