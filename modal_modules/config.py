"""
Modal Configuration (DEPRECATED)
=================================
App setup, image, volumes, and constants.

DEPRECATED: This module is superseded by modal_app.py which is the canonical
training script. modal_app.py contains all training functions with correct
KL penalties, per-token log probs, and consistent hyperparameters.
Do not use this module for new experiments.
"""

import modal

# Modal App
app = modal.App("vcr-grpo")

# Persistent volume for trained models
model_volume = modal.Volume.from_name("vcr-grpo-models", create_if_missing=True)
MODEL_DIR = "/models"

# Model configuration
BASE_MODEL = "facebook/opt-350m"
LORA_R = 32
LORA_ALPHA = 64
LORA_DROPOUT = 0.05

# Training configuration
SFT_EPOCHS = 3
SFT_WEAK_EPOCHS = 1
GRPO_STEPS = 500
ABLATION_STEPS = 300
GROUP_SIZE = 4
MAX_LENGTH = 256
LEARNING_RATE = 1e-5
BATCH_SIZE = 4
COLLAPSE_THRESHOLD = 0.01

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
    # Add modal_modules package to image
    .add_local_dir("modal_modules", "/root/modal_modules")
)
