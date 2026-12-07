"""
VCR-GRPO Modal Modules
======================
Modular training components for VCR-GRPO experiments.
"""

from .config import app, image, model_volume, MODEL_DIR
from .data import load_training_data, load_eval_data, SAMPLE_TOOLBENCH_DATA
from .rewards import compute_tool_calling_reward, compute_partial_rewards

__all__ = [
    'app', 'image', 'model_volume', 'MODEL_DIR',
    'load_training_data', 'load_eval_data', 'SAMPLE_TOOLBENCH_DATA',
    'compute_tool_calling_reward', 'compute_partial_rewards',
]
