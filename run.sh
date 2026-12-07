#!/bin/bash
# =============================================================================
# VCR-GRPO Training Pipeline
# =============================================================================
# Full pipeline to replicate Jhandi et al. baseline and implement VCR-GRPO
#
# Usage:
#   ./run.sh setup      # Setup data and environment
#   ./run.sh sft        # Train SFT baseline
#   ./run.sh eval-sft   # Evaluate SFT model
#   ./run.sh grpo       # Train GRPO (measure collapse)
#   ./run.sh all        # Run full pipeline
#
# Requires: uv (https://github.com/astral-sh/uv)
#   Install: curl -LsSf https://astral.sh/uv/install.sh | sh

set -e

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

echo_step() {
    echo -e "${GREEN}[STEP]${NC} $1"
}

echo_warn() {
    echo -e "${YELLOW}[WARN]${NC} $1"
}

echo_error() {
    echo -e "${RED}[ERROR]${NC} $1"
}

# Check if uv is installed
check_uv() {
    if ! command -v uv &> /dev/null; then
        echo_error "uv is not installed. Install with:"
        echo "  curl -LsSf https://astral.sh/uv/install.sh | sh"
        exit 1
    fi
}

# =============================================================================
# Commands
# =============================================================================

setup_data() {
    echo_step "Setting up ToolBench data..."
    uv run --no-project python scripts/setup_toolbench.py --sample-size 1000
}

install_deps() {
    echo_step "Installing dependencies with uv..."
    uv venv --python 3.11
    uv pip install -r requirements.txt
}

train_sft() {
    echo_step "Training OPT-350M with SFT (Replicating Jhandi et al.)..."
    uv run --no-project python src/train_sft_opt350m.py --local --epochs 1 --batch-size 4
}

train_sft_modal() {
    echo_step "Training SFT on Modal (A100) [detached]..."
    modal run --detach modal_app.py::train_sft
    echo_warn "Job running in background. Check status: modal app logs vcr-grpo"
}

eval_sft() {
    echo_step "Evaluating SFT model..."
    uv run --no-project python src/evaluate_toolbench.py --model ./results/opt350m-sft
}

train_grpo() {
    echo_step "Training GRPO (with collapse detection)..."
    uv run --no-project python src/train_grpo_opt350m.py --local --sft-model ./results/opt350m-sft
}

train_grpo_modal() {
    echo_step "Training GRPO on Modal (A100) [detached]..."
    modal run --detach modal_app.py::train_grpo
    echo_warn "Job running in background. Check status: modal app logs vcr-grpo"
}

eval_grpo() {
    echo_step "Evaluating GRPO model..."
    uv run --no-project python src/evaluate_toolbench.py --model ./results/opt350m-grpo/checkpoint-final
}

train_vcr_grpo_modal() {
    echo_step "Training VCR-GRPO on Modal (A100) [detached]..."
    modal run --detach modal_app.py::train_vcr_grpo
    echo_warn "Job running in background. Check status: modal app logs vcr-grpo"
}

eval_vcr_grpo_modal() {
    echo_step "Evaluating VCR-GRPO on Modal (A100)..."
    modal run modal_app.py::evaluate --model-type vcr-grpo
}

run_modal_pipeline() {
    echo_step "Running full pipeline on Modal (A100) [detached]..."
    modal run --detach modal_app.py
    echo_warn "Job running in background. Check status: modal app logs vcr-grpo"
}

full_pipeline() {
    echo "============================================================"
    echo "VCR-GRPO Full Training Pipeline"
    echo "============================================================"
    echo ""

    # Step 1: Setup
    setup_data

    # Step 2: SFT Training
    train_sft

    # Step 3: SFT Evaluation
    eval_sft

    # Step 4: GRPO Training
    train_grpo

    # Step 5: GRPO Evaluation
    eval_grpo

    echo ""
    echo "============================================================"
    echo "Pipeline Complete!"
    echo "============================================================"
    echo "Results saved to ./results/"
    echo ""
    echo "Key files:"
    echo "  - ./results/opt350m-sft/          (SFT model)"
    echo "  - ./results/opt350m-grpo/         (GRPO model)"
    echo "  - ./results/eval_results.json     (Evaluation metrics)"
    echo "  - ./results/opt350m-grpo/collapse_stats.json (Collapse analysis)"
}

# =============================================================================
# CLI
# =============================================================================

case "$1" in
    setup)
        check_uv
        install_deps
        setup_data
        ;;
    sft)
        check_uv
        train_sft
        ;;
    sft-modal)
        train_sft_modal
        ;;
    eval-sft)
        check_uv
        eval_sft
        ;;
    grpo)
        check_uv
        train_grpo
        ;;
    grpo-modal)
        train_grpo_modal
        ;;
    eval-grpo)
        check_uv
        eval_grpo
        ;;
    vcr-grpo-modal)
        train_vcr_grpo_modal
        ;;
    eval-vcr-grpo)
        eval_vcr_grpo_modal
        ;;
    all)
        check_uv
        full_pipeline
        ;;
    modal)
        run_modal_pipeline
        ;;
    *)
        echo "VCR-GRPO Training Pipeline"
        echo ""
        echo "Usage: ./run.sh <command>"
        echo ""
        echo "Local Commands (requires GPU):"
        echo "  setup      Install dependencies (uv) and setup ToolBench data"
        echo "  sft        Train SFT baseline locally"
        echo "  grpo       Train GRPO locally"
        echo "  eval-sft   Evaluate SFT model"
        echo "  eval-grpo  Evaluate GRPO model"
        echo "  all        Run full local pipeline"
        echo ""
        echo "Modal Commands (cloud A100):"
        echo "  sft-modal       Train SFT on Modal"
        echo "  grpo-modal      Train GRPO (baseline) on Modal"
        echo "  vcr-grpo-modal  Train VCR-GRPO (with recovery) on Modal"
        echo "  eval-vcr-grpo   Evaluate VCR-GRPO model"
        echo "  modal           Run full pipeline on Modal"
        echo ""
        echo "Prerequisites:"
        echo "  uv:    curl -LsSf https://astral.sh/uv/install.sh | sh"
        echo "  modal: pip install modal && modal setup"
        echo ""
        echo "Monitor Modal jobs:"
        echo "  modal app logs vcr-grpo      # View logs"
        echo "  modal app list               # List running apps"
        echo "  modal app stop vcr-grpo      # Stop job"
        echo ""
        echo "Example:"
        echo "  ./run.sh setup && ./run.sh modal"
        ;;
esac
