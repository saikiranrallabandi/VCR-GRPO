#!/usr/bin/env bash
# ==============================================================================
# VCR-GRPO: Full Training & Experiment Pipeline on Modal
# ==============================================================================
#
# All jobs run with --detach so they execute in the background on Modal.
# You can close your terminal and they keep running.
#
# Usage:
#     bash scripts/run_all_modal.sh              # Full pipeline (detached)
#     bash scripts/run_all_modal.sh --quick       # Quick run (SFT + GRPO + VCR-GRPO only)
#     bash scripts/run_all_modal.sh --accuracy    # Accuracy experiment only
#     bash scripts/run_all_modal.sh --ablation    # Ablation study (1 epoch weak SFT)
#     bash scripts/run_all_modal.sh --ablation2   # Ablation study (2 epoch medium SFT)
#     bash scripts/run_all_modal.sh --operators   # Operator ablation only
#
# Check status:
#     modal app list                              # See running apps
#     modal app logs vcr-grpo                     # Stream logs
#
# Download results:
#     modal volume get vcr-grpo-models /          # Download all model outputs
#
# Prerequisites:
#     1. Modal CLI installed: pip install modal
#     2. Modal authenticated: modal token new
#     3. Training data generated: python scripts/setup_toolbench.py
#
# ==============================================================================

set -euo pipefail

RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
CYAN='\033[0;36m'
NC='\033[0m'

log()   { echo -e "${GREEN}[VCR-GRPO]${NC} $*"; }
warn()  { echo -e "${YELLOW}[WARNING]${NC} $*"; }
info()  { echo -e "${CYAN}[INFO]${NC} $*"; }
error() { echo -e "${RED}[ERROR]${NC} $*"; exit 1; }

# Check prerequisites
command -v modal >/dev/null 2>&1 || error "Modal CLI not found. Install: pip install modal"
modal profile list 2>/dev/null | grep -q "." || error "Modal not authenticated. Run: modal token new"

# Check data exists
[ -f "data/toolbench_train.json" ] || {
    warn "Training data not found. Generating..."
    python scripts/setup_toolbench.py --use-sample --sample-size 11112
}

MODE="${1:---full}"

echo ""
echo "============================================================"
echo "  VCR-GRPO Training Pipeline (Background / Detached)"
echo "  Mode: ${MODE}"
echo "  Time: $(date)"
echo "============================================================"
echo ""

case "$MODE" in
    --quick)
        log "Launching quick pipeline (detached): SFT → GRPO → VCR-GRPO → Eval"
        log ""
        modal run --detach modal_app.py --mode full
        log ""
        info "Job is running in background on Modal."
        info "Monitor with:  modal app logs vcr-grpo"
        ;;

    --accuracy)
        log "Launching accuracy experiment (detached)..."
        modal run --detach modal_app.py --mode accuracy
        log ""
        info "Job is running in background on Modal."
        info "Monitor with:  modal app logs vcr-grpo"
        ;;

    --ablation)
        log "Launching ablation study (detached)..."
        modal run --detach modal_app.py --mode ablation
        log ""
        info "Job is running in background on Modal."
        info "Monitor with:  modal app logs vcr-grpo"
        ;;

    --ablation2)
        log "Launching medium ablation study (2 epochs, detached)..."
        modal run --detach modal_app.py --mode ablation2
        log ""
        info "Job is running in background on Modal."
        info "Monitor with:  modal app logs vcr-grpo"
        ;;

    --operators)
        log "Launching operator ablation (detached)..."
        modal run --detach modal_app.py --mode operator
        log ""
        info "Job is running in background on Modal."
        info "Monitor with:  modal app logs vcr-grpo"
        ;;

    --full)
        log "Launching FULL pipeline (all experiments, sequential)..."
        log ""
        log "NOTE: Experiments run sequentially to avoid Modal volume write conflicts."
        log ""

        # Phase 1: Main pipeline (SFT → GRPO → VCR-GRPO → Eval)
        log "═══ PHASE 1: Main Training Pipeline ═══"
        modal run modal_app.py --mode full
        log "Phase 1 complete."
        log ""

        # Phase 2: Ablation study
        log "═══ PHASE 2: Ablation Study (Weak SFT) ═══"
        modal run modal_app.py --mode ablation
        log "Phase 2 complete."
        log ""

        # Phase 3: Operator ablation
        log "═══ PHASE 3: Operator Ablation ═══"
        modal run modal_app.py --mode operator
        log "Phase 3 complete."
        log ""

        # Phase 4: Accuracy experiment
        log "═══ PHASE 4: Accuracy Experiment ═══"
        modal run modal_app.py --mode accuracy
        log "Phase 4 complete."
        ;;

    --accuracy2)
        log "Launching accuracy v2 experiment (fine-grained reward + G=8 + 5K steps, detached)..."
        modal run --detach modal_app.py --mode accuracy2
        log ""
        info "Job is running in background on Modal."
        info "Estimated runtime: 3-4 hours on A100."
        info "Monitor with:  modal app logs vcr-grpo"
        ;;

    *)
        error "Unknown mode: $MODE. Use --quick, --accuracy, --accuracy2, --ablation, --ablation2, --operators, or --full"
        ;;
esac

echo ""
echo "============================================================"
echo "  All jobs submitted to Modal (running in background)"
echo "  Time: $(date)"
echo "============================================================"
echo ""
info "Monitor logs:      modal app logs vcr-grpo"
info "List running:      modal app list"
info "Download results:  modal volume get vcr-grpo-models /"
info "Check volume:      modal volume ls vcr-grpo-models"
