# VCR-GRPO Research Plan: NeurIPS 2026

**Target:** NeurIPS 2026 (Deadline: ~May 15, 2026)
**Paper:** VCR-GRPO: Efficient Zero-Reward Recovery for Small Language Models Under 500M Parameters
**Model:** facebook/opt-350m (350M parameters)
**Domain:** ToolBench (Tool-Calling) - NO IaC
**Baseline:** Jhandi et al. (2024) - 77.55%
**Author:** Sai Kiran Rallabandi

---

## Key Differentiators (vs MURPHY and Others)

| Aspect | MURPHY (2025) | Jhandi (2024) | VCR-GRPO (Ours) |
|--------|---------------|---------------|-----------------|
| Model Size | 7B+ | 350M | **350M** |
| Method | Multi-turn GRPO | SFT only | **GRPO + VCR** |
| When Applied | All samples | N/A | **Only collapsed** |
| Compute | High | Low | **Low (efficient)** |
| Accuracy | +8% | 77.55% | **Target: 85%+** |

---

## Executive Summary

| Phase | Duration | Goal |
|-------|----------|------|
| Phase 1 | Jan 27 - Feb 10 | **Setup ToolBench + OPT-350M SFT baseline** |
| Phase 2 | Feb 11 - Feb 28 | **GRPO baseline + measure collapse rate** |
| Phase 3 | Mar 1 - Mar 20 | **Implement VCR-GRPO + experiments** |
| Phase 4 | Mar 21 - Apr 15 | **Paper writing + ablations** |
| Phase 5 | Apr 16 - May 15 | **Polish + submit** |

---

## Phase 1: Implementation & InfraMind Experiments (Jan 25 - Feb 15)

### Week 1: Jan 25 - Jan 31 (THIS WEEK)

| Day | Task | Deliverable |
|-----|------|-------------|
| **Sat Jan 25** | Setup baseline GRPO training | `src/baseline_grpo.py` |
| **Sun Jan 26** | Implement collapse detection | `src/collapse_detection.py` |
| **Mon Jan 27** | Measure collapse rate on InfraMind | Baseline: 45% collapse |
| **Tue Jan 28** | Implement SRR (Syntax Repair Recovery) | `src/operators/srr.py` |
| **Wed Jan 29** | Implement VGP (Verifier-Guided Patch) | `src/operators/vgp.py` |
| **Thu Jan 30** | Implement PSE (Partial Success Extraction) | `src/operators/pse.py` |
| **Fri Jan 31** | Integrate operators into VCR-GRPO | `src/vcr_grpo.py` |

**Week 1 Milestone:** VCR-GRPO implementation complete

### Week 2: Feb 1 - Feb 7

| Day | Task | Deliverable |
|-----|------|-------------|
| **Sat Feb 1** | Run VCR-GRPO on InfraMind (full training) | Training logs |
| **Sun Feb 2** | Evaluate on 267 test samples | Accuracy numbers |
| **Mon Feb 3** | Measure recovery metrics | Dead-batch rate, recovery rate |
| **Tue Feb 4** | Run ablation: SRR only | Ablation results |
| **Wed Feb 5** | Run ablation: SRR + VGP | Ablation results |
| **Thu Feb 6** | Run ablation: Full VCR-GRPO | Ablation results |
| **Fri Feb 7** | Compare with baselines (GRPO, NGRPO-style) | Comparison table |

**Week 2 Milestone:** InfraMind experiments complete

**Expected Results:**
| Metric | GRPO | VCR-GRPO | Target |
|--------|------|----------|--------|
| Accuracy | 86.1% | ? | 90%+ |
| Dead-batch rate | 45% | ? | <15% |
| Recovery rate | N/A | ? | >80% |

### Week 3: Feb 8 - Feb 15

| Day | Task | Deliverable |
|-----|------|-------------|
| **Sat Feb 8** | Analyze failure cases | Failure analysis doc |
| **Sun Feb 9** | Improve recovery operators based on failures | Updated operators |
| **Mon Feb 10** | Re-run experiments with improved operators | Updated results |
| **Tue Feb 11** | Category-wise analysis (Terraform, K8s, etc.) | Category breakdown |
| **Wed Feb 12** | Training dynamics analysis (curves, stability) | Plots |
| **Thu Feb 13** | Document InfraMind experiment methodology | Methods section draft |
| **Fri Feb 14** | Buffer / catch-up day | - |
| **Sat Feb 15** | **Phase 1 Review** | Complete InfraMind results |

**Phase 1 Deliverables:**
- [ ] VCR-GRPO implementation
- [ ] InfraMind accuracy: 90%+ (target)
- [ ] Dead-batch rate: <15%
- [ ] Ablation study complete
- [ ] Category-wise breakdown

---

## Phase 2: ToolBench Experiments (Feb 16 - Mar 15)

### Week 4: Feb 16 - Feb 22

| Day | Task | Deliverable |
|-----|------|-------------|
| **Sun Feb 16** | Clone OpenBMB/ToolBench repo | Local setup |
| **Mon Feb 17** | Setup ToolBench data pipeline | Data loading code |
| **Tue Feb 18** | Setup ToolEval evaluation | Eval script |
| **Wed Feb 19** | Fine-tune OPT-350M with SFT (replicate Jhandi) | SFT model |
| **Thu Feb 20** | Evaluate SFT model on ToolBench | Baseline: ~77% |
| **Fri Feb 21** | Adapt VCR-GRPO for tool-calling domain | `src/vcr_grpo_tools.py` |
| **Sat Feb 22** | Design tool-calling recovery operators | Tool-specific operators |

**Week 4 Milestone:** ToolBench baseline established

### Week 5: Feb 23 - Mar 1

| Day | Task | Deliverable |
|-----|------|-------------|
| **Sun Feb 23** | Implement tool-calling verifier | `src/tool_verifier.py` |
| **Mon Feb 24** | Run GRPO on ToolBench (baseline) | GRPO results |
| **Tue Feb 25** | Measure collapse rate on ToolBench | Collapse baseline |
| **Wed Feb 26** | Run VCR-GRPO on ToolBench | VCR-GRPO results |
| **Thu Feb 27** | Compare: SFT vs GRPO vs VCR-GRPO | Comparison table |
| **Fri Feb 28** | Ablation study on ToolBench | Ablation results |
| **Sat Mar 1** | Cross-domain analysis (IaC vs Tools) | Analysis doc |

**Week 5 Milestone:** ToolBench VCR-GRPO experiments complete

**Expected Results:**
| Method | ToolBench Accuracy |
|--------|-------------------|
| ChatGPT-CoT | 26.0% |
| ToolLLaMA | 30.2% |
| OPT-350M + SFT (Jhandi) | 77.55% |
| OPT-350M + GRPO | ~80% |
| **OPT-350M + VCR-GRPO** | **~85%** (target) |

### Week 6: Mar 2 - Mar 8

| Day | Task | Deliverable |
|-----|------|-------------|
| **Sun Mar 2** | Try alternative models (SmolLM-360M, Qwen-0.5B) | Model comparison |
| **Mon Mar 3** | Best model selection | Final model choice |
| **Tue Mar 4** | Full training run with best config | Final model |
| **Wed Mar 5** | Comprehensive evaluation | Full results |
| **Thu Mar 6** | Error analysis on ToolBench | Error patterns |
| **Fri Mar 7** | Compute efficiency analysis | Efficiency metrics |
| **Sat Mar 8** | Document ToolBench methodology | Methods section draft |

### Week 7: Mar 9 - Mar 15

| Day | Task | Deliverable |
|-----|------|-------------|
| **Sun Mar 9** | Additional baselines (NGRPO, EDGE-GRPO style) | Baseline comparisons |
| **Mon Mar 10** | Statistical significance tests | p-values |
| **Tue Mar 11** | Hyperparameter sensitivity analysis | Sensitivity plots |
| **Wed Mar 12** | Final ToolBench experiments | Complete results |
| **Thu Mar 13** | Consolidate all experimental results | Results spreadsheet |
| **Fri Mar 14** | Buffer / catch-up day | - |
| **Sat Mar 15** | **Phase 2 Review** | Complete ToolBench results |

**Phase 2 Deliverables:**
- [ ] ToolBench VCR-GRPO accuracy: 85%+ (target)
- [ ] Comparison with Jhandi et al. (77.55%)
- [ ] Cross-domain validation (IaC + Tools)
- [ ] Model comparison (OPT-350M vs SmolLM vs Qwen)

---

## Phase 3: Paper Writing (Mar 16 - Apr 15)

### Week 8: Mar 16 - Mar 22

| Day | Task | Deliverable |
|-----|------|-------------|
| **Sun Mar 16** | Outline paper structure | Outline doc |
| **Mon Mar 17** | Write Abstract (final version) | Abstract |
| **Tue Mar 18** | Write Introduction | Section 1 |
| **Wed Mar 19** | Write Related Work | Section 2 |
| **Thu Mar 20** | Write Problem Statement | Section 3 |
| **Fri Mar 21** | Write Method (VCR-GRPO) | Section 4 |
| **Sat Mar 22** | Review + revise Sections 1-4 | Draft v1 |

### Week 9: Mar 23 - Mar 29

| Day | Task | Deliverable |
|-----|------|-------------|
| **Sun Mar 23** | Write Experiments - Setup | Section 5.1 |
| **Mon Mar 24** | Write Experiments - Main Results | Section 5.2 |
| **Tue Mar 25** | Write Experiments - Ablation | Section 5.3 |
| **Wed Mar 26** | Write Experiments - Analysis | Section 5.4 |
| **Thu Mar 27** | Create all figures | Figures |
| **Fri Mar 28** | Create all tables | Tables |
| **Sat Mar 29** | Write Discussion | Section 6 |

### Week 10: Mar 30 - Apr 5

| Day | Task | Deliverable |
|-----|------|-------------|
| **Sun Mar 30** | Write Conclusion | Section 7 |
| **Mon Mar 31** | Write Appendix (implementation details) | Appendix |
| **Tue Apr 1** | Complete references | Bibliography |
| **Wed Apr 2** | Full paper review | Draft v2 |
| **Thu Apr 3** | Revise based on self-review | Draft v3 |
| **Fri Apr 4** | Run any additional experiments needed | Extra results |
| **Sat Apr 5** | Integrate new results | Updated draft |

### Week 11: Apr 6 - Apr 12

| Day | Task | Deliverable |
|-----|------|-------------|
| **Sun Apr 6** | External review (if possible) | Feedback |
| **Mon Apr 7** | Address review feedback | Draft v4 |
| **Tue Apr 8** | Polish writing (clarity, flow) | Draft v5 |
| **Wed Apr 9** | Check NeurIPS format compliance | Formatted draft |
| **Thu Apr 10** | Proofread entire paper | Proofread draft |
| **Fri Apr 11** | Final figure/table polish | Final figures |
| **Sat Apr 12** | Buffer day | - |

### Week 12: Apr 13 - Apr 15

| Day | Task | Deliverable |
|-----|------|-------------|
| **Sun Apr 13** | Final review | Near-final draft |
| **Mon Apr 14** | Address any last issues | Final draft |
| **Tue Apr 15** | **Phase 3 Complete** | Paper ready for polish |

**Phase 3 Deliverables:**
- [ ] Complete paper draft (8-9 pages + appendix)
- [ ] All figures and tables
- [ ] NeurIPS format compliant

---

## Phase 4: Polish & Submit (Apr 16 - May 15)

### Week 13-14: Apr 16 - Apr 30

| Task | Deliverable |
|------|-------------|
| Multiple read-throughs | Polished prose |
| Verify all numbers match experiments | Accuracy check |
| Check all citations | Complete bibliography |
| Prepare supplementary material | Code + data zip |
| Write author response templates | Response prep |

### Week 15: May 1 - May 10

| Task | Deliverable |
|------|-------------|
| Final polish | Camera-ready quality |
| Prepare abstract for submission | Abstract text |
| Test submission system | Submission test |
| Internal deadline: May 8 | Submit-ready paper |

### Week 16: May 11 - May 15

| Day | Task |
|-----|------|
| **May 11** | Submit abstract (NeurIPS abstract deadline) |
| **May 12-14** | Final paper checks |
| **May 15** | **SUBMIT TO NEURIPS 2026** |

---

## Key Milestones

| Date | Milestone | Status |
|------|-----------|--------|
| Jan 31 | VCR-GRPO implementation complete | ⬜ |
| Feb 15 | InfraMind experiments complete | ⬜ |
| Mar 1 | ToolBench baseline established | ⬜ |
| Mar 15 | ToolBench VCR-GRPO complete | ⬜ |
| Apr 1 | Paper draft v2 complete | ⬜ |
| Apr 15 | Paper ready for polish | ⬜ |
| May 8 | Internal submission deadline | ⬜ |
| May 11 | Abstract submitted | ⬜ |
| May 15 | **PAPER SUBMITTED** | ⬜ |

---

## Risk Mitigation

| Risk | Mitigation |
|------|------------|
| VCR-GRPO doesn't improve accuracy | Focus on efficiency gains (compute saved) |
| ToolBench setup takes too long | Fall back to IaC-only paper |
| Results not significant | Run more seeds, larger test sets |
| Writing takes longer | Start earlier, use paper draft template |

---

## Compute Requirements

| Experiment | GPU | Time | Cost |
|------------|-----|------|------|
| InfraMind GRPO baseline | A100 | 1 hour | $3 |
| InfraMind VCR-GRPO | A100 | 1.5 hours | $5 |
| InfraMind ablations (4x) | A100 | 4 hours | $12 |
| ToolBench SFT | A100 | 2 hours | $6 |
| ToolBench GRPO | A100 | 3 hours | $9 |
| ToolBench VCR-GRPO | A100 | 4 hours | $12 |
| **Total** | | ~16 hours | **~$50** |

---

## Repository Structure

```
advantage-recovery-grpo/
├── README.md
├── RESEARCH_PLAN.md          # This file
├── src/
│   ├── vcr_grpo.py           # Main algorithm
│   ├── collapse_detection.py
│   ├── operators/
│   │   ├── srr.py            # Syntax Repair Recovery
│   │   ├── vgp.py            # Verifier-Guided Patch
│   │   └── pse.py            # Partial Success Extraction
│   └── baselines/
│       ├── grpo.py
│       └── ngrpo_style.py
├── experiments/
│   ├── inframind/
│   │   ├── train_baseline.py
│   │   ├── train_vcr.py
│   │   └── evaluate.py
│   └── toolbench/
│       ├── setup.py
│       ├── train_sft.py
│       ├── train_vcr.py
│       └── evaluate.py
├── results/
│   ├── inframind/
│   └── toolbench/
├── paper/
│   ├── vcr_grpo.tex
│   ├── figures/
│   └── tables/
└── notebooks/
    ├── analysis.ipynb
    └── visualizations.ipynb
```

---

## Weekly Check-in Template

```markdown
## Week X Check-in (Date)

### Completed
- [ ] Task 1
- [ ] Task 2

### In Progress
- [ ] Task 3

### Blocked
- Issue: ...
- Resolution: ...

### Next Week
- [ ] Task 4
- [ ] Task 5

### Metrics
- InfraMind accuracy: X%
- ToolBench accuracy: X%
- Dead-batch rate: X%
```

---

## Contact & Resources

**Author:** Sai Kiran Rallabandi
**Email:** reachrallabandi@gmail.com

**Key Repos:**
- InfraMind: github.com/saikiranrallabandi/inframind
- ToolBench: github.com/OpenBMB/ToolBench
- GRPO-Zero: github.com/policy-gradient/GRPO-Zero

**Target Venue:** NeurIPS 2026 (Deadline: ~May 15, 2026)

---

*Last Updated: January 25, 2026*
