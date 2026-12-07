"""
WandB and CSV logging for VCR-GRPO training dynamics.
=====================================================
Tracks collapse rate, recovery rate, operator usage, and per-tool
metrics over training steps (e.g. for Figure 4 of the paper).

Usage:
    logger = create_logger(backend="wandb", project="vcr-grpo")
    for step in range(500):
        ...
        logger.log_step(step, {"loss": loss, "collapse_rate": cr, ...})
    logger.finish({"final_recovery_rate": 0.87})
"""

import csv
import json
import os
from typing import Dict, List, Optional


class VCRGRPOLogger:
    """WandB logger for VCR-GRPO training dynamics."""

    def __init__(self, project: str = "vcr-grpo", run_name: str = None,
                 config: dict = None, enabled: bool = True):
        self.enabled = enabled
        self._collapse_events: List[dict] = []
        if enabled:
            import wandb
            self._wandb = wandb
            wandb.init(project=project, name=run_name, config=config)
        else:
            self._wandb = None

    def log_step(self, step: int, metrics: dict):
        """Log per-step metrics.

        Expected keys:
        - loss, learning_rate
        - collapse_rate   (% of batches collapsed this step)
        - recovery_rate   (% of collapsed batches recovered)
        - mean_reward, reward_std
        - gradient_norm
        - num_collapsed, num_recovered, num_total
        - advantage_mean, advantage_std
        """
        if self.enabled:
            self._wandb.log(metrics, step=step)

    def log_collapse_event(self, step: int, prompt: str, collapse_type: str,
                           recovered: bool, recovery_method: str):
        """Log individual collapse events for analysis."""
        event = {
            "step": step,
            "prompt": prompt,
            "collapse_type": collapse_type,
            "recovered": recovered,
            "recovery_method": recovery_method,
        }
        self._collapse_events.append(event)
        if self.enabled:
            self._wandb.log({
                "collapse_event/step": step,
                "collapse_event/type": collapse_type,
                "collapse_event/recovered": int(recovered),
                "collapse_event/method": recovery_method,
            }, step=step)

    def log_operator_stats(self, step: int, srr_count: int, vgp_count: int,
                           pse_count: int):
        """Log operator usage counts."""
        if self.enabled:
            self._wandb.log({
                "operators/srr_count": srr_count,
                "operators/vgp_count": vgp_count,
                "operators/pse_count": pse_count,
                "operators/total": srr_count + vgp_count + pse_count,
            }, step=step)

    def log_per_tool_metrics(self, step: int, tool_metrics: dict):
        """Log per-tool collapse/recovery rates.

        Args:
            tool_metrics: Mapping from tool name to dict with keys like
                          'collapse_rate', 'recovery_rate', 'count'.
        """
        if self.enabled:
            flat = {}
            for tool_name, m in tool_metrics.items():
                for key, value in m.items():
                    flat[f"per_tool/{tool_name}/{key}"] = value
            self._wandb.log(flat, step=step)

    def finish(self, summary: dict = None):
        """Finalize run with summary metrics."""
        if self.enabled:
            if summary:
                for k, v in summary.items():
                    self._wandb.run.summary[k] = v
            self._wandb.finish()


class CSVLogger:
    """CSV-based fallback logger with the same interface as VCRGRPOLogger.

    Writes step metrics to ``{output_dir}/step_metrics.csv``,
    collapse events to ``{output_dir}/collapse_events.csv``, and
    operator / per-tool stats to their own CSV files.
    """

    def __init__(self, output_dir: str = "logs", run_name: str = None,
                 config: dict = None, enabled: bool = True, **kwargs):
        self.enabled = enabled
        self.output_dir = output_dir
        self._collapse_events: List[dict] = []

        if enabled:
            os.makedirs(output_dir, exist_ok=True)
            # Persist config
            if config:
                with open(os.path.join(output_dir, "config.json"), "w") as f:
                    json.dump(config, f, indent=2)

        # Writers initialised lazily so header row matches first record
        self._step_writer = None
        self._step_file = None
        self._step_fields: Optional[List[str]] = None

        self._event_writer = None
        self._event_file = None

        self._operator_writer = None
        self._operator_file = None

        self._tool_writer = None
        self._tool_file = None

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _ensure_step_writer(self, fields: List[str]):
        if self._step_writer is None:
            self._step_fields = sorted(fields)
            path = os.path.join(self.output_dir, "step_metrics.csv")
            self._step_file = open(path, "w", newline="")
            self._step_writer = csv.DictWriter(
                self._step_file, fieldnames=["step"] + self._step_fields,
                extrasaction="ignore",
            )
            self._step_writer.writeheader()

    def _ensure_event_writer(self):
        if self._event_writer is None:
            path = os.path.join(self.output_dir, "collapse_events.csv")
            self._event_file = open(path, "w", newline="")
            fields = ["step", "prompt", "collapse_type", "recovered",
                       "recovery_method"]
            self._event_writer = csv.DictWriter(self._event_file,
                                                fieldnames=fields)
            self._event_writer.writeheader()

    def _ensure_operator_writer(self):
        if self._operator_writer is None:
            path = os.path.join(self.output_dir, "operator_stats.csv")
            self._operator_file = open(path, "w", newline="")
            fields = ["step", "srr_count", "vgp_count", "pse_count", "total"]
            self._operator_writer = csv.DictWriter(self._operator_file,
                                                   fieldnames=fields)
            self._operator_writer.writeheader()

    # ------------------------------------------------------------------
    # Public API (mirrors VCRGRPOLogger)
    # ------------------------------------------------------------------

    def log_step(self, step: int, metrics: dict):
        if not self.enabled:
            return
        self._ensure_step_writer(list(metrics.keys()))
        row = {"step": step}
        row.update(metrics)
        self._step_writer.writerow(row)
        self._step_file.flush()

    def log_collapse_event(self, step: int, prompt: str, collapse_type: str,
                           recovered: bool, recovery_method: str):
        event = {
            "step": step,
            "prompt": prompt,
            "collapse_type": collapse_type,
            "recovered": recovered,
            "recovery_method": recovery_method,
        }
        self._collapse_events.append(event)
        if not self.enabled:
            return
        self._ensure_event_writer()
        self._event_writer.writerow(event)
        self._event_file.flush()

    def log_operator_stats(self, step: int, srr_count: int, vgp_count: int,
                           pse_count: int):
        if not self.enabled:
            return
        self._ensure_operator_writer()
        self._operator_writer.writerow({
            "step": step,
            "srr_count": srr_count,
            "vgp_count": vgp_count,
            "pse_count": pse_count,
            "total": srr_count + vgp_count + pse_count,
        })
        self._operator_file.flush()

    def log_per_tool_metrics(self, step: int, tool_metrics: dict):
        if not self.enabled:
            return
        # Flatten and write one row per step
        if self._tool_writer is None:
            # Derive columns from first call
            cols = ["step"]
            for tool_name, m in sorted(tool_metrics.items()):
                for key in sorted(m.keys()):
                    cols.append(f"{tool_name}/{key}")
            path = os.path.join(self.output_dir, "per_tool_metrics.csv")
            self._tool_file = open(path, "w", newline="")
            self._tool_writer = csv.DictWriter(self._tool_file,
                                               fieldnames=cols,
                                               extrasaction="ignore")
            self._tool_writer.writeheader()
        row = {"step": step}
        for tool_name, m in tool_metrics.items():
            for key, value in m.items():
                row[f"{tool_name}/{key}"] = value
        self._tool_writer.writerow(row)
        self._tool_file.flush()

    def finish(self, summary: dict = None):
        if self.enabled and summary:
            path = os.path.join(self.output_dir, "summary.json")
            with open(path, "w") as f:
                json.dump(summary, f, indent=2)
        # Close file handles
        for fh in (self._step_file, self._event_file,
                   self._operator_file, self._tool_file):
            if fh is not None:
                fh.close()


def create_logger(backend: str = "wandb", **kwargs):
    """Factory for creating a VCR-GRPO logger.

    Args:
        backend: ``"wandb"`` for Weights & Biases, ``"csv"`` for local CSV
                 files (no WandB dependency required).
        **kwargs: Forwarded to the chosen logger class.

    Returns:
        A logger instance (VCRGRPOLogger or CSVLogger).
    """
    if backend == "csv":
        return CSVLogger(**kwargs)
    return VCRGRPOLogger(**kwargs)
