"""
PyTorch Training Engine for ENT Image Classification with Telemetry Integration.
Compliant with TATO v2 Sections 8, 9, 11, 13.
"""
import time
import os
from typing import Dict, Any, Optional, Tuple, List
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.optim import AdamW

from ..models.backbones import create_model
from ..datasets.ent_dataset import ENTEndoscopyDataset, get_default_transforms
from ..datasets.dataloader_factory import create_dataloader
from ..telemetry.logger import EnhancedTelemetryLogger
from .metrics import compute_classification_metrics
from .stopping import TargetReachedStopping


class ENTTrainer:
    """Trains ENT classification models while tracking thermal, power, and convergence telemetry."""

    def __init__(
        self,
        config: Dict[str, Any],
        train_manifest: pd.DataFrame,
        val_manifest: pd.DataFrame,
        num_classes: int = 5,
        target_macro_f1: float = 0.85,
        max_epochs: int = 25,
        lr: float = 1e-4,
        device: Optional[str] = None,
        force_mock_telemetry: bool = False,
        telemetry_interval: float = 1.0,
        run_id: str = "RUN_001",
        output_dir: str = "outputs"
    ):
        self.config = config
        self.train_manifest = train_manifest
        self.val_manifest = val_manifest
        self.num_classes = num_classes
        self.target_macro_f1 = target_macro_f1
        self.max_epochs = max_epochs
        self.lr = lr
        self.run_id = run_id
        self.output_dir = output_dir

        # Device selection
        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)

        # Precision AMP
        self.use_amp = (
            str(self.config.get("precision", "FP32")).upper() == "AMP"
            and self.device.type == "cuda"
        )
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.use_amp)

        # Micro-batch and Gradient Accumulation
        self.batch_size = int(self.config.get("batch_size", 32))
        self.accumulation_steps = int(self.config.get("accumulation_steps", 1))

        # Build Model
        self.backbone_name = self.config.get("backbone", "EfficientNet-B0")
        self.model = create_model(
            self.backbone_name,
            num_classes=num_classes,
            pretrained=False
        ).to(self.device)

        # Optimizer & Loss
        self.optimizer = AdamW(self.model.parameters(), lr=self.lr, weight_decay=1e-2)
        self.criterion = nn.CrossEntropyLoss()

        # Telemetry Logger
        self.force_mock_telemetry = force_mock_telemetry
        self.telemetry = EnhancedTelemetryLogger(
            interval=telemetry_interval,
            force_mock=force_mock_telemetry or (self.device.type != "cuda")
        )

        # Stopping Logic
        self.stopping = TargetReachedStopping(
            target_macro_f1=target_macro_f1,
            consecutive_required=2,
            max_time_s=self.config.get("max_time_s"),
            max_energy_wh=self.config.get("max_energy_wh"),
            safe_gpu_temp_c=float(self.config.get("safe_gpu_temp_c", 88.0))
        )

        # Resolution & Dataloaders
        res = int(self.config.get("resolution", 224))
        train_ds = ENTEndoscopyDataset(
            manifest_df=self.train_manifest,
            transform=get_default_transforms(resolution=res, is_train=True)
        )
        val_ds = ENTEndoscopyDataset(
            manifest_df=self.val_manifest,
            transform=get_default_transforms(resolution=res, is_train=False)
        )

        num_workers = int(self.config.get("workers", 0))
        self.train_loader = create_dataloader(
            train_ds,
            batch_size=self.batch_size,
            num_workers=num_workers,
            is_train=True
        )
        self.val_loader = create_dataloader(
            val_ds,
            batch_size=self.batch_size,
            num_workers=num_workers,
            is_train=False
        )

    def train_epoch(self) -> Tuple[float, float]:
        """Runs one training epoch."""
        self.model.train()
        total_loss = 0.0
        num_batches = 0
        start_t = time.time()

        self.optimizer.zero_grad()

        for step, (images, labels) in enumerate(self.train_loader):
            images = images.to(self.device, non_blocking=True)
            labels = labels.to(self.device, non_blocking=True)

            if self.use_amp:
                with torch.amp.autocast("cuda"):
                    outputs = self.model(images)
                    loss = self.criterion(outputs, labels) / self.accumulation_steps
                self.scaler.scale(loss).backward()

                if (step + 1) % self.accumulation_steps == 0 or (step + 1) == len(self.train_loader):
                    self.scaler.step(self.optimizer)
                    self.scaler.update()
                    self.optimizer.zero_grad()
            else:
                outputs = self.model(images)
                loss = self.criterion(outputs, labels) / self.accumulation_steps
                loss.backward()

                if (step + 1) % self.accumulation_steps == 0 or (step + 1) == len(self.train_loader):
                    self.optimizer.step()
                    self.optimizer.zero_grad()

            total_loss += float(loss.item()) * self.accumulation_steps
            num_batches += 1

        epoch_duration = time.time() - start_t
        avg_loss = total_loss / max(1, num_batches)
        return avg_loss, epoch_duration

    @torch.no_grad()
    def validate(self) -> Dict[str, float]:
        """Runs validation evaluation."""
        self.model.eval()
        all_preds = []
        all_targets = []
        val_loss = 0.0
        num_batches = 0

        for images, labels in self.val_loader:
            images = images.to(self.device, non_blocking=True)
            labels = labels.to(self.device, non_blocking=True)

            if self.use_amp:
                with torch.amp.autocast("cuda"):
                    outputs = self.model(images)
                    loss = self.criterion(outputs, labels)
            else:
                outputs = self.model(images)
                loss = self.criterion(outputs, labels)

            val_loss += float(loss.item())
            preds = torch.argmax(outputs, dim=-1)

            all_preds.extend(preds.cpu().numpy().tolist())
            all_targets.extend(labels.cpu().numpy().tolist())
            num_batches += 1

        metrics = compute_classification_metrics(all_targets, all_preds, self.num_classes)
        metrics["val_loss"] = val_loss / max(1, num_batches)
        return metrics

    def run(self) -> Tuple[Dict[str, Any], pd.DataFrame, pd.DataFrame]:
        """
        Executes complete training loop with pre-run thermal conditioning logging,
        real-time telemetry recording, and early stopping.
        """
        # 1. Pre-run thermal recording (capture initial state)
        if hasattr(self.telemetry.gpu_monitor, "set_workload"):
            self.telemetry.gpu_monitor.set_workload("medium")

        self.telemetry.start()
        run_start_time = time.time()

        history_rows: List[Dict[str, Any]] = []
        target_reached_time_s = np.nan
        target_reached_energy_wh = np.nan
        cumulative_energy_wh = 0.0
        best_macro_f1 = 0.0
        best_epoch = 0

        last_eval_time = run_start_time

        try:
            for epoch in range(1, self.max_epochs + 1):
                train_loss, epoch_duration = self.train_epoch()
                val_metrics = self.validate()
                now = time.time()

                macro_f1 = val_metrics["macro_f1"]
                if macro_f1 > best_macro_f1:
                    best_macro_f1 = macro_f1
                    best_epoch = epoch

                # Compute approximate cumulative energy from telemetry
                elapsed_s = now - run_start_time
                window_stats = self.telemetry.compute_window_stats(seconds=max(5.0, now - last_eval_time))
                mean_pwr = window_stats["gpu_power_mean_w"] or 25.0
                period_dt_h = (now - last_eval_time) / 3600.0
                cumulative_energy_wh += mean_pwr * period_dt_h
                last_eval_time = now

                # Evaluate stopping rule
                current_temp = window_stats.get("gpu_temp_max_c")
                decision = self.stopping.update(
                    epoch=epoch,
                    macro_f1=macro_f1,
                    elapsed_time_s=elapsed_s,
                    cumulative_energy_wh=cumulative_energy_wh,
                    current_gpu_temp_c=current_temp
                )

                # Record first time target reached
                if decision["target_reached"] and np.isnan(target_reached_time_s):
                    target_reached_time_s = elapsed_s
                    target_reached_energy_wh = cumulative_energy_wh

                epoch_row = {
                    "epoch": epoch,
                    "train_loss": train_loss,
                    "val_loss": val_metrics["val_loss"],
                    "macro_f1": macro_f1,
                    "accuracy": val_metrics["accuracy"],
                    "elapsed_time_s": elapsed_s,
                    "cumulative_energy_wh": cumulative_energy_wh,
                    "gpu_temp_current_c": current_temp,
                    "target_reached": int(decision["target_reached"])
                }
                history_rows.append(epoch_row)

                if decision["should_stop"]:
                    break

        finally:
            total_duration_s = time.time() - run_start_time
            telemetry_df = self.telemetry.stop()

        # Compute full-run summary
        full_gpu_temps = telemetry_df["gpu_temp_current_c"].dropna() if not telemetry_df.empty and "gpu_temp_current_c" in telemetry_df else []
        peak_temp = float(full_gpu_temps.max()) if len(full_gpu_temps) > 0 else 0.0

        throttled_series = telemetry_df["gpu_throttled"].dropna() if not telemetry_df.empty and "gpu_throttled" in telemetry_df else []
        throttle_count = int(throttled_series.sum()) if len(throttled_series) > 0 else 0

        # Summary compliant with TATO v2 Section 13.3
        summary = {
            "run_id": self.run_id,
            "config_id": self.config.get("config_id", "CUSTOM"),
            "backbone": self.backbone_name,
            "batch_size": self.batch_size,
            "precision": self.config.get("precision", "FP32"),
            "workers": self.config.get("workers", 0),
            "resolution": self.config.get("resolution", 224),
            "target_reached": int(self.stopping.target_reached),
            "final_macro_f1": float(history_rows[-1]["macro_f1"]) if history_rows else 0.0,
            "best_macro_f1": float(best_macro_f1),
            "best_epoch": int(best_epoch),
            "target_time_to_target_s": float(target_reached_time_s) if self.stopping.target_reached else np.nan,
            "target_energy_to_target_wh": float(target_reached_energy_wh) if self.stopping.target_reached else np.nan,
            "total_time_s": float(total_duration_s),
            "total_energy_wh": float(cumulative_energy_wh),
            "full_run_gpu_temp_max_c": float(peak_temp),
            "throttled": int(throttle_count > 0),
            "throttle_count_full_run": int(throttle_count),
            "abort_reason": self.stopping.abort_reason
        }

        history_df = pd.DataFrame(history_rows)
        return summary, history_df, telemetry_df

