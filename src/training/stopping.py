"""
Target Quality and Safety Stopping Rules.
Compliant with TATO v2 Section 13.
"""
from typing import Optional, Dict, Any


class TargetReachedStopping:
    """
    Evaluates whether the training process has successfully reached the target quality
    or should terminate due to budget or thermal safety violation.
    """

    def __init__(
        self,
        target_macro_f1: float = 0.85,
        consecutive_required: int = 2,
        max_time_s: Optional[float] = None,
        max_energy_wh: Optional[float] = None,
        safe_gpu_temp_c: float = 88.0
    ):
        self.target_macro_f1 = target_macro_f1
        self.consecutive_required = consecutive_required
        self.max_time_s = max_time_s
        self.max_energy_wh = max_energy_wh
        self.safe_gpu_temp_c = safe_gpu_temp_c

        self.consecutive_count = 0
        self.target_reached = False
        self.target_reached_epoch: Optional[int] = None
        self.abort_reason: Optional[str] = None

    def update(
        self,
        epoch: int,
        macro_f1: float,
        elapsed_time_s: float,
        cumulative_energy_wh: float,
        current_gpu_temp_c: Optional[float] = None
    ) -> Dict[str, Any]:
        """
        Updates stopping state after an evaluation step.

        Returns:
            Dict containing 'should_stop', 'target_reached', 'reason'.
        """
        # 1. Thermal safety check
        if current_gpu_temp_c is not None and current_gpu_temp_c >= self.safe_gpu_temp_c:
            self.abort_reason = f"thermal_constraint_violation (temp={current_gpu_temp_c:.1f}C >= {self.safe_gpu_temp_c:.1f}C)"
            return {
                "should_stop": True,
                "target_reached": self.target_reached,
                "reason": self.abort_reason
            }

        # 2. Target quality check
        if macro_f1 >= self.target_macro_f1:
            self.consecutive_count += 1
            if self.consecutive_count >= self.consecutive_required:
                self.target_reached = True
                if self.target_reached_epoch is None:
                    self.target_reached_epoch = epoch
                return {
                    "should_stop": True,
                    "target_reached": True,
                    "reason": f"target_quality_reached (macro_f1={macro_f1:.4f} >= {self.target_macro_f1} for {self.consecutive_required} epochs)"
                }
        else:
            self.consecutive_count = 0

        # 3. Budget checks
        if self.max_time_s is not None and elapsed_time_s >= self.max_time_s:
            self.abort_reason = f"time_budget_exhausted ({elapsed_time_s:.1f}s >= {self.max_time_s:.1f}s)"
            return {
                "should_stop": True,
                "target_reached": self.target_reached,
                "reason": self.abort_reason
            }

        if self.max_energy_wh is not None and cumulative_energy_wh >= self.max_energy_wh:
            self.abort_reason = f"energy_budget_exhausted ({cumulative_energy_wh:.2f}Wh >= {self.max_energy_wh:.2f}Wh)"
            return {
                "should_stop": True,
                "target_reached": self.target_reached,
                "reason": self.abort_reason
            }

        return {
            "should_stop": False,
            "target_reached": False,
            "reason": None
        }

