"""
Baseline Selection Strategies for TATO v2 Benchmark.
Compliant with TATO v2 Section 14.1.
"""
import random
from typing import Dict, Any, List, Optional
import pandas as pd

from ..optimizer.selector import select_configuration
from ..predictors.static_predictors import StaticPredictorSuite


class DefaultConfigurationBaseline:
    """Always selects canonical default: C04 (EfficientNet-B0, Batch 32, AMP)."""

    def select(self, candidates: List[Dict[str, Any]], state: Dict[str, Any]) -> Dict[str, Any]:
        for c in candidates:
            if c.get("config_id") == "C04" or (c.get("backbone") == "EfficientNet-B0" and c.get("batch_size") == 32):
                return c
        return candidates[0]


class RandomSearchBaseline:
    """Randomly selects a candidate configuration."""

    def select(self, candidates: List[Dict[str, Any]], state: Dict[str, Any]) -> Dict[str, Any]:
        return random.choice(candidates)


class TemperatureThresholdRuleBaseline:
    """
    Rule-based baseline: If current GPU temp >= 72.0°C, choose light model C02 (MobileNetV3),
    otherwise choose default C04 (EfficientNet-B0).
    """

    def select(self, candidates: List[Dict[str, Any]], state: Dict[str, Any]) -> Dict[str, Any]:
        curr_temp = float(state.get("gpu_temp_current_c", 55.0))
        target_id = "C02" if curr_temp >= 72.0 else "C04"

        for c in candidates:
            if c.get("config_id") == target_id:
                return c
        return candidates[0]

