"""
Evaluation, benchmark baselines, and ablation study module.
"""
from .baselines import DefaultConfigurationBaseline, RandomSearchBaseline, TemperatureThresholdRuleBaseline
from .metrics import compute_relative_savings, compute_benchmark_summary
from .overhead import measure_framework_overheads

__all__ = [
    "DefaultConfigurationBaseline",
    "RandomSearchBaseline",
    "TemperatureThresholdRuleBaseline",
    "compute_relative_savings",
    "compute_benchmark_summary",
    "measure_framework_overheads"
]

