"""
Feature extraction and anti-leakage validation module.
"""
from .validator import validate_static_feature_names, DataLeakageError, FORBIDDEN_STATIC_FEATURE_NAMES
from .static_features import build_static_feature_dict, build_static_feature_matrix

__all__ = [
    "validate_static_feature_names",
    "DataLeakageError",
    "FORBIDDEN_STATIC_FEATURE_NAMES",
    "build_static_feature_dict",
    "build_static_feature_matrix"
]

