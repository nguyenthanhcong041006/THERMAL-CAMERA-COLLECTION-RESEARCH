"""
Unit tests for TATO v2 Constrained Selector and Infeasibility Logic.
Compliant with TATO v2 Sections 3.4 and 3.5.
"""
import pytest
from src.predictors.static_predictors import StaticPredictorSuite
from src.optimizer.selector import select_configuration
from scripts.run_tato_static import get_default_sample_request


@pytest.fixture(scope="module")
def predictor_suite():
    return StaticPredictorSuite.load("outputs/models/static_predictor_suite.joblib")


def test_selector_energy_mode(predictor_suite):
    req = get_default_sample_request()
    req["task"]["optimization_mode"] = "energy"

    decision = select_configuration(req, predictor_suite=predictor_suite)
    assert decision["decision"] == "START_TRAINING"
    assert decision["selected_configuration"] is not None
    assert "predicted_energy_to_target_wh" in decision
    assert decision["optimization_mode"] == "energy"


def test_selector_time_mode(predictor_suite):
    req = get_default_sample_request()
    req["task"]["optimization_mode"] = "time"

    decision = select_configuration(req, predictor_suite=predictor_suite)
    assert decision["decision"] == "START_TRAINING"
    assert decision["selected_configuration"] is not None
    assert "predicted_time_to_target_min" in decision
    assert decision["optimization_mode"] == "time"


def test_selector_infeasible_extreme_temperature(predictor_suite):
    req = get_default_sample_request()
    # Extremely strict thermal constraint
    req["thermal_constraints"]["safe_gpu_temp_c"] = 50.0  # Impossible to run under 50°C
    req["pre_run_thermal_state"]["gpu_temp_current_c"] = 82.0

    decision = select_configuration(req, predictor_suite=predictor_suite)
    assert decision["decision"] == "NO_FEASIBLE_CONFIGURATION"
    assert decision["selected_configuration"] is None
    assert decision["quality_target_relaxed"] is False
    assert decision["thermal_safety_limit_relaxed"] is False
    assert len(decision["recommended_actions"]) > 0
    assert len(decision["rejected_configurations"]) == len(req["candidate_configurations"])

