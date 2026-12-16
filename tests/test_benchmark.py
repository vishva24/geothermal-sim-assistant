"""Offline checks of the agent benchmark: is the ground truth still what the
model produces, and does the scoring behave? No LLM calls."""

import json

import pytest

from agent.agent import compare_scenarios, run_heating_network_simulation
from benchmark.evaluator import (
    TEST_CASES_PATH,
    score_param_extraction,
    score_simulation_correctness,
)

CASES = json.loads(TEST_CASES_PATH.read_text(encoding="utf-8"))
TOOLS = {t.name: t for t in (run_heating_network_simulation, compare_scenarios)}


@pytest.mark.parametrize("case", CASES, ids=lambda c: c["id"])
def test_ground_truth_is_reproducible(case):
    """Catches dependency upgrades that change or break the simulation."""
    name = case["expected_tool"]
    result = json.loads(TOOLS[name].invoke(case["expected_params"]))
    score, details = score_simulation_correctness(result, case["ground_truth"], name)
    assert score == 1.0, details


def test_param_score_counts_wrong_and_missing_values():
    score, details = score_param_extraction(
        {"supply_temp_c": 90, "n_consumers": 4},
        {"supply_temp_c": 90.0, "n_consumers": 3, "pipe_length_km": 1.0},
    )
    assert score == pytest.approx(1 / 3, abs=1e-3)
    assert details["pipe_length_km"]["actual"] is None


def test_no_tool_call_scores_zero():
    assert score_param_extraction(None, {"n_consumers": 3})[0] == 0.0
    assert score_simulation_correctness(None, {}, None)[0] == 0.0


@pytest.mark.parametrize(("loss", "expected"), [(101, 1.0), (104, 0.5), (110, 0.0)])
def test_heat_loss_tolerance_bands(loss, expected):
    truth = {"pipe_heat_loss_kw": 100, "mass_flow_kg_s": 1.5, "supply_temp_c": 90, "return_temp_c": 89}
    score, _ = score_simulation_correctness(
        {"pipe_heat_loss_kw": loss, "total_mass_flow_kg_s": 1.5}, truth, "run_heating_network_simulation"
    )
    assert score == expected


@pytest.mark.parametrize("case", CASES, ids=lambda c: c["id"])
def test_wrong_consumer_flow_fails_the_simulation_score(case):
    """Pipe heat loss barely depends on this parameter, so it needs its own check."""
    name = case["expected_tool"]
    result = json.loads(TOOLS[name].invoke({**case["expected_params"], "consumer_mass_flow_kg_s": 1.1}))
    assert score_simulation_correctness(result, case["ground_truth"], name)[0] == 0.0


def test_comparison_favours_lower_heat_loss():
    """More heat lost in the pipes must never be presented as the better result."""
    args = {"scenario_a_supply_temp_c": 90, "scenario_b_supply_temp_c": 70}
    summary = json.loads(compare_scenarios.invoke(args))["comparison_summary"]
    assert summary["lower_heat_loss_scenario"] == "B"
    assert summary["heat_loss_difference_kw"] > 0
