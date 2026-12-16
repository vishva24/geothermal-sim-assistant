"""Tests for the MCP server, through a real client session rather than by
calling the Python functions, so schemas and error handling are covered too."""

import math
import sys
from pathlib import Path

import pytest
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from mcp.shared.memory import create_connected_server_and_client_session

from mcp_server.server import Scenario, mcp, simulate

ROOT = Path(__file__).parent.parent

pytestmark = pytest.mark.anyio


@pytest.fixture
def anyio_backend():
    return "asyncio"


async def call(tool: str, args: dict):
    async with create_connected_server_and_client_session(mcp._mcp_server) as session:
        return await session.call_tool(tool, args)


async def test_heat_loss_matches_analytical_estimate():
    """Q = U * A * dT, computed by hand for the default network."""
    result = await call("simulate_network", {})
    area = math.pi * 0.15 * 200 + 6 * math.pi * 0.10 * 500  # main pipe + 3 supply + 3 return
    expected_kw = 0.5 * area * (90 - 10) / 1000
    assert result.structuredContent["pipe_heat_loss_kw"] == pytest.approx(expected_kw, rel=0.02)


async def test_reports_all_parameters_used():
    result = await call("simulate_network", {"scenario": {"n_consumers": 5}})
    scenario = result.structuredContent["scenario"]
    assert scenario["n_consumers"] == 5
    assert scenario["supply_temp_c"] == 90.0


async def test_compare_prefers_lower_temperature():
    result = await call(
        "compare_scenarios",
        {"scenario_a": {"supply_temp_c": 90}, "scenario_b": {"supply_temp_c": 70}},
    )
    out = result.structuredContent
    assert out["lower_heat_loss"] == "B"
    assert out["heat_loss_difference_kw"] > 0


async def test_compare_identical_scenarios_is_equal():
    result = await call("compare_scenarios", {"scenario_a": {}, "scenario_b": {}})
    assert result.structuredContent["lower_heat_loss"] == "equal"


async def test_sweep_keeps_good_points_when_others_fail():
    result = await call(
        "sweep_parameter",
        # 0.02 m does not converge, -1 is out of range
        {"parameter": "pipe_diameter_m", "values": [0.1, 0.02, -1, 0.15]},
    )
    assert not result.isError
    ok = [p["error"] is None for p in result.structuredContent["points"]]
    assert ok == [True, False, False, True]


async def test_sweep_rejects_fractional_consumers():
    result = await call("sweep_parameter", {"parameter": "n_consumers", "values": [2, 2.5]})
    ok = [p["error"] is None for p in result.structuredContent["points"]]
    assert ok == [True, False]


@pytest.mark.parametrize(
    ("scenario", "message"),
    [
        ({"n_consumers": 0}, "greater than or equal to 1"),
        ({"pipe_diameter_m": 0.02}, "did not converge"),
        ({"geothermal_pressure_bar": 2.0}, "Unphysical"),
    ],
)
async def test_bad_input_is_a_tool_error(scenario, message):
    result = await call("simulate_network", {"scenario": scenario})
    assert result.isError
    assert message in result.content[0].text


async def test_simulation_prints_nothing_to_stdout(capfd):
    """stdout carries the protocol. Checked directly because the Python client
    skips stray lines, so the stdio test below would still pass."""
    simulate(Scenario())
    assert capfd.readouterr().out == ""


async def test_works_over_stdio():
    """Start the server as a subprocess, the way a real client does."""
    params = StdioServerParameters(
        command=sys.executable, args=["-m", "mcp_server.server"], cwd=str(ROOT)
    )
    async with stdio_client(params) as (read, write), ClientSession(read, write) as session:
        await session.initialize()
        names = {t.name for t in (await session.list_tools()).tools}
        assert names == {"simulate_network", "compare_scenarios", "sweep_parameter"}
        notes = await session.read_resource("geosim://model-notes")
        assert "NOT heat delivered" in notes.contents[0].text
        result = await session.call_tool("simulate_network", {})
        assert not result.isError
