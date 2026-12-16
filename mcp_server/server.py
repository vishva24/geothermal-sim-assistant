"""
MCP server for the GeoThermal Sim Assistant.

Exposes the pandapipes network model to any Model Context Protocol client
(Claude Code, Claude Desktop, MCP Inspector, ...). No LLM or API key is needed
here: the client brings the model, this server brings the simulation.

Run over stdio with:  python -m mcp_server.server
"""

from typing import Annotated, Literal

from mcp.server.fastmcp import FastMCP
from mcp.server.fastmcp.exceptions import ToolError
from pydantic import BaseModel, Field

from simulation.network import build_district_heating_network, run_simulation

CP_WATER = 4186  # J/(kg K), same constant as simulation/network.py

MODEL_NOTES = """\
# What this model does and does not represent

- Consumers are mass-flow sinks. They draw water but extract no heat, so the
  temperature drop comes from pipe heat losses only.
- `pipe_heat_loss_kw` is heat lost to the ground (10 degC), summed over all
  pipes. It is NOT heat delivered to buildings, and lower is better.
- Return temperature is a result, not an input. A requested return temperature
  would have no effect on this network, so the tools do not accept one.
- A fixed 2.5 bar pump lift drives the circulation. Circulating flow is
  therefore much larger than the water drawn by consumers.
- Pressures are gauge pressures. The return header sits 2.5 bar below the
  source, so source pressures of 2.5 bar or less are rejected as unphysical.
- Results have not been validated against a reference network.
"""

mcp = FastMCP(
    "geosim",
    instructions=(
        "Thermohydraulic simulation of a simplified geothermal district heating "
        "network. Pass only parameters the user specified and leave the rest at "
        "their defaults. Read geosim://model-notes before interpreting results: "
        "the model gives pipe heat losses, not heat delivered to consumers."
    ),
)


# ── Schemas ──────────────────────────────────────────────────────────────────
# The bounds are published in the tool's JSON schema, so the client's model can
# see them, and they are enforced before a simulation starts.

class Scenario(BaseModel):
    """Network configuration. Omitted fields use the default."""

    supply_temp_c: float = Field(90.0, ge=30, le=100, description="Supply temperature in °C")
    n_consumers: int = Field(3, ge=1, le=50, description="Number of consumers")
    consumer_mass_flow_kg_s: float = Field(0.5, gt=0, le=10, description="Water drawn per consumer in kg/s")
    pipe_length_km: float = Field(0.5, gt=0, le=20, description="Length of each distribution pipe in km")
    pipe_diameter_m: float = Field(0.1, gt=0, le=1, description="Distribution pipe diameter in m")
    geothermal_pressure_bar: float = Field(6.0, gt=0, le=25, description="Source pressure in bar (gauge)")


class SimulationOutput(BaseModel):
    supply_temp_c: float
    return_temp_c: float = Field(description="Temperature at the return header; a result, not a setpoint")
    pipe_heat_loss_kw: float = Field(description="Heat lost to the ground over all pipes; not delivered heat")
    consumer_draw_kg_s: float = Field(description="Total water drawn by consumers")
    circulating_flow_kg_s: float = Field(description="Flow through the main supply pipe")
    supply_pressure_bar: float
    return_pressure_bar: float
    max_velocity_m_s: float
    scenario: Scenario = Field(description="All parameters used, including defaults")


class ComparisonOutput(BaseModel):
    scenario_a: SimulationOutput
    scenario_b: SimulationOutput
    heat_loss_difference_kw: float = Field(description="Heat loss of A minus heat loss of B")
    lower_heat_loss: Literal["A", "B", "equal"]


class SweepPoint(BaseModel):
    value: float
    result: SimulationOutput | None = None
    error: str | None = None


class SweepOutput(BaseModel):
    parameter: str
    points: list[SweepPoint]


SweepParameter = Literal[
    "supply_temp_c",
    "n_consumers",
    "consumer_mass_flow_kg_s",
    "pipe_length_km",
    "pipe_diameter_m",
    "geothermal_pressure_bar",
]


# ── Simulation ───────────────────────────────────────────────────────────────

def simulate(scenario: Scenario) -> SimulationOutput:
    """Run one scenario. Raises ToolError rather than returning unusable numbers."""
    net = build_district_heating_network(
        supply_temp_k=scenario.supply_temp_c + 273.15,
        geothermal_pressure_bar=scenario.geothermal_pressure_bar,
        consumer_mass_flow=scenario.consumer_mass_flow_kg_s,
        n_consumers=scenario.n_consumers,
        pipe_length_km=scenario.pipe_length_km,
        pipe_diameter_m=scenario.pipe_diameter_m,
    )
    result = run_simulation(net)

    # run_simulation reports a failure as status text plus all-zero results,
    # which a model could easily present as a real "0 kW".
    if result.status != "converged":
        raise ToolError(f"Simulation {result.status}")

    # pandapipes can converge on negative pressures and only logs a warning.
    lowest = min(result.junction_pressures.values())
    if lowest <= 0:
        raise ToolError(
            f"Unphysical result: pressure falls to {lowest} bar. "
            "Increase geothermal_pressure_bar (the pump lift is 2.5 bar)."
        )

    # Energy balance per pipe. SimulationResult.total_heat_output_kw is not used:
    # it multiplies by the consumer draw instead of the flow in the pipes, which
    # understates the losses (2 kW instead of 41 kW for the default network).
    pipes = net.res_pipe
    flow = pipes["mdot_from_kg_per_s"].abs()
    drop = (pipes["t_from_k"] - pipes["t_to_k"]).abs()

    return SimulationOutput(
        supply_temp_c=result.supply_temp_c,
        return_temp_c=result.return_temp_c,
        pipe_heat_loss_kw=round(float((flow * CP_WATER * drop).sum()) / 1000, 2),
        consumer_draw_kg_s=result.mass_flow_kg_s,
        circulating_flow_kg_s=round(float(flow.iloc[0]), 3),
        supply_pressure_bar=result.pressure_supply_bar,
        return_pressure_bar=result.pressure_return_bar,
        max_velocity_m_s=round(float(pipes["v_mean_m_per_s"].abs().max()), 3),
        scenario=scenario,
    )


# ── Tools and resource ───────────────────────────────────────────────────────

@mcp.tool()
def simulate_network(scenario: Scenario = Scenario()) -> SimulationOutput:
    """Simulate one district heating network and return temperatures, pressures,
    flows and pipe heat losses."""
    return simulate(scenario)


@mcp.tool()
def compare_scenarios(scenario_a: Scenario, scenario_b: Scenario) -> ComparisonOutput:
    """Simulate two networks and compare their pipe heat losses. The scenarios may
    differ in any parameter."""
    a, b = simulate(scenario_a), simulate(scenario_b)
    diff = round(a.pipe_heat_loss_kw - b.pipe_heat_loss_kw, 2)
    return ComparisonOutput(
        scenario_a=a,
        scenario_b=b,
        heat_loss_difference_kw=diff,
        lower_heat_loss="equal" if diff == 0 else "B" if diff > 0 else "A",
    )


@mcp.tool()
def sweep_parameter(
    parameter: SweepParameter,
    values: Annotated[list[float], Field(min_length=2, max_length=20)],
    base: Scenario = Scenario(),
) -> SweepOutput:
    """Vary one parameter over 2 to 20 values and hold the rest at the base scenario.
    Values that are invalid or fail to converge are reported as errors per point."""
    points = []
    for value in values:
        try:
            scenario = Scenario.model_validate({**base.model_dump(), parameter: value})
            points.append(SweepPoint(value=value, result=simulate(scenario)))
        except (ToolError, ValueError) as exc:  # pydantic's ValidationError is a ValueError
            points.append(SweepPoint(value=value, error=str(exc)))
    return SweepOutput(parameter=parameter, points=points)


@mcp.resource("geosim://model-notes", mime_type="text/markdown")
def model_notes() -> str:
    """Assumptions and limits needed to interpret the results correctly."""
    return MODEL_NOTES


if __name__ == "__main__":
    mcp.run()
