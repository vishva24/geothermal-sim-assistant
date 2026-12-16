# 🌍 GeoThermal Sim Assistant

> An LLM-powered agentic interface for deep geothermal district heating network simulation, built on [pandapipes](https://www.pandapipes.org/) and [LangGraph](https://github.com/langchain-ai/langgraph).

---

## Overview

GeoThermal Sim Assistant bridges the gap between complex thermohydraulic simulations and accessible natural language interaction. Users can query, configure, and compare geothermal district heating network scenarios through a conversational AI agent — without needing to write simulation code directly.

This project is motivated by the challenges of integrating deep geothermal energy into urban heating infrastructure.

---

## Architecture

```
User (Natural Language)
        │
        ▼
┌─────────────────────┐
│   Chainlit UI /     │
│   FastAPI Endpoint  │
└────────┬────────────┘
         │
         ▼
┌───────────────────────────────────────────────────────┐
│        LangGraph Agent                                │
│                                                       │
│  ┌──────────┐  ┌─────────────┐                        │
│  │ LLM Node │→ │ Tool Router │                        │
│  └──────────┘  └──────┬──────┘                        │
│                        │                              │
│         ┌──────────────┼──────────────┐               │
│         ▼              ▼              ▼               │
│  run_simulation  compare_scenarios  explain_concept   │
└───────────────────────────────────────────────────────┘
         │
         ▼
┌─────────────────────┐
│   pandapipes        │
│   Thermohydraulic   │
│   Simulation Engine │
└─────────────────────┘
```

### Components

| Module | Description |
|--------|-------------|
| `simulation/network.py` | pandapipes network builder & simulation runner |
| `agent/agent.py` | LangGraph agent with 3 simulation tools |
| `api/main.py` | FastAPI REST endpoints (`/chat`, `/simulate`) |
| `app.py` | Chainlit conversational UI |
| `mcp_server/server.py` | MCP server exposing the simulation to any MCP client |

---

## Network Model

The simulated network represents a simplified **deep geothermal district heating doublet** connected to urban consumers:

```
[Geothermal Doublet]
        │ (hot water, 60–100°C)
        ▼
[Circulation Pump]
        │
        ▼
[Main Supply Pipe]
        │
   ┌────┴───────────────────────────────────────────────┐
   │                                                    │
   │     [Consumer 1] [Consumer 2] ... [Consumer N]      │
   │                                                    │
   └────┬───────────────────────────────────────────────┘
        ▼
[Return Header] → back to geothermal source
```

**Simulated variables:**
- Supply & return temperatures (°C)
- Junction pressures (bar)
- Mass flow rates (kg/s)
- Pipe flow velocities (m/s)
- Circulating flow (kg/s)
- Pipe heat loss (kW)

---

## Features

- **Natural Language Interface** — Ask questions like *"What happens if I add 2 more consumers?"* and get simulation-backed answers
- **Parametric Simulation** — Configure supply temperature, pipe geometry, number of consumers, mass flow, and pressure
- **Scenario Comparison** — Side-by-side analysis of network configurations (e.g. high-temp vs. low-temp geothermal integration)
- **REST API** — `/simulate` endpoint for direct programmatic access to pandapipes results
- **MCP Server** — Use the simulation from Claude Code, Claude Desktop or any other MCP client, without a Groq key
- **Agentic Reasoning** — LangGraph agent decides when to run a simulation vs. explain a concept

---

## Evaluation

The `benchmark/` package provides a repeatable evaluation harness for the agent, inspired by **RAGAS-style component-level evaluation** — measuring retrieval (parameter extraction) and generation (simulation correctness) independently rather than relying solely on end-to-end metrics.

### Metrics

| Metric | What it measures | Scoring |
|--------|-----------------|---------|
| **Parameter Extraction Accuracy** | How precisely the agent parses numeric values from natural language prompts and maps them to the correct simulation parameters | Fraction of expected parameters extracted within 1% numeric tolerance |
| **Simulation Correctness Score** | Whether the pandapipes result returned by the agent matches pre-computed ground truth | Pipe heat loss and consumer mass flow each score 1.0 within 2%, 0.5 within 5%, 0.0 otherwise; the lower one counts |
| **Latency** | End-to-end wall-clock time, broken down into pandapipes simulation time vs. estimated LLM round-trip time | Seconds (total / sim / LLM) |

A test case **passes** when both Parameter Extraction and Simulation Correctness reach ≥ 80%.

### Latest Results

From the GitHub Actions run on 5 December 2026 (model: `openai/gpt-oss-20b` via Groq, pandapipes 0.13.0, 10 test cases):

| Test Case | Prompt (excerpt) | Tool | Param % | Sim % | Latency | Status |
|-----------|-----------------|------|---------|-------|---------|--------|
| tc_001 | 3 consumers, 90°C supply, 60°C return | simulate | 100% | 100% | 1.65s | PASS |
| tc_002 | 5 consumers, 0.8 kg/s mass flow | simulate | 100% | 100% | 1.02s | PASS |
| tc_003 | 80°C supply, 50°C return, 1 km pipe, 3 consumers | simulate | 100% | 100% | 1.56s | PASS |
| tc_004 | Compare 90/60°C vs 70/40°C, 3 consumers | compare | 100% | 100% | 1.09s | PASS |
| tc_005 | 4 consumers, 6 bar, 0.12 m diameter | simulate | 100% | 100% | 1.76s | PASS |
| tc_006 | 2 consumers, 95/65°C, 8 bar | simulate | 100% | 100% | 1.25s | PASS |
| tc_007 | 6 consumers, 0.3 kg/s | simulate | 100% | 100% | 1.29s | PASS |
| tc_008 | Compare 95/65°C vs 60/35°C, 4 consumers | compare | 100% | 100% | 1.53s | PASS |
| tc_009 | 0.15 m diameter, 2 km pipe | simulate | 100% | 100% | 1.63s | PASS |
| tc_010 | 7 consumers, 85/55°C, 1.5 km pipes | simulate | 100% | 100% | 1.66s | PASS |
| **Total** | — | **10/10 correct tool** | **100%** | **100%** | **avg 1.44s** | **10/10** |

**These results predate a correction.** Until December 2026 the simulation reported a "total heat output" of 2.02 kW for the default network. It was meant to represent pipe heat losses but used the consumer draw instead of the circulating flow, so it was about 20 times too low. The value is now called `pipe_heat_loss_kw` (about 41 kW), the ground truth has been regenerated, and the score also checks mass flow. The table above, `eval_report.json` and `eval_chart.png` come from runs before this change.

**Reading these results:** the simulation-correctness ground truth is computed with the same pandapipes model, so this suite measures whether the agent **selects the right tool and passes the right parameters** — i.e. tool routing and parameter-extraction accuracy — not the physical accuracy of the network model. Latency is dominated by the LLM: pandapipes takes about 0.05 s per run, the rest is the LLM round-trip.

**History:** the first version (May 2026) used `llama-3.1-8b-instant` and also passed 10/10, at an average of 28.4 s per test. CI caught two breakages since then: Groq retired that model (replaced by `openai/gpt-oss-20b`), and pandapipes 0.18 no longer converges on this network, so pandapipes is now pinned to 0.13.0, the version used for the original results. The system prompt also tells the agent to pass only the parameters the user specified, and the evaluator logs the tool arguments for each test.

### Running the Evaluation

```bash
# Run all 10 test cases and save benchmark/eval_report.json
python -m benchmark.evaluator

# Print terminal report and generate benchmark/eval_chart.png
python -m benchmark.report
```

### Experiment Tracking

Each evaluator run is automatically logged to **MLflow** and optionally uploaded to **AWS S3**:

- MLflow experiment `geosim-agent-eval` — logs model name, tolerance thresholds, aggregate metrics, and per-test scores as step-indexed series so runs can be compared over time
- S3 artefacts: `python -m benchmark.upload_to_s3` uploads to a timestamped folder (`geosim-eval/YYYYMMDD_HHMMSS/`) so every run is preserved; the evaluator's automatic upload writes the latest run to `geosim-eval/`

### Continuous Integration

The workflow `.github/workflows/tests.yml` runs the pytest suite and the MCP demo client on every push and pull request. It makes no LLM calls and needs no API key. It checks that the benchmark ground truth is still reproducible, that the scoring behaves as documented, and that the MCP server works through a real client session.

```bash
pip install -r requirements-dev.txt
python -m pytest
```

The workflow `.github/workflows/agent-eval.yml` runs the full evaluation suite on every push and pull request. The job fails if any test case fails, and the JSON report is stored as a build artefact. It needs a `GROQ_API_KEY` repository secret.

```bash
# View all runs and compare metrics across evaluations
mlflow ui        # opens http://localhost:5000

# Upload latest results to S3 without re-running the test suite
python -m benchmark.upload_to_s3
```

Set the following variables in `.env` to enable S3 upload (MLflow works without any credentials):

```
AWS_ACCESS_KEY_ID=...
AWS_SECRET_ACCESS_KEY=...
AWS_DEFAULT_REGION=eu-north-1
S3_BUCKET_NAME=your-bucket-name
```

---

## Quick Start

### 1. Clone & install

```bash
git clone https://github.com/vishva24/geothermal-sim-assistant.git
cd geothermal-sim-assistant
pip install -r requirements.txt
```

### 2. Configure environment

```bash
cp .env.example .env
# then add your own groq_api_key (free at https://console.groq.com)
```

### 3. Run the Chainlit UI

```bash
chainlit run app.py
```

Open [http://localhost:8000](http://localhost:8000) in your browser.

### 4. Or run the FastAPI backend

```bash
uvicorn api.main:app --reload
```

API docs at [http://localhost:8000/docs](http://localhost:8000/docs)

---

## MCP Server

`mcp_server/` exposes the simulation through the [Model Context Protocol](https://modelcontextprotocol.io). The client supplies the LLM, so no Groq key is needed.

| Name | Type | Purpose |
|------|------|---------|
| `simulate_network` | tool | Run one scenario |
| `compare_scenarios` | tool | Compare two scenarios that may differ in any parameter |
| `sweep_parameter` | tool | Vary one parameter over 2–20 values, with errors reported per point |
| `geosim://model-notes` | resource | Assumptions the client needs to interpret results correctly |

Try it without any LLM:

```bash
python -m mcp_server.demo
```

```
How does supply temperature affect pipe heat loss?
     60 °C   25.87 kW
     70 °C   31.01 kW
     80 °C   36.12 kW
     90 °C   41.20 kW
    100 °C   46.25 kW
```

**Claude Code:** the repository contains a `.mcp.json`, so starting `claude` in the project folder (with the Python environment activated) offers the `geosim` server for approval. Other clients can start it over stdio with `python -m mcp_server.server` from the project root.

**Design decisions**

- **Failures are errors, not zeros.** A run that does not converge, or converges with zero or negative pressure, is returned as a tool error so the model cannot present it as a result.
- **Limits are in the schema.** Parameter ranges are visible to the client's model and enforced before a simulation starts.
- **No return temperature input.** It has no effect in this network model, so the tools do not accept one.
- **Heat loss is an energy balance over the pipes.** The agent, REST API and MCP server all use the same value. A test checks it against a hand calculation (Q = U · A · ΔT).

---

## Example Interactions

The numbers below are outputs of the simulation tools.

**Simulation query:**
```
User: Run a simulation with 3 consumers at 90°C supply and 60°C return

Agent: → calls run_heating_network_simulation(supply_temp_c=90, return_temp_c=60, n_consumers=3)

- Total mass flow: 1.5 kg/s
- Supply temperature: 90.0°C, temperature at the return header: 89.68°C
- Heat lost in the pipes: 41.2 kW
```

**Scenario comparison:**
```
User: Compare 90/60°C vs 70/40°C scenarios with 3 consumers

Agent: → calls compare_scenarios(...)

Scenario A (90/60°C): 41.2 kW lost in the pipes
Scenario B (70/40°C): 31.01 kW lost in the pipes
→ Scenario B loses less heat. Delivered heat is not modelled.
```

**Concept question:**
```
User: What is a geothermal doublet?

Agent: A geothermal doublet consists of two boreholes: one production well 
that extracts hot water from deep underground (1–5 km)...
```

---

## Limitations

This is a prototype focused on the **agent layer** (tool routing, parameter extraction, evaluation), not on a validated physical model:

- Consumers are modelled as mass-flow sinks, so they draw water but do not extract heat. The temperature drop in the results therefore comes from pipe heat losses only, and the requested return temperature is not enforced by the network. The reported `pipe_heat_loss_kw` is heat lost to the ground, not heat delivered to buildings.
- Concept explanations come from a small built-in glossary rather than from retrieval.
- The evaluation suite has 10 test cases; a larger and more varied set (ambiguous prompts, missing parameters, multi-turn follow-ups) would be the next step.

Next steps: replace the sinks with pandapipes heat-consumer components so return temperatures and delivered heat are physically meaningful, and validate results against a reference case.

---

## Direct API Usage

```python
import requests

# Run a simulation directly
response = requests.post("http://localhost:8000/simulate", json={
    "supply_temp_c": 90,
    "return_temp_c": 60,
    "n_consumers": 4,
    "consumer_mass_flow_kg_s": 0.6,
    "pipe_length_km": 0.8,
    "pipe_diameter_m": 0.12,
    "geothermal_pressure_bar": 7.0
})

result = response.json()
print(f"Pipe heat loss: {result['pipe_heat_loss_kw']} kW")
print(f"Pressure drop: {result['pressure_drop_bar']} bar")
```

---

## Tech Stack

| Layer | Technology |
|-------|-----------|
| Simulation | [pandapipes](https://pandapipes.org) |
| Agent Framework | [LangGraph](https://github.com/langchain-ai/langgraph) |
| LLM | Groq `openai/gpt-oss-20b` by default (via langchain-groq; set `GROQ_MODEL` to change). Earlier results used `llama-3.1-8b-instant`, which Groq retired in August 2026 |
| Tool Protocol | [Model Context Protocol](https://modelcontextprotocol.io) (Python SDK) |
| Backend | FastAPI |
| UI | Chainlit |
| Data | pandas, numpy |
| Experiment Tracking | MLflow |
| Artefact Storage | AWS S3 (boto3) |

---

## Context

This project explores the integration of LLM-based agentic interfaces
with domain-specific simulation tools — specifically thermohydraulic
modeling of district heating networks. It demonstrates how natural
language interaction can make complex energy system simulations
accessible to planners, engineers, and researchers without requiring
direct programming knowledge.

---

## Author

**Vishva Hirenkumar Jani**  
AI Systems & Backend Engineer  
[linkedin.com/in/vishva-jani](https://linkedin.com/in/vishva-jani)  
Fraunhofer IPK Berlin / Brandenburg University of Technology

---

## License

MIT License — see [LICENSE](LICENSE) for details.
