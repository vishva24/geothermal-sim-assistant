"""
Demo client: starts the MCP server as a subprocess, lists what it offers and
runs a small experiment. Needs no LLM and no API key.

Run from the project root with:  python -m mcp_server.demo
"""

import asyncio
import sys

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client


async def main() -> None:
    server = StdioServerParameters(command=sys.executable, args=["-m", "mcp_server.server"])
    async with stdio_client(server) as (read, write), ClientSession(read, write) as session:
        info = await session.initialize()
        print(f"Connected to '{info.serverInfo.name}' (protocol {info.protocolVersion})")

        tools = (await session.list_tools()).tools
        resources = (await session.list_resources()).resources
        print("Tools:    ", ", ".join(t.name for t in tools))
        print("Resources:", ", ".join(str(r.uri) for r in resources))

        print("\nHow does supply temperature affect pipe heat loss?")
        sweep = await session.call_tool(
            "sweep_parameter",
            {"parameter": "supply_temp_c", "values": [60, 70, 80, 90, 100]},
        )
        for point in sweep.structuredContent["points"]:
            print(f"  {point['value']:5.0f} °C  {point['result']['pipe_heat_loss_kw']:6.2f} kW")

        print("\nWhat happens at 2 bar source pressure?")
        failed = await session.call_tool("simulate_network", {"scenario": {"geothermal_pressure_bar": 2}})
        print(f"  isError={failed.isError}: {failed.content[0].text}")


if __name__ == "__main__":
    asyncio.run(main())
