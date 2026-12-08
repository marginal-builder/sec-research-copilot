"""Post-deploy live smoke test covering REST, MCP Streamable HTTP, and A2A v1.0."""

from __future__ import annotations

import argparse
import sys

import httpx


def run_smoke_test(base_url: str) -> None:
    """Verify REST, MCP, and A2A v1.0 endpoints against a deployed service."""
    root = base_url.rstrip("/")
    with httpx.Client(timeout=60.0) as client:
        # 1. REST liveness + fundamentals + BYO-Token 401 guard
        hz = client.get(f"{root}/healthz")
        hz.raise_for_status()
        assert hz.json()["status"] == "ok"

        fund = client.get(f"{root}/api/v1/fundamentals/NVDA")
        fund.raise_for_status()
        assert fund.json()["cik"] == "0001045810"

        ohlcv = client.get(f"{root}/api/v1/ohlcv/NVDA")
        assert ohlcv.status_code == 401, (
            f"Expected 401 without X-Tiingo-Token, got {ohlcv.status_code}"
        )

        # 2. MCP Streamable HTTP initialize + tools/list
        mcp_headers = {"Accept": "application/json, text/event-stream"}
        init = client.post(
            f"{root}/mcp/",
            headers=mcp_headers,
            json={
                "jsonrpc": "2.0",
                "id": 1,
                "method": "initialize",
                "params": {
                    "protocolVersion": "2025-03-26",
                    "capabilities": {},
                    "clientInfo": {"name": "smoke-test", "version": "1.0.0"},
                },
            },
        )
        init.raise_for_status()

        tools = client.post(
            f"{root}/mcp/",
            headers=mcp_headers,
            json={"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}},
        )
        tools.raise_for_status()
        names = {t["name"] for t in tools.json()["result"]["tools"]}
        assert "get_pit_fundamentals" in names
        assert "trace_supply_chain_exposure" not in names

        # 3. A2A v1.0 Agent Card + SendMessage
        card = client.get(f"{root}/.well-known/agent-card.json")
        card.raise_for_status()
        assert "supportedInterfaces" in card.json()

        a2a = client.post(
            f"{root}/a2a",
            json={
                "jsonrpc": "2.0",
                "id": "smoke-1",
                "method": "SendMessage",
                "params": {"message": {"role": "ROLE_USER", "parts": [{"text": "NVDA revenue?"}]}},
            },
        )
        a2a.raise_for_status()
        assert a2a.headers.get("a2a-version") == "1.0"

    print(f"Smoke test PASSED against {root}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run live post-deploy smoke test")
    parser.add_argument("--base-url", required=True, help="Deployed Render base URL")
    args = parser.parse_args()
    try:
        run_smoke_test(args.base_url)
    except Exception as exc:
        print(f"Smoke test FAILED: {exc}")
        sys.exit(1)


if __name__ == "__main__":
    main()
