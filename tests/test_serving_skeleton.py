"""Tests for Day-0 FastAPI, A2A v1.0, and Phase 1 MCP serving skeleton."""

from fastapi.testclient import TestClient

from sec_research_copilot.contracts.config import Settings
from sec_research_copilot.serving.app import create_app


def test_healthz_and_graph_stub() -> None:
    app = create_app(Settings(database_url=None))
    with TestClient(app) as client:
        resp = client.get("/healthz")
        assert resp.status_code == 200
        body = resp.json()
        assert body["status"] == "ok"
        assert body["db_configured"] is False

        graph_resp = client.get("/graph/NVDA")
        assert graph_resp.status_code == 200
        assert graph_resp.json()["ticker"] == "NVDA"


def test_a2a_agent_card_and_send_message() -> None:
    app = create_app(Settings(database_url=None))
    with TestClient(app) as client:
        card_resp = client.get("/.well-known/agent-card.json")
        assert card_resp.status_code == 200
        card = card_resp.json()
        required_fields = {
            "name",
            "description",
            "version",
            "supportedInterfaces",
            "capabilities",
            "defaultInputModes",
            "defaultOutputModes",
            "skills",
        }
        assert required_fields.issubset(card.keys())
        skill_ids = {s["id"] for s in card["skills"]}
        assert skill_ids == {"sec-pit-research", "supply-chain-exposure"}

        rpc_resp = client.post(
            "/a2a",
            json={
                "jsonrpc": "2.0",
                "id": "1",
                "method": "SendMessage",
                "params": {"message": {"role": "ROLE_USER", "parts": [{"text": "NVDA revenue?"}]}},
            },
        )
        assert rpc_resp.status_code == 200
        assert rpc_resp.headers.get("A2A-Version") == "1.0"
        rpc_body = rpc_resp.json()
        assert rpc_body["result"]["message"]["role"] == "ROLE_AGENT"


def test_mcp_initialize_and_tools_list_omits_phase2_tools() -> None:
    app = create_app(Settings(database_url=None))
    headers = {"Accept": "application/json, text/event-stream"}
    with TestClient(app) as client:
        init_resp = client.post(
            "/mcp/",
            headers=headers,
            json={
                "jsonrpc": "2.0",
                "id": 1,
                "method": "initialize",
                "params": {
                    "protocolVersion": "2025-03-26",
                    "capabilities": {},
                    "clientInfo": {"name": "pytest-client", "version": "0.1.0"},
                },
            },
        )
        assert init_resp.status_code == 200
        init_result = init_resp.json()["result"]
        assert init_result["serverInfo"]["name"] == "sec-research-copilot"

        list_resp = client.post(
            "/mcp/",
            headers=headers,
            json={"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}},
        )
        assert list_resp.status_code == 200
        tools = list_resp.json()["result"]["tools"]
        names = {t["name"] for t in tools}
        assert names == {
            "get_pit_fundamentals",
            "search_sec_filings",
            "get_risk_factor_diff",
            "trace_supply_chain_exposure",
        }
        assert "trace_supply_chain_exposure" in names
