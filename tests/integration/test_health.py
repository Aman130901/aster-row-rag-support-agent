"""Integration tests for FastAPI endpoints."""

import pytest
from httpx import ASGITransport, AsyncClient
from app.api import app


@pytest.mark.asyncio
async def test_health_endpoint():
    """Tests GET /health returns 200 and expected payload."""
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.get("/health")
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "ok"
        assert data["app_name"] == "Aster & Row Support Agent"
        assert "snapshot_at" in data


@pytest.mark.asyncio
async def test_chat_endpoint():
    """Tests POST /chat returns 200 and valid SupportResponse model."""
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        payload = {"message": "What is your standard return policy?", "session_id": "test-session-1"}
        response = await client.post("/chat", json=payload)
        assert response.status_code == 200
        data = response.json()
        assert "answer" in data
        assert "30" in data["answer"]
        assert "01-returns-policy-current.md#Standard return window" in data["sources"]
        assert data["session_id"] == "test-session-1"
