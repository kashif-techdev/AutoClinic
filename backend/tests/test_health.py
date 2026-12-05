"""API health endpoint tests."""

from app.main import app
from fastapi.testclient import TestClient

client = TestClient(app)


def test_health_endpoint_reports_api_status() -> None:
    response = client.get("/api/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}
