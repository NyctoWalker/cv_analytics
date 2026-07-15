import pytest
from httpx import ASGITransport, AsyncClient

from src.main import app


@pytest.fixture
async def client():
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as ac:
        yield ac


async def test_list_models(client):
    resp = await client.get("/api/models/list")
    assert resp.status_code == 200
    data = resp.json()
    assert "available" in data
    assert "loaded" in data
    assert isinstance(data["available"], list)
    assert isinstance(data["loaded"], list)
    assert len(data["available"]) > 0
    assert data["loaded"] == []


async def test_list_models_structure(client):
    resp = await client.get("/api/models/list")
    data = resp.json()
    for entry in data["available"]:
        assert "id" in entry
        assert "provider" in entry
        assert "family" in entry
        assert "variant" in entry
        assert "task" in entry
        assert "params_m" in entry
        assert "filename" in entry
        assert isinstance(entry["id"], str)
        assert isinstance(entry["provider"], str)
        assert isinstance(entry["family"], str)
        assert isinstance(entry["variant"], str)
        assert isinstance(entry["task"], str)
        assert isinstance(entry["params_m"], (int, float))
        assert isinstance(entry["filename"], str)


async def test_list_models_has_known_families(client):
    resp = await client.get("/api/models/list")
    data = resp.json()
    families = {e["family"] for e in data["available"]}
    assert "YOLOv8 Detection" in families
    assert "YOLOv8 Segmentation" in families
    assert "YOLOv8 Pose" in families
    assert "YOLOv11 Detection" in families
    assert "YOLOv11 Segmentation" in families
    assert "YOLOv12 Detection" in families
    assert "YOLOv12 Segmentation" in families
    assert "YOLOv26 Detection" in families
    assert "YOLOv26 Segmentation" in families


async def test_load_nonexistent_model(client):
    resp = await client.post("/api/models/load", json={"model_id": "nonexistent_model"})
    assert resp.status_code == 404


async def test_unload_nonexistent_model(client):
    resp = await client.post("/api/models/unload", json={"model_id": "nonexistent_model"})
    assert resp.status_code == 404


async def test_delete_nonexistent_model(client):
    resp = await client.delete("/api/models/nonexistent_model")
    assert resp.status_code == 404


async def test_delete_not_on_disk(client):
    resp = await client.delete("/api/models/yolov8x")
    assert resp.status_code == 404


async def test_classes_not_loaded(client):
    resp = await client.get("/api/models/yolov8n/classes")
    assert resp.status_code == 404
