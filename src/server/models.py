import logging

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from src.models.downloader import ModelDownloader
from src.models.registry import ModelRegistry
from src.server.state import task_configs
from src.tasks.detection import get_color

logger = logging.getLogger(__name__)

router = APIRouter()

try:
    from src.models.ultralytics import UltralyticsYOLO
    ModelRegistry.register("ultralytics", UltralyticsYOLO)
except ImportError:
    logger.warning("ultralytics not available — model loading disabled")


class LoadRequest(BaseModel):
    model_id: str


class UnloadRequest(BaseModel):
    model_id: str


class FilterRequest(BaseModel):
    enabled: dict[str, bool] = {}
    thresholds: dict[str, float] = {}
    nms_iou: float = 0.0
    nms_conf: float = 0.0


@router.get("/api/models/list")
async def list_models():
    available = ModelDownloader.get_catalog()
    loaded_ids = ModelRegistry.list_loaded()
    loaded_info = []
    for entry in available:
        path = ModelDownloader.get_path(entry["filename"])
        entry["size_mb"] = round(path.stat().st_size / (1024 * 1024), 1) if path.exists() else None
    for mid in loaded_ids:
        entry = ModelDownloader.find(mid)
        loaded_info.append({
            "id": mid,
            "status": "ready",
            **({"family": entry.family, "task": entry.task, "params_m": entry.params_m} if entry else {}),
        })
    return {"available": available, "loaded": loaded_info}


@router.post("/api/models/load")
async def load_model(body: LoadRequest):
    entry = ModelDownloader.find(body.model_id)
    if entry is None:
        raise HTTPException(404, f"Unknown model: {body.model_id}")
    if ModelRegistry.is_loaded(body.model_id):
        return {"status": "already_loaded", "model_id": body.model_id}
    if ModelRegistry.get_provider(entry.provider) is None:
        raise HTTPException(400, f"Provider '{entry.provider}' is not available (check dependencies)")
    path = ModelDownloader.ensure(entry.filename)
    await ModelRegistry.load(body.model_id, entry.provider, str(path))
    return {"status": "loaded", "model_id": body.model_id}


@router.post("/api/models/unload")
async def unload_model(body: UnloadRequest):
    if not ModelRegistry.is_loaded(body.model_id):
        raise HTTPException(404, f"Model not loaded: {body.model_id}")
    await ModelRegistry.unload(body.model_id)
    return {"status": "unloaded", "model_id": body.model_id}


@router.delete("/api/models/{model_id}")
async def delete_model(model_id: str):
    entry = ModelDownloader.find(model_id)
    if entry is None:
        raise HTTPException(404, f"Unknown model: {model_id}")
    if ModelRegistry.is_loaded(model_id):
        raise HTTPException(409, f"Unload model '{model_id}' before deleting")
    path = ModelDownloader.get_path(entry.filename)
    if not path.exists():
        raise HTTPException(404, f"Weight file not found on disk: {entry.filename}")
    path.unlink()
    logger.info("Deleted model weight: %s", path)
    return {"status": "deleted", "model_id": model_id, "filename": entry.filename}


@router.get("/api/models/{model_id}/classes")
async def get_classes(model_id: str):
    provider = ModelRegistry._loaded.get(model_id)
    if provider is None:
        raise HTTPException(404, f"Model not loaded: {model_id}")
    try:
        names = provider.class_names
    except AttributeError:
        names = []
    return {"classes": dict(enumerate(names)) if names else {}}


@router.get("/api/models/{model_id}/filter")
async def get_model_filter(model_id: str):
    cfg = task_configs.get(model_id, {})
    provider = ModelRegistry._loaded.get(model_id)
    num_classes = len(provider.class_names) if provider and provider.class_names else 0
    colors = {str(i): list(get_color(i)) for i in range(num_classes)}
    return {
        "enabled": cfg.get("enabled", {}),
        "thresholds": cfg.get("thresholds", {}),
        "nms_iou": cfg.get("nms_iou", 0.0),
        "nms_conf": cfg.get("nms_conf", 0.0),
        "colors": colors,
    }


@router.put("/api/models/{model_id}/filter")
async def set_model_filter(model_id: str, body: FilterRequest):
    task_configs[model_id] = {
        "enabled": {str(k): v for k, v in body.enabled.items()},
        "thresholds": {str(k): v for k, v in body.thresholds.items()},
        "nms_iou": body.nms_iou,
        "nms_conf": body.nms_conf,
    }
    return {"status": "ok", "model_id": model_id}
