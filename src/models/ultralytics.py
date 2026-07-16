from pathlib import Path
from typing import Optional

import numpy as np
from ultralytics import YOLO

from src.models.base import BaseModelProvider, InferenceResult, Detection
from src.utils.stats import Timer


class UltralyticsYOLO(BaseModelProvider):
    def __init__(self) -> None:
        self._model: Optional[YOLO] = None
        self._class_names: list[str] = []
        self._task_type: str = "detect"

    async def load(self, model_path: str, device: str = "auto") -> None:
        path = Path(model_path)
        if not path.exists():
            msg = f"Model not found: {model_path}"
            raise FileNotFoundError(msg)
        self._model = YOLO(str(path))
        self._class_names = list(self._model.names.values())
        self._task_type = self._model.task

    async def infer(self, frame: np.ndarray) -> Optional[InferenceResult]:
        if self._model is None:
            return None
        with Timer() as _t:
            results = self._model(frame, verbose=False)
        detections = []
        for r in results:
            boxes = r.boxes
            if boxes is None:
                continue
            for i in range(len(boxes)):
                xyxy = boxes.xyxy[i].tolist()
                cls_id = int(boxes.cls[i].item())
                conf = boxes.conf[i].item()
                detections.append(
                    Detection(
                        class_id=cls_id,
                        class_name=self._class_names[cls_id] if cls_id < len(self._class_names) else "unknown",
                        confidence=conf,
                        bbox=tuple(xyxy),
                    )
                )
        return InferenceResult(detections=detections, frame=frame)

    async def unload(self) -> None:
        self._model = None
        self._class_names = []
        self._task_type = "detect"

    @property
    def task_type(self) -> str:
        return self._task_type

    @property
    def class_names(self) -> list[str]:
        return self._class_names

    @property
    def config_schema(self) -> dict:
        return {
            "type": "object",
            "properties": {
                "confidence": {"type": "number", "minimum": 0.0, "maximum": 1.0, "default": 0.25},
                "iou": {"type": "number", "minimum": 0.0, "maximum": 1.0, "default": 0.45},
                "classes": {"type": "array", "items": {"type": "integer"}, "default": []},
                "device": {"type": "string", "default": "auto"},
            },
        }
