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
        self._model_path: str = ""
        self._provider_name: str = "ultralytics"
        self._device: str = "cpu"

    async def load(self, model_path: str, device: str = "auto") -> None:
        path = Path(model_path)
        if not path.exists():
            msg = f"Model not found: {model_path}"
            raise FileNotFoundError(msg)
        import torch
        if device == "cpu":
            self._device = "cpu"
        elif device == "auto":
            self._device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self._device = device
        self._model = YOLO(str(path))
        if self._device == "cpu":
            self._model.to("cpu")
        self._class_names = list(self._model.names.values())
        self._task_type = self._model.task
        self._model_path = model_path

    async def infer(self, frame: np.ndarray) -> Optional[InferenceResult]:
        if self._model is None:
            return None
        with Timer() as _t:
            results = self._model(frame, device=self._device, verbose=False)
        detections = []
        masks = None
        keypoints = None
        for r in results:
            boxes = r.boxes
            if boxes is not None:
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
            if self._task_type == "segment" and r.masks is not None:
                masks = list(r.masks.xy)
            if self._task_type == "pose" and r.keypoints is not None:
                kp_data = r.keypoints.data
                keypoints = [
                    [(float(kp[i][0]), float(kp[i][1]), float(kp[i][2])) for i in range(kp_data.shape[1])]
                    for kp in kp_data
                ]
        return InferenceResult(detections=detections, masks=masks, keypoints=keypoints, frame=frame)

    async def unload(self) -> None:
        self._model = None
        self._class_names = []
        self._task_type = "detect"
        self._model_path = ""

    @property
    def task_type(self) -> str:
        return self._task_type

    @property
    def class_names(self) -> list[str]:
        return self._class_names

    @property
    def model_path(self) -> str:
        return self._model_path

    @property
    def provider_name(self) -> str:
        return self._provider_name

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
