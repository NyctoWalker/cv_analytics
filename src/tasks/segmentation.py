from typing import Optional

import cv2
import numpy as np

from src.models.base import InferenceResult
from src.server.state import task_configs
from src.tasks.base import Task
from src.tasks.detection import COLORS, get_color, _nms


class SegmentationTask(Task):
    task_type = "segment"

    def __init__(self, model_id: str = "") -> None:
        self._model_id = model_id
        self._enabled: dict[int, bool] = {}
        self._thresholds: dict[int, float] = {}
        self._nms_conf: float = 0.0
        self._opacity: float = 0.4
        self._read_config()

    def _read_config(self) -> None:
        cfg = task_configs.get(self._model_id, {})
        self._enabled = {int(k): v for k, v in cfg.get("enabled", {}).items()}
        self._thresholds = {int(k): v for k, v in cfg.get("thresholds", {}).items()}
        self._nms_conf = float(cfg.get("nms_conf", 0.0))
        self._opacity = float(cfg.get("opacity", 0.4))

    def initialize(self, config: dict) -> None:
        task_configs[self._model_id] = config
        self._read_config()

    async def postprocess(
        self, frame: np.ndarray, result: Optional[InferenceResult]
    ) -> Optional[InferenceResult]:
        if result is None or not result.detections:
            return result
        self._read_config()
        if not self._enabled and not self._thresholds and not self._nms_conf:
            return result
        filtered = []
        filtered_masks = []
        for i, det in enumerate(result.detections):
            if self._nms_conf > 0 and det.confidence < self._nms_conf:
                continue
            if self._enabled and det.class_id in self._enabled and not self._enabled[det.class_id]:
                continue
            threshold = self._thresholds.get(det.class_id, 0.0)
            if threshold > 0 and det.confidence < threshold:
                continue
            filtered.append(det)
            if result.masks and i < len(result.masks):
                filtered_masks.append(result.masks[i])
        return InferenceResult(
            detections=filtered,
            masks=filtered_masks if filtered_masks else None,
            frame=result.frame,
        )

    def render(self, frame: np.ndarray, result: Optional[InferenceResult]) -> np.ndarray:
        if result is None or not result.detections:
            return frame
        out = frame.copy()
        overlay = out.copy()
        for idx, det in enumerate(result.detections):
            rgb = get_color(det.class_id)
            bgr = (rgb[2], rgb[1], rgb[0])

            if result.masks and idx < len(result.masks):
                polygon = result.masks[idx].astype(np.int32)
                if len(polygon.shape) == 2:
                    polygon = polygon.reshape((-1, 1, 2))
                cv2.fillPoly(overlay, [polygon], bgr)

            x1, y1, x2, y2 = [int(v) for v in det.bbox]
            cv2.rectangle(out, (x1, y1), (x2, y2), bgr, 2)
            label = f"{det.class_name} {det.confidence:.2f}"
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            cv2.rectangle(out, (x1, y1 - th - 4), (x1 + tw + 4, y1), bgr, -1)
            brightness = 0.299 * rgb[0] + 0.587 * rgb[1] + 0.114 * rgb[2]
            text_color = (0, 0, 0) if brightness > 128 else (255, 255, 255)
            cv2.putText(out, label, (x1 + 2, y1 - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.5, text_color, 1, cv2.LINE_AA)

        cv2.addWeighted(overlay, self._opacity, out, 1 - self._opacity, 0, out)
        return out
