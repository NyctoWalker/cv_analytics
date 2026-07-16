from typing import Optional

import cv2
import numpy as np

from src.models.base import Detection, InferenceResult
from src.server.state import task_configs
from src.tasks.base import Task


COLORS: list[tuple[int, int, int]] = [
    (255, 0, 0), (0, 255, 0), (0, 0, 255), (255, 255, 0),
    (255, 0, 255), (0, 255, 255), (128, 0, 0), (0, 128, 0),
    (0, 0, 128), (128, 128, 0), (128, 0, 128), (0, 128, 128),
    (255, 128, 0), (255, 0, 128), (128, 255, 0), (0, 255, 128),
    (128, 0, 255), (0, 128, 255), (255, 128, 128), (128, 255, 128),
]


def get_color(class_id: int) -> tuple[int, int, int]:
    return COLORS[class_id % len(COLORS)]


def _iou(box1: tuple[float, float, float, float], box2: tuple[float, float, float, float]) -> float:
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
    area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
    union = area1 + area2 - inter
    return inter / union if union > 0 else 0.0


def _nms(detections: list[Detection], iou_threshold: float) -> list[Detection]:
    if not detections:
        return detections
    by_class: dict[int, list[Detection]] = {}
    for d in detections:
        by_class.setdefault(d.class_id, []).append(d)
    keep = []
    for cls_dets in by_class.values():
        cls_dets.sort(key=lambda d: d.confidence, reverse=True)
        while cls_dets:
            best = cls_dets.pop(0)
            keep.append(best)
            cls_dets = [d for d in cls_dets if _iou(best.bbox, d.bbox) <= iou_threshold]
    return keep


class DetectionTask(Task):
    task_type = "detection"

    def __init__(self, model_id: str = "") -> None:
        self._model_id = model_id
        self._enabled: dict[int, bool] = {}
        self._thresholds: dict[int, float] = {}
        self._nms_iou: float = 0.0
        self._nms_conf: float = 0.0
        self._read_config()

    def _read_config(self) -> None:
        cfg = task_configs.get(self._model_id, {})
        self._enabled = {int(k): v for k, v in cfg.get("enabled", {}).items()}
        self._thresholds = {int(k): v for k, v in cfg.get("thresholds", {}).items()}
        self._nms_iou = float(cfg.get("nms_iou", 0.0))
        self._nms_conf = float(cfg.get("nms_conf", 0.0))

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
        for det in result.detections:
            if self._nms_conf > 0 and det.confidence < self._nms_conf:
                continue
            if self._enabled and det.class_id in self._enabled and not self._enabled[det.class_id]:
                continue
            threshold = self._thresholds.get(det.class_id, 0.0)
            if threshold > 0 and det.confidence < threshold:
                continue
            filtered.append(det)
        if self._nms_iou > 0 and filtered:
            filtered = _nms(filtered, self._nms_iou)
        return InferenceResult(detections=filtered, frame=result.frame)

    def render(self, frame: np.ndarray, result: Optional[InferenceResult]) -> np.ndarray:
        if result is None or not result.detections:
            return frame
        out = frame.copy()
        for det in result.detections:
            x1, y1, x2, y2 = [int(v) for v in det.bbox]
            rgb = get_color(det.class_id)
            bgr = (rgb[2], rgb[1], rgb[0])
            cv2.rectangle(out, (x1, y1), (x2, y2), bgr, 2)
            label = f"{det.class_name} {det.confidence:.2f}"
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            cv2.rectangle(out, (x1, y1 - th - 4), (x1 + tw + 4, y1), bgr, -1)
            brightness = 0.299 * rgb[0] + 0.587 * rgb[1] + 0.114 * rgb[2]
            text_color = (0, 0, 0) if brightness > 128 else (255, 255, 255)
            cv2.putText(out, label, (x1 + 2, y1 - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.5, text_color, 1, cv2.LINE_AA)
        return out
