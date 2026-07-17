from typing import Optional

import cv2
import numpy as np

from src.models.base import InferenceResult
from src.server.state import task_configs
from src.tasks.base import Task
from src.tasks.detection import _nms, get_color
from src.trackers import BaseTracker, create_tracker, list_trackers


class TrackingTask(Task):
    task_type = "tracking"

    def __init__(self, model_id: str = "") -> None:
        self._model_id = model_id
        self._enabled: dict[int, bool] = {}
        self._thresholds: dict[int, float] = {}
        self._nms_iou: float = 0.0
        self._nms_conf: float = 0.0
        self._tracker: BaseTracker | None = None
        self._tracker_type: str = ""
        self._read_config()

    def _read_config(self) -> None:
        cfg = task_configs.get(self._model_id, {})
        self._enabled = {int(k): v for k, v in cfg.get("enabled", {}).items()}
        self._thresholds = {int(k): v for k, v in cfg.get("thresholds", {}).items()}
        self._nms_iou = float(cfg.get("nms_iou", 0.0))
        self._nms_conf = float(cfg.get("nms_conf", 0.0))
        tracker_type = cfg.get("tracker_type", "")
        if tracker_type and tracker_type != self._tracker_type:
            self._tracker_type = tracker_type
            tracker_cfg = cfg.get("tracker_config", {})
            self._tracker = create_tracker(tracker_type, tracker_cfg)

    def initialize(self, config: dict) -> None:
        task_configs[self._model_id] = config
        if self._tracker is not None:
            self._tracker.reset()
        self._read_config()

    async def postprocess(
        self, frame: np.ndarray, result: Optional[InferenceResult]
    ) -> Optional[InferenceResult]:
        if result is None or not result.detections:
            return result
        self._read_config()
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
        if self._tracker is not None:
            self._tracker.update(filtered)
        else:
            for i, det in enumerate(filtered):
                det.track_id = i + 1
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
            track_id = getattr(det, "track_id", None)
            if track_id is not None:
                label = f"#{track_id} {det.class_name} {det.confidence:.2f}"
            else:
                label = f"{det.class_name} {det.confidence:.2f}"
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            cv2.rectangle(out, (x1, y1 - th - 4), (x1 + tw + 4, y1), bgr, -1)
            brightness = 0.299 * rgb[0] + 0.587 * rgb[1] + 0.114 * rgb[2]
            text_color = (0, 0, 0) if brightness > 128 else (255, 255, 255)
            cv2.putText(out, label, (x1 + 2, y1 - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.5, text_color, 1, cv2.LINE_AA)
        return out
