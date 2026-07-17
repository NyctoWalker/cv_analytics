from typing import Optional

import cv2
import numpy as np

from src.models.base import InferenceResult
from src.server.state import task_configs
from src.tasks.base import Task


SKELETON = [
    (0, 1), (0, 2), (1, 3), (2, 4),
    (5, 6), (5, 7), (7, 9), (6, 8), (8, 10),
    (5, 11), (6, 12),
    (11, 12), (11, 13), (13, 15), (12, 14), (14, 16),
]

KEYPOINT_NAMES = [
    "nose", "L_eye", "R_eye", "L_ear", "R_ear",
    "L_shoulder", "R_shoulder", "L_elbow", "R_elbow",
    "L_wrist", "R_wrist", "L_hip", "R_hip",
    "L_knee", "R_knee", "L_ankle", "R_ankle",
]

COLORS: list[tuple[int, int, int]] = [
    (255, 0, 0), (0, 255, 0), (0, 0, 255), (255, 255, 0),
    (255, 0, 255), (0, 255, 255), (128, 0, 0), (0, 128, 0),
    (0, 0, 128), (128, 128, 0), (128, 0, 128), (0, 128, 128),
    (255, 128, 0), (255, 0, 128), (128, 255, 0), (0, 255, 128),
    (128, 0, 255), (0, 128, 255), (255, 128, 128), (128, 255, 128),
]


def get_color(class_id: int) -> tuple[int, int, int]:
    return COLORS[class_id % len(COLORS)]


class PoseTask(Task):
    task_type = "pose"

    def __init__(self, model_id: str = "") -> None:
        self._model_id = model_id
        self._keypoint_conf: float = 0.0
        self._show_skeleton: bool = True
        self._read_config()

    def _read_config(self) -> None:
        cfg = task_configs.get(self._model_id, {})
        self._keypoint_conf = float(cfg.get("keypoint_conf", 0.0))
        self._show_skeleton = bool(cfg.get("show_skeleton", True))

    def initialize(self, config: dict) -> None:
        task_configs[self._model_id] = config
        self._read_config()

    async def postprocess(
        self, frame: np.ndarray, result: Optional[InferenceResult]
    ) -> Optional[InferenceResult]:
        self._read_config()
        return result

    def render(self, frame: np.ndarray, result: Optional[InferenceResult]) -> np.ndarray:
        if result is None:
            return frame
        out = frame.copy()

        keypoints_list = result.keypoints or []
        detections = result.detections or []
        num_detections = max(len(keypoints_list), len(detections))

        for i in range(num_detections):
            rgb = get_color(i)
            bgr = (rgb[2], rgb[1], rgb[0])

            if i < len(detections):
                det = detections[i]
                x1, y1, x2, y2 = [int(v) for v in det.bbox]
                cv2.rectangle(out, (x1, y1), (x2, y2), bgr, 2)
                label = f"person {det.confidence:.2f}"
                (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
                cv2.rectangle(out, (x1, y1 - th - 4), (x1 + tw + 4, y1), bgr, -1)
                brightness = 0.299 * rgb[0] + 0.587 * rgb[1] + 0.114 * rgb[2]
                text_color = (0, 0, 0) if brightness > 128 else (255, 255, 255)
                cv2.putText(out, label, (x1 + 2, y1 - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.5, text_color, 1, cv2.LINE_AA)

            if i < len(keypoints_list):
                kps = keypoints_list[i]
                for idx, (x, y, conf) in enumerate(kps):
                    pt = (int(x), int(y))
                    if conf > self._keypoint_conf:
                        color = (0, 255, 0)
                    else:
                        color = (0, 0, 255)
                    cv2.circle(out, pt, 3, color, -1, cv2.LINE_AA)

                if self._show_skeleton:
                    for a, b in SKELETON:
                        if a >= len(kps) or b >= len(kps):
                            continue
                        x1, y1, c1 = kps[a]
                        x2, y2, c2 = kps[b]
                        if c1 > self._keypoint_conf and c2 > self._keypoint_conf:
                            cv2.line(
                                out,
                                (int(x1), int(y1)),
                                (int(x2), int(y2)),
                                (0, 255, 0),
                                2,
                                cv2.LINE_AA,
                            )

        return out
