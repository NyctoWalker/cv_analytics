from dataclasses import dataclass
from typing import Optional
import cv2
import numpy as np

ResizeMode = str  # "off" | "preset" | "ar" | "custom"

PRESETS: dict[str, tuple[int, int]] = {
    "640x640": (640, 640),
    "1280x720": (1280, 720),
    "1920x1080": (1920, 1080),
}

ASPECT_RATIOS: dict[str, tuple[int, int]] = {
    "1:1": (1, 1),
    "4:3": (4, 3),
    "3:4": (3, 4),
    "16:9": (16, 9),
    "9:16": (9, 16),
}

MIN_DIM = 160
MAX_DIM = 3840


@dataclass
class ResizeConfig:
    mode: str = "off"       # "off" | "preset" | "ar" | "custom"
    width: int = 0
    height: int = 0

    @classmethod
    def from_params(cls, mode: str = "off", rw: int = 0, rh: int = 0) -> "ResizeConfig":
        return cls(mode=mode, width=rw, height=rh)

    def apply(self, frame: np.ndarray) -> np.ndarray:
        if self.mode == "off" or (self.width <= 0 and self.height <= 0):
            return frame
        h, w = frame.shape[:2]
        if self.mode == "preset":
            dw, dh = self.width, self.height
        elif self.mode == "ar":
            target_ratio = self.width / self.height
            source_ratio = w / h
            if source_ratio > target_ratio:
                dw = int(h * target_ratio)
                dh = h
            else:
                dw = w
                dh = int(w / target_ratio)
        elif self.mode == "custom":
            dw = max(MIN_DIM, min(self.width or w, MAX_DIM))
            dh = max(MIN_DIM, min(self.height or h, MAX_DIM))
        else:
            return frame
        dw = max(MIN_DIM, min(dw, MAX_DIM))
        dh = max(MIN_DIM, min(dh, MAX_DIM))
        if dw == w and dh == h:
            return frame
        return cv2.resize(frame, (dw, dh), interpolation=cv2.INTER_AREA)
