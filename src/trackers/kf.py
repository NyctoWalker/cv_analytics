import numpy as np


class KalmanBox:
    def __init__(self) -> None:
        self._dt = 1.0
        self._reset()

    def _reset(self) -> None:
        self._mean: np.ndarray | None = None
        self._cov: np.ndarray | None = None

    def initiate(self, box: tuple[float, float, float, float]) -> None:
        cx = (box[0] + box[2]) / 2
        cy = (box[1] + box[3]) / 2
        w = box[2] - box[0]
        h = box[3] - box[1]
        self._mean = np.array([cx, cy, w, h, 0, 0, 0, 0], dtype=np.float64)
        self._cov = np.eye(8, dtype=np.float64) * 10.0
        self._cov[4:, 4:] *= 100

    def predict(self) -> np.ndarray:
        if self._mean is None:
            return np.zeros(4)
        dt = self._dt
        F = np.eye(8, dtype=np.float64)
        F[0, 4] = dt
        F[1, 5] = dt
        F[2, 6] = dt
        F[3, 7] = dt
        Q = np.eye(8, dtype=np.float64) * 0.1
        Q[4:, 4:] *= 0.1
        self._mean = F @ self._mean
        self._cov = F @ self._cov @ F.T + Q
        return self._mean[:4]

    def update(self, box: tuple[float, float, float, float]) -> None:
        if self._mean is None:
            return
        cx = (box[0] + box[2]) / 2
        cy = (box[1] + box[3]) / 2
        w = box[2] - box[0]
        h = box[3] - box[1]
        z = np.array([cx, cy, w, h], dtype=np.float64)
        H = np.zeros((4, 8), dtype=np.float64)
        H[:4, :4] = np.eye(4)
        R = np.eye(4, dtype=np.float64) * 1.0
        y = z - H @ self._mean
        S = H @ self._cov @ H.T + R
        try:
            K = self._cov @ H.T @ np.linalg.inv(S)
        except np.linalg.LinAlgError:
            return
        self._mean = self._mean + K @ y
        self._cov = (np.eye(8) - K @ H) @ self._cov

    @property
    def state(self) -> np.ndarray:
        return self._mean[:4] if self._mean is not None else np.zeros(4)

    def get_box(self) -> tuple[float, float, float, float]:
        s = self.state
        cx, cy, w, h = s[0], s[1], s[2], s[3]
        return (cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2)
