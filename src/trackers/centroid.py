import numpy as np

from src.models.base import Detection
from src.trackers import BaseTracker, register_tracker


def _iou(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    x1 = max(a[0], b[0])
    y1 = max(a[1], b[1])
    x2 = min(a[2], b[2])
    y2 = min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    a_area = (a[2] - a[0]) * (a[3] - a[1])
    b_area = (b[2] - b[0]) * (b[3] - b[1])
    union = a_area + b_area - inter
    return inter / union if union > 0 else 0.0


class _CentroidTrack:
    def __init__(self, track_id: int, centroid: tuple[float, float], box: tuple[float, float, float, float], label: str) -> None:
        self.track_id = track_id
        self.centroid = centroid
        self.box = box
        self.label = label
        self.miss_count = 0
        self.hit_count = 1
        self.displacement = 0.0

    def predict(self) -> tuple[float, float]:
        return self.centroid


@register_tracker("centroid")
class CentroidTracker(BaseTracker):
    def __init__(self, config: dict | None = None) -> None:
        self._tracks: list[_CentroidTrack] = []
        self._next_id = 1
        c = config or {}
        self._max_distance = float(c.get("max_distance", 80.0))
        self._max_missed = int(c.get("max_frames_missed", 20))
        self._min_hits = int(c.get("min_hits", 5))
        self._iou_threshold = float(c.get("iou_threshold", 0.05))

    def reset(self) -> None:
        self._tracks.clear()
        self._next_id = 1

    def update(self, detections: list[Detection]) -> list[Detection]:
        for t in self._tracks:
            cx, cy = t.predict()
            t.centroid = (cx, cy)

        det_centroids: list[tuple[float, float, int]] = []
        for i, d in enumerate(detections):
            cx = (d.bbox[0] + d.bbox[2]) / 2
            cy = (d.bbox[1] + d.bbox[3]) / 2
            det_centroids.append((cx, cy, i))

        track_indices = list(range(len(self._tracks)))
        det_used: set[int] = set()
        track_matched: set[int] = set()
        # orig_det_idx -> track_idx
        matched_dets: dict[int, int] = {}

        for _ in range(min(len(self._tracks), len(det_centroids))):
            best_score = -float("inf")
            best_pair: tuple[int, int] | None = None
            for ti in track_indices:
                if ti in track_matched:
                    continue
                tc = self._tracks[ti].centroid
                tbox = self._tracks[ti].box
                for di, (dcx, dcy, orig_idx) in enumerate(det_centroids):
                    if di in det_used:
                        continue
                    d = detections[orig_idx]
                    dist = np.sqrt((tc[0] - dcx) ** 2 + (tc[1] - dcy) ** 2)
                    if dist > self._max_distance:
                        continue
                    iou = _iou(tbox, d.bbox)
                    if iou < self._iou_threshold:
                        continue
                    # Higher IoU = better match
                    score = iou - (dist / self._max_distance) * 0.5
                    if score > best_score:
                        best_score = score
                        best_pair = (ti, di)
            if best_pair is None:
                break
            ti, di = best_pair
            cx, cy, orig_idx = det_centroids[di]
            d = detections[orig_idx]
            t = self._tracks[ti]
            t.centroid = (cx, cy)
            t.box = d.bbox
            t.miss_count = 0
            t.hit_count += 1
            t.displacement = np.sqrt((tc[0] - cx) ** 2 + (tc[1] - cy) ** 2)
            track_matched.add(ti)
            det_used.add(di)
            matched_dets[orig_idx] = ti

        for i, t in enumerate(self._tracks):
            if i not in track_matched:
                t.miss_count += 1

        for di, (cx, cy, orig_idx) in enumerate(det_centroids):
            if di not in det_used:
                d = detections[orig_idx]
                self._tracks.append(_CentroidTrack(
                    self._next_id, (cx, cy), d.bbox, d.class_name
                ))
                matched_dets[orig_idx] = len(self._tracks) - 1
                self._next_id += 1

        # Prune stale tracks
        alive = [t for t in self._tracks if t.miss_count <= self._max_missed]
        if len(alive) != len(self._tracks):
            old_to_new: dict[int, int] = {}
            new_tracks: list[_CentroidTrack] = []
            for i, t in enumerate(self._tracks):
                if t.miss_count <= self._max_missed:
                    old_to_new[i] = len(new_tracks)
                    new_tracks.append(t)
            self._tracks = new_tracks
            matched_dets = {
                di: old_to_new[ti] for di, ti in matched_dets.items() if ti in old_to_new
            }

        for det in detections:
            det.track_id = None
        for orig_idx, track_idx in matched_dets.items():
            t = self._tracks[track_idx]
            if t.hit_count >= self._min_hits:
                detections[orig_idx].track_id = t.track_id

        return detections
