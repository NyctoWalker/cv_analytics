import numpy as np

from src.models.base import Detection
from src.trackers import BaseTracker, register_tracker
from src.trackers.kf import KalmanBox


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


class _Track:
    def __init__(self, track_id: int, box: tuple[float, float, float, float], score: float) -> None:
        self.track_id = track_id
        self.score = score
        self.kf = KalmanBox()
        self.kf.initiate(box)
        self.hit_count = 1
        self.miss_count = 0
        self.is_confirmed = False

    def predict(self) -> tuple[float, float, float, float]:
        return self.kf.predict()

    def update(self, box: tuple[float, float, float, float], score: float) -> None:
        self.kf.update(box)
        self.score = score
        self.hit_count += 1
        self.miss_count = 0

    def mark_missed(self) -> None:
        self.miss_count += 1


@register_tracker("bytetrack")
class ByteTrackTracker(BaseTracker):
    def __init__(self, config: dict | None = None) -> None:
        self._tracks: list[_Track] = []
        self._next_id = 1
        c = config or {}
        self._track_buffer = int(c.get("track_buffer", 60))
        self._min_hits = int(c.get("min_hits", 5))
        self._match_threshold = float(c.get("match_threshold", 0.25))
        self._high_threshold = float(c.get("high_threshold", 0.5))

    def reset(self) -> None:
        self._tracks.clear()
        self._next_id = 1

    def update(self, detections: list[Detection]) -> list[Detection]:
        for t in self._tracks:
            t.predict()

        high_dets: list[tuple[Detection, int]] = []
        low_dets: list[tuple[Detection, int]] = []
        for i, d in enumerate(detections):
            (high_dets if d.confidence >= self._high_threshold else low_dets).append((d, i))

        # orig_det_idx -> track_idx
        matched_dets: dict[int, int] = {}

        track_indices = [i for i, t in enumerate(self._tracks) if t.is_confirmed]
        unmatched, pairs = self._match(track_indices, high_dets)
        for track_idx, det_idx in pairs:
            t = self._tracks[track_idx]
            d, orig_idx = high_dets[det_idx]
            t.update(d.bbox, d.confidence)
            matched_dets[orig_idx] = track_idx
        for track_idx in unmatched:
            self._tracks[track_idx].mark_missed()

        unmatched_tent = [i for i, t in enumerate(self._tracks) if not t.is_confirmed]
        _, pairs = self._match(unmatched_tent, high_dets)
        for track_idx, det_idx in pairs:
            t = self._tracks[track_idx]
            d, orig_idx = high_dets[det_idx]
            t.update(d.bbox, d.confidence)
            matched_dets[orig_idx] = track_idx

        all_tracks = list(range(len(self._tracks)))
        _, pairs = self._match(all_tracks, low_dets)
        for track_idx, det_idx in pairs:
            t = self._tracks[track_idx]
            d, orig_idx = low_dets[det_idx]
            t.update(d.bbox, d.confidence)
            matched_dets[orig_idx] = track_idx

        # Remainder marks tracks unmatched in this round as missed
        matched_track_set = set(matched_dets.values())
        for i, t in enumerate(self._tracks):
            if i not in matched_track_set:
                t.miss_count += 1

        # New tracks from unmatched high detections
        for d, orig_idx in high_dets:
            if orig_idx not in matched_dets:
                self._tracks.append(_Track(self._next_id, d.bbox, d.confidence))
                matched_dets[orig_idx] = len(self._tracks) - 1
                self._next_id += 1

        # New tracks from unmatched low detections
        for d, orig_idx in low_dets:
            if orig_idx not in matched_dets:
                self._tracks.append(_Track(self._next_id, d.bbox, d.confidence))
                matched_dets[orig_idx] = len(self._tracks) - 1
                self._next_id += 1

        # Prune stale tracks
        alive = [t for t in self._tracks if t.miss_count <= self._track_buffer]
        if len(alive) != len(self._tracks):
            old_to_new: dict[int, int] = {}
            new_tracks: list[_Track] = []
            for i, t in enumerate(self._tracks):
                if t.miss_count <= self._track_buffer:
                    old_to_new[i] = len(new_tracks)
                    new_tracks.append(t)
            self._tracks = new_tracks
            # Remap matched_dets to new indices
            matched_dets = {
                di: old_to_new[ti] for di, ti in matched_dets.items() if ti in old_to_new
            }

        # Assign confirmed track IDs to detections
        for det in detections:
            det.track_id = None
        for orig_idx, track_idx in matched_dets.items():
            t = self._tracks[track_idx]
            if t.is_confirmed or t.hit_count >= self._min_hits:
                detections[orig_idx].track_id = t.track_id

        return detections

    def _match(self, track_indices: list[int], detections: list[tuple[Detection, int]]) -> tuple[list[int], list[tuple[int, int]]]:
        if not track_indices or not detections:
            return list(track_indices), []
        matched_pairs: list[tuple[int, int]] = []
        unmatched = list(track_indices)
        det_used: set[int] = set()
        for _ in range(min(len(track_indices), len(detections))):
            best_iou = 0.0
            best_pair: tuple[int, int] | None = None
            for ti in unmatched:
                for di, (d, _) in enumerate(detections):
                    if di in det_used:
                        continue
                    pred_box = self._tracks[ti].kf.get_box()
                    iou = _iou(pred_box, d.bbox)
                    if iou > best_iou:
                        best_iou = iou
                        best_pair = (ti, di)
            if best_pair is None or best_iou < self._match_threshold:
                break
            ti, di = best_pair
            matched_pairs.append((ti, di))
            unmatched.remove(ti)
            det_used.add(di)
        return unmatched, matched_pairs
