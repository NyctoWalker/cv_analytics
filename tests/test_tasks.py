import numpy as np
import pytest

from src.models.base import Detection, InferenceResult
from src.tasks.base import Task
from src.tasks.detection import DetectionTask
from src.server.state import task_configs


class TestTaskABC:
    def test_task_is_abstract(self):
        with pytest.raises(TypeError):
            Task()


class TestDetectionTask:
    def make_detection(self, class_id: int, class_name: str, confidence: float):
        return Detection(
            class_id=class_id,
            class_name=class_name,
            confidence=confidence,
            bbox=(10, 20, 100, 200),
        )

    def make_result(self, frame, detections):
        return InferenceResult(detections=detections, frame=frame)

    # ---- postprocess ----

    @pytest.mark.asyncio
    async def test_postprocess_none_result(self, dummy_frame):
        task = DetectionTask()
        result = await task.postprocess(dummy_frame, None)
        assert result is None

    @pytest.mark.asyncio
    async def test_postprocess_empty_detections(self, dummy_frame):
        task = DetectionTask()
        result = await task.postprocess(dummy_frame, self.make_result(dummy_frame, []))
        assert result is not None
        assert result.detections == []

    @pytest.mark.asyncio
    async def test_postprocess_no_config_passthrough(self, dummy_frame):
        task = DetectionTask()
        dets = [
            self.make_detection(0, "person", 0.9),
            self.make_detection(1, "car", 0.8),
        ]
        result = await task.postprocess(dummy_frame, self.make_result(dummy_frame, dets))
        assert len(result.detections) == 2

    @pytest.mark.asyncio
    async def test_postprocess_disabled_class_filtered(self, dummy_frame):
        task_configs["test_model"] = {"enabled": {"0": False}, "thresholds": {}}
        task = DetectionTask(model_id="test_model")
        dets = [
            self.make_detection(0, "person", 0.9),
            self.make_detection(1, "car", 0.8),
        ]
        result = await task.postprocess(dummy_frame, self.make_result(dummy_frame, dets))
        assert len(result.detections) == 1
        assert result.detections[0].class_id == 1
        del task_configs["test_model"]

    @pytest.mark.asyncio
    async def test_postprocess_threshold_filters_low_conf(self, dummy_frame):
        task_configs["test_model"] = {"enabled": {}, "thresholds": {"0": 0.85}}
        task = DetectionTask(model_id="test_model")
        dets = [
            self.make_detection(0, "person", 0.5),
            self.make_detection(0, "person", 0.9),
            self.make_detection(1, "car", 0.8),
        ]
        result = await task.postprocess(dummy_frame, self.make_result(dummy_frame, dets))
        assert len(result.detections) == 2
        assert result.detections[0].confidence == 0.9
        assert result.detections[1].class_id == 1
        del task_configs["test_model"]

    @pytest.mark.asyncio
    async def test_postprocess_initialize_config(self, dummy_frame):
        task = DetectionTask(model_id="init_model")
        task.initialize({"enabled": {"0": False}, "thresholds": {"1": 0.9}})
        dets = [
            self.make_detection(0, "person", 0.9),
            self.make_detection(1, "car", 0.5),
        ]
        result = await task.postprocess(dummy_frame, self.make_result(dummy_frame, dets))
        assert len(result.detections) == 0
        del task_configs["init_model"]

    # ---- render ----

    def test_render_no_detections(self, dummy_frame):
        task = DetectionTask()
        result = self.make_result(dummy_frame, [])
        out = task.render(dummy_frame, result)
        assert out.shape == dummy_frame.shape
        assert np.array_equal(out, dummy_frame)

    def test_render_draws_boxes(self, dummy_frame):
        task = DetectionTask()
        dets = [self.make_detection(0, "person", 0.9)]
        result = self.make_result(dummy_frame, dets)
        out = task.render(dummy_frame, result)
        assert out.shape == dummy_frame.shape
        assert not np.array_equal(out, dummy_frame)

    def test_render_none_result(self, dummy_frame):
        task = DetectionTask()
        out = task.render(dummy_frame, None)
        assert out.shape == dummy_frame.shape
        assert np.array_equal(out, dummy_frame)

    # ---- task_type ----

    def test_task_type(self):
        assert DetectionTask.task_type == "detection"
        task = DetectionTask()
        assert task.task_type == "detection"
