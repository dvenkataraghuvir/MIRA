"""
Tests for ObjectDetector.
"""
import pytest
from pathlib import Path


SAMPLE_IMAGE = Path(__file__).parent / "sample_images" / ".gitkeep"


class TestObjectDetector:
    """Smoke tests for ObjectDetector — skipped if GPU not available."""

    @pytest.fixture(scope="class")
    def yolo_config(self):
        return {
            "model": "yolo11m",
            "confidence_threshold": 0.25,
            "device": "cuda",
        }

    def test_import(self):
        from src.cv_modules.detection import ObjectDetector  # noqa: F401

    def test_detector_init_requires_gpu(self, yolo_config):
        import torch
        if not torch.cuda.is_available():
            pytest.skip("No GPU available — skipping detector init test")
        from src.cv_modules.detection import ObjectDetector
        detector = ObjectDetector(yolo_config)
        assert detector is not None

    def test_detect_returns_expected_keys(self, yolo_config, tmp_path):
        import torch
        if not torch.cuda.is_available():
            pytest.skip("No GPU available")
        from PIL import Image
        import numpy as np
        from src.cv_modules.detection import ObjectDetector

        # Create a dummy white image
        img_path = tmp_path / "test.jpg"
        Image.fromarray(np.ones((224, 224, 3), dtype="uint8") * 200).save(img_path)

        detector = ObjectDetector(yolo_config)
        result = detector.detect(str(img_path))

        assert "detections" in result
        assert "annotated_image_path" in result
        assert "model_used" in result
        assert "inference_time_ms" in result
        assert isinstance(result["detections"], list)
