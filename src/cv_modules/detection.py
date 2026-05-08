"""
ObjectDetector — supports RF-DETR and YOLO11m.
Works on CUDA only (cluster always has a GPU).
"""
from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Any

import cv2
import torch
from PIL import Image


class ObjectDetector:
    """Loads the detection model specified in config and runs inference."""

    ANNOTATED_DIR = Path("/a/mm/data/reports/annotated")

    def __init__(self, config: dict) -> None:
        self.config = config
        self.model_name: str = config.get("model", "rf-detr-l")
        self.confidence_threshold: float = config.get("confidence_threshold", 0.35)
        self.device: str = config.get("device", "cuda")
        self.ANNOTATED_DIR.mkdir(parents=True, exist_ok=True)
        self._model: Any = None
        self._model_type: str = ""
        self._load_model()

    # ------------------------------------------------------------------
    # Model loading
    # ------------------------------------------------------------------

    def _load_model(self) -> None:
        if self.model_name.startswith("rf-detr"):
            self._load_rfdetr()
        elif self.model_name.startswith("yolo"):
            self._load_yolo()
        else:
            raise ValueError(f"Unknown detection model: {self.model_name}")

    def _load_rfdetr(self) -> None:
        from rfdetr import RFDETRLarge, RFDETRBase  # type: ignore

        print(f"[ObjectDetector] Loading RF-DETR model: {self.model_name}")
        if "large" in self.model_name or self.model_name.endswith("-l"):
            self._model = RFDETRLarge()
        else:
            self._model = RFDETRBase()
        self._model_type = "rfdetr"
        print("[ObjectDetector] RF-DETR loaded ✅")

    def _load_yolo(self) -> None:
        from ultralytics import YOLO  # type: ignore

        model_file = f"/a/mm/data/hf_cache/yolo/{self.model_name}.pt"
        if not os.path.exists(model_file):
            model_file = self.model_name  # let ultralytics auto-download
        print(f"[ObjectDetector] Loading YOLO model: {model_file}")
        self._model = YOLO(model_file)
        self._model_type = "yolo"
        print("[ObjectDetector] YOLO loaded ✅")

    # ------------------------------------------------------------------
    # Inference
    # ------------------------------------------------------------------

    def detect(self, image_path: str) -> dict:
        """
        Run object detection on a single image.

        Returns
        -------
        dict with keys:
            detections: list of {label, confidence, bbox, area}
            annotated_image_path: str
            model_used: str
            inference_time_ms: float
        """
        image_path = str(image_path)
        t0 = time.perf_counter()

        if self._model_type == "rfdetr":
            result = self._detect_rfdetr(image_path)
        else:
            result = self._detect_yolo(image_path)

        elapsed_ms = (time.perf_counter() - t0) * 1000
        annotated_path = self._save_annotated(image_path, result["raw"])

        detections = [
            {
                "label": d["label"],
                "confidence": round(float(d["confidence"]), 4),
                "bbox": d["bbox"],          # [x1, y1, x2, y2]
                "area": d["area"],
            }
            for d in result["detections"]
            if d["confidence"] >= self.confidence_threshold
        ]

        return {
            "detections": detections,
            "annotated_image_path": str(annotated_path),
            "model_used": self.model_name,
            "inference_time_ms": round(elapsed_ms, 2),
        }

    # ------------------------------------------------------------------
    # Backend-specific helpers
    # ------------------------------------------------------------------

    def _detect_rfdetr(self, image_path: str) -> dict:
        pil_img = Image.open(image_path).convert("RGB")
        predictions = self._model.predict(pil_img)  # returns Detections object
        detections = []
        for det in predictions:
            x1, y1, x2, y2 = det.xyxy[0].tolist()
            area = (x2 - x1) * (y2 - y1)
            detections.append({
                "label": det.class_names[int(det.class_id[0])],
                "confidence": float(det.confidence[0]),
                "bbox": [round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1)],
                "area": round(area, 1),
            })
        return {"detections": detections, "raw": predictions}

    def _detect_yolo(self, image_path: str) -> dict:
        results = self._model(image_path, device=self.device, verbose=False)
        detections = []
        for r in results:
            for box in r.boxes:
                x1, y1, x2, y2 = box.xyxy[0].tolist()
                area = (x2 - x1) * (y2 - y1)
                detections.append({
                    "label": r.names[int(box.cls[0])],
                    "confidence": float(box.conf[0]),
                    "bbox": [round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1)],
                    "area": round(area, 1),
                })
        return {"detections": detections, "raw": results}

    def _save_annotated(self, image_path: str, raw_result: Any) -> Path:
        stem = Path(image_path).stem
        out_path = self.ANNOTATED_DIR / f"{stem}_annotated.jpg"

        if self._model_type == "yolo":
            for r in raw_result:
                annotated = r.plot()
                cv2.imwrite(str(out_path), annotated)
        else:
            # RF-DETR: draw boxes manually with OpenCV
            img = cv2.imread(image_path)
            for det in raw_result:
                x1, y1, x2, y2 = [int(v) for v in det.xyxy[0].tolist()]
                label = det.class_names[int(det.class_id[0])]
                conf = float(det.confidence[0])
                cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.putText(
                    img, f"{label} {conf:.2f}",
                    (x1, max(y1 - 5, 0)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1,
                )
            cv2.imwrite(str(out_path), img)

        return out_path
