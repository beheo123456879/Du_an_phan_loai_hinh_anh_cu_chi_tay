"""MediaPipe định vị tay -> cắt vùng tay -> mô hình phân loại -> làm mượt qua nhiều frame.

Hỗ trợ cả mô hình học sâu (best.pt) và mô hình cổ điển HOG + SVM/RF/KNN (model.joblib).
"""
from collections import deque
from pathlib import Path

import cv2
import joblib
import numpy as np
import torch
from PIL import Image

from src.config import CLASSES
from src.data.transforms import get_eval_transforms
from src.gradcam import GradCAM
from src.hand_detector import HandDetector
from src.models import get_gradcam_layer, load_checkpoint
from src.models.classical import hog_from_pil

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def list_models(out_dir=PROJECT_ROOT / "outputs"):
    """Liệt kê mọi mô hình đã train trong outputs/: */best.pt và */model.joblib."""
    out_dir = Path(out_dir)
    paths = sorted(out_dir.glob("*/best.pt")) + sorted(out_dir.glob("*/model.joblib"))
    return [p.relative_to(PROJECT_ROOT).as_posix() if p.is_relative_to(PROJECT_ROOT) else str(p) for p in paths]


def _softmax(z):
    z = z - z.max()
    e = np.exp(z)
    return e / e.sum()


class GesturePredictor:
    def __init__(self, ckpt_path, smooth_window=7, conf_thresh=0.6, margin=0.25):
        ckpt_path = Path(ckpt_path)
        if not ckpt_path.is_absolute() and not ckpt_path.exists():
            ckpt_path = PROJECT_ROOT / ckpt_path
        if not ckpt_path.exists():
            raise FileNotFoundError(f"Không tìm thấy mô hình: {ckpt_path}")

        self.is_classical = ckpt_path.suffix == ".joblib"
        if self.is_classical:
            self.model = joblib.load(ckpt_path)
            self.model_name = ckpt_path.parent.name  # vd: hog_svm
            self.classes = CLASSES
            self.tf = None
        else:
            self.model, ckpt = load_checkpoint(ckpt_path, "cpu")
            self.model_name = ckpt["model_name"]
            self.classes = ckpt["classes"]
            self.tf = get_eval_transforms(ckpt["img_size"])
        self.detector = HandDetector(margin=margin)
        self.buffer = deque(maxlen=smooth_window)
        self.conf_thresh = conf_thresh
        self._gradcam = None

    def _classical_probs(self, crop_rgb):
        """HOG + SVM/RF/KNN -> vector xác suất 10 lớp."""
        feat = hog_from_pil(Image.fromarray(crop_rgb))[None]
        clf_classes = self.model.classes_
        if hasattr(self.model, "predict_proba"):
            try:
                p = self.model.predict_proba(feat)[0]
            except AttributeError:  # SVC train không bật probability=True
                p = _softmax(np.ravel(self.model.decision_function(feat)))
        else:
            p = _softmax(np.ravel(self.model.decision_function(feat)))
        probs = np.zeros(len(self.classes), dtype=np.float32)
        probs[np.asarray(clf_classes, dtype=int)] = p
        return probs

    @property
    def gradcam(self):
        if self._gradcam is None:
            self._gradcam = GradCAM(self.model, get_gradcam_layer(self.model, self.model_name))
        return self._gradcam

    def process(self, frame_bgr, with_cam=False):
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        boxes = self.detector.detect(rgb)
        if not boxes:
            self.buffer.clear()
            return None
        x1, y1, x2, y2 = boxes[0]
        crop = rgb[y1:y2, x1:x2]
        if crop.size == 0:
            return None
        cam = None
        if self.is_classical:
            probs = self._classical_probs(crop)  # mô hình cổ điển không có Grad-CAM
        elif with_cam:
            x = self.tf(Image.fromarray(crop)).unsqueeze(0)
            cam, _, probs = self.gradcam(x)
        else:
            x = self.tf(Image.fromarray(crop)).unsqueeze(0)
            with torch.no_grad():
                probs = torch.softmax(self.model(x), 1)[0].numpy()

        self.buffer.append(probs)
        avg = np.mean(self.buffer, axis=0)
        idx = int(avg.argmax())
        label = self.classes[idx] if avg[idx] >= self.conf_thresh else "unknown"
        return {"box": (x1, y1, x2, y2), "label": label, "conf": float(avg[idx]),
                "probs": avg, "crop": crop, "cam": cam}


def draw_result(frame, res):
    if res is None:
        return frame
    x1, y1, x2, y2 = res["box"]
    color = (0, 200, 0) if res["label"] != "unknown" else (0, 165, 255)
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
    cv2.putText(frame, f"{res['label']} {res['conf']:.2f}", (x1, max(25, y1 - 10)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)
    return frame
