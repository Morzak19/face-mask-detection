"""Load the exported ONNX model and run face-mask detection."""
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

from .preprocess import boxes_to_original, preprocess, to_rgb

MODEL_PATH = Path(__file__).parent / "weights" / "best.onnx"
CLASS_NAMES = ["With mask", "Without mask", "Mask worn incorrectly"]
COLORS = [(34, 160, 80), (214, 48, 49), (235, 145, 20)]  # RGB


@dataclass
class Detection:
    label: str
    class_id: int
    confidence: float
    box: tuple  # x1, y1, x2, y2 in pixels of the original image


@lru_cache(maxsize=1)
def load_model() -> ort.InferenceSession:
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"{MODEL_PATH} not found. Run the notebook to export it.")
    return ort.InferenceSession(str(MODEL_PATH), providers=["CPUExecutionProvider"])


def inference(data, conf: float = 0.48, iou: float = 0.5) -> list[Detection]:
    """Detect faces in an RGB image (PIL or numpy) and classify their mask state."""
    image = to_rgb(data)
    session = load_model()
    model_input = session.get_inputs()[0]
    tensor, scale, pad = preprocess(image, model_input.shape[2])

    # Output is (1, 4 + classes, anchors): box centre/size, then one score per class.
    output = session.run(None, {model_input.name: tensor})[0][0].T
    scores = output[:, 4:].max(axis=1)
    keep = scores >= conf
    output, scores = output[keep], scores[keep]
    if len(output) == 0:
        return []
    class_ids = output[:, 4:].argmax(axis=1)
    boxes = boxes_to_original(output[:, :4], scale, pad, image.shape)

    # One face has one state, so overlapping boxes are suppressed across classes too.
    xywh = np.column_stack([boxes[:, :2], boxes[:, 2:] - boxes[:, :2]])
    order = cv2.dnn.NMSBoxes(xywh.tolist(), scores.tolist(), conf, iou)
    return [
        Detection(CLASS_NAMES[class_ids[i]], int(class_ids[i]), float(scores[i]),
                  tuple(int(round(v)) for v in boxes[i]))
        for i in np.asarray(order).flatten()
    ]


def draw(data, detections: list[Detection]) -> np.ndarray:
    """Return a copy of the RGB image with numbered, labelled boxes."""
    image = to_rgb(data).copy()
    line = max(2, round(max(image.shape[:2]) / 400))
    font = max(0.45, max(image.shape[:2]) / 1600)
    for number, det in enumerate(detections, 1):
        x1, y1, x2, y2 = det.box
        color = COLORS[det.class_id]
        text = f"{number}: {det.label} {det.confidence:.0%}"
        (tw, th), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, font, 1)
        if len(detections) > 1 and tw > 2 * (x2 - x1):  # small face in a group: number only
            text = str(number)
            (tw, th), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, font, 1)
        ty = y1 if y1 > th + base + 4 else y2 + th + base + 4
        cv2.rectangle(image, (x1, y1), (x2, y2), color, line)
        cv2.rectangle(image, (x1, ty - th - base - 4), (x1 + tw + 6, ty), color, -1)
        cv2.putText(image, text, (x1 + 3, ty - base), cv2.FONT_HERSHEY_SIMPLEX,
                    font, (255, 255, 255), 1, cv2.LINE_AA)
    return image
