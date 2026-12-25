"""Preprocessing: turn any image into the tensor the exported model expects."""
import cv2
import numpy as np

PAD_VALUE = 114  # the same grey YOLO pads with during training


def to_rgb(image) -> np.ndarray:
    """Accept a PIL image or a numpy array and return an RGB uint8 array."""
    if hasattr(image, "convert"):
        image = image.convert("RGB")
    image = np.asarray(image)
    if image.ndim == 2:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
    elif image.shape[2] == 4:
        image = cv2.cvtColor(image, cv2.COLOR_RGBA2RGB)
    return image


def letterbox(image: np.ndarray, size: int):
    """Resize without distortion, then pad to a square.

    Returns the padded image, the scale used and the (left, top) padding.
    """
    h, w = image.shape[:2]
    scale = min(size / h, size / w)
    new_w, new_h = max(1, round(w * scale)), max(1, round(h * scale))
    resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    left, top = (size - new_w) // 2, (size - new_h) // 2
    canvas = np.full((size, size, 3), PAD_VALUE, dtype=np.uint8)
    canvas[top:top + new_h, left:left + new_w] = resized
    return canvas, scale, (left, top)


def preprocess(image: np.ndarray, size: int):
    """RGB image -> float32 tensor of shape (1, 3, size, size) in [0, 1]."""
    canvas, scale, pad = letterbox(image, size)
    tensor = canvas.transpose(2, 0, 1)[None].astype(np.float32) / 255.0
    return np.ascontiguousarray(tensor), scale, pad


def boxes_to_original(boxes_xywh, scale, pad, shape) -> np.ndarray:
    """Model-space (cx, cy, w, h) boxes -> (x1, y1, x2, y2) on the original image."""
    cx, cy, w, h = boxes_xywh.T
    boxes = np.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], axis=1)
    boxes[:, [0, 2]] = (boxes[:, [0, 2]] - pad[0]) / scale
    boxes[:, [1, 3]] = (boxes[:, [1, 3]] - pad[1]) / scale
    boxes[:, [0, 2]] = boxes[:, [0, 2]].clip(0, shape[1])
    boxes[:, [1, 3]] = boxes[:, [1, 3]].clip(0, shape[0])
    return boxes
