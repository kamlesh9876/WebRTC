import cv2
import numpy as np
import onnxruntime as ort
import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "models", "yolov5n.onnx")
CLASS_FILE = os.path.join(BASE_DIR, "models", "coco.names")

if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(f"ONNX model not found: {MODEL_PATH}")
if not os.path.exists(CLASS_FILE):
    raise FileNotFoundError(f"Class names file not found: {CLASS_FILE}")

with open(CLASS_FILE, "r") as f:
    CLASS_NAMES = [line.strip() for line in f.readlines()]

session = ort.InferenceSession(MODEL_PATH, providers=["CPUExecutionProvider"])
input_name = session.get_inputs()[0].name
input_type = session.get_inputs()[0].type

INPUT_SIZE = 640
CONF_THRESHOLD = 0.4
NMS_THRESHOLD = 0.45

def preprocess(frame):
    img = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, (INPUT_SIZE, INPUT_SIZE))
    img = np.transpose(img, (2,0,1))
    img = np.expand_dims(img, 0).astype(np.float32) / 255.0
    if 'float16' in input_type:
        return img.astype(np.float16)
    return img

def postprocess(outputs, frame_shape):
    boxes, scores, class_ids = [], [], []
    h, w = frame_shape[:2]
    output = outputs[0].astype(np.float32)

    for det in output[0]:
        conf = det[4]
        if conf > CONF_THRESHOLD:
            class_conf = det[5:]
            class_id = int(np.argmax(class_conf))
            score = float(class_conf[class_id] * conf)
            if score > CONF_THRESHOLD:
                cx, cy, bw, bh = det[:4].astype(np.float32)
                x1 = max((cx - bw/2)/INPUT_SIZE,0)
                y1 = max((cy - bh/2)/INPUT_SIZE,0)
                x2 = min((cx + bw/2)/INPUT_SIZE,1)
                y2 = min((cy + bh/2)/INPUT_SIZE,1)
                boxes.append([x1, y1, x2, y2])
                scores.append(score)
                class_ids.append(class_id)

    return boxes, scores, class_ids

def detect(frame):
    input_tensor = preprocess(frame)
    outputs = session.run(None, {input_name: input_tensor})
    return postprocess(outputs, frame.shape)
