import json
import os
from typing import Dict, List, Optional

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS_DIR = os.path.join(ROOT, "models", "eye_state")
RESULTS_DIR = os.path.join(ROOT, "results")
FIGURES_DIR = os.path.join(ROOT, "assets", "results")

BASELINE = "EAR rule (no model)"
MODEL_FILES = {
    "CalibEyeNet": ["calibeyenet_encoder.tflite", "calibeyenet_head.tflite"],
    "MobileNetV2": ["mobilenetv2.tflite"],
    "EfficientNetB0": ["efficientnetb0.tflite"],
}
RESULT_FILES = {
    "CalibEyeNet": "calibeyenet_results.json",
    "MobileNetV2": "mobilenetv2_results.json",
    "EfficientNetB0": "efficientnetb0_results.json",
}
MODEL_ORDER = ["CalibEyeNet", "MobileNetV2", "EfficientNetB0"]
DESCRIPTIONS = {
    "CalibEyeNet": "Residual CNN trained from random weights that compares each eye with the driver's own open-eye calibration images",
    "MobileNetV2": "ImageNet pre-trained, fine-tuned",
    "EfficientNetB0": "ImageNet pre-trained, fine-tuned",
    BASELINE: "Geometric eye aspect ratio (EAR) threshold, no trained model",
}


def model_paths(name: str) -> Optional[List[str]]:
    files = MODEL_FILES.get(name)
    if not files:
        return None
    paths = [os.path.join(MODELS_DIR, f) for f in files]
    return paths if all(os.path.exists(p) for p in paths) else None


def available_models() -> Dict[str, bool]:
    out = {n: model_paths(n) is not None for n in MODEL_ORDER}
    out[BASELINE] = True
    return out


def load_results() -> Dict[str, dict]:
    res = {}
    for name, f in RESULT_FILES.items():
        p = os.path.join(RESULTS_DIR, f)
        if os.path.exists(p):
            with open(p, "r", encoding="utf-8") as fh:
                res[name] = json.load(fh)
    return res


def suggested_model() -> Optional[str]:
    p = os.path.join(RESULTS_DIR, "summary.json")
    if os.path.exists(p):
        with open(p, "r", encoding="utf-8") as fh:
            return json.load(fh).get("suggested_model")
    return None


def default_model() -> str:
    avail = available_models()
    s = suggested_model()
    if s and avail.get(s):
        return s
    for n in MODEL_ORDER:
        if avail.get(n):
            return n
    return BASELINE


def model_threshold(name: str) -> float:
    r = load_results().get(name)
    return float(r["threshold"]) if r and "threshold" in r else 0.5


def build_classifier(name: str):
    paths = model_paths(name)
    if paths is None:
        return None
    from utils.drowsiness_features import CalibEyeClassifier, TFLiteEyeClassifier
    if len(paths) == 2:
        return CalibEyeClassifier(paths[0], paths[1], threshold=model_threshold(name))
    return TFLiteEyeClassifier(paths[0], threshold=model_threshold(name))
