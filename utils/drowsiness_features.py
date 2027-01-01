from __future__ import annotations
import re
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Optional
import numpy as np
import cv2


LEFT_EYE  = [362, 385, 387, 263, 373, 380]
RIGHT_EYE = [33, 160, 158, 133, 153, 144]
MOUTH_H   = (78, 308)
MOUTH_V   = ((82, 87), (13, 14), (312, 317))
POSE_IDX  = dict(nose=1, chin=152, r_eye=33, l_eye=263, r_mouth=61, l_mouth=291)


_MODEL_3D = np.array([
    (0.0, 0.0, 0.0),
    (0.0, 63.6, 12.5),
    (-43.3, -32.7, 26.0),
    (43.3, -32.7, 26.0),
    (-28.9, 28.9, 24.1),
    (28.9, 28.9, 24.1),
], dtype=np.float64)


def landmarks_to_px(face_landmarks, w: int, h: int) -> np.ndarray:
    lms = getattr(face_landmarks, "landmark", face_landmarks)
    return np.array([(l.x * w, l.y * h) for l in lms], dtype=np.float64)


def _d(a, b): return float(np.linalg.norm(a - b))


def eye_aspect_ratio(pts6: np.ndarray) -> float:
    c = _d(pts6[0], pts6[3])
    return 0.0 if c == 0 else (_d(pts6[1], pts6[5]) + _d(pts6[2], pts6[4])) / (2.0 * c)


def mean_ear(lm_px: np.ndarray) -> float:
    return 0.5 * (eye_aspect_ratio(lm_px[LEFT_EYE]) + eye_aspect_ratio(lm_px[RIGHT_EYE]))


def mouth_aspect_ratio(lm_px: np.ndarray) -> float:
    h = _d(lm_px[MOUTH_H[0]], lm_px[MOUTH_H[1]])
    return 0.0 if h == 0 else sum(_d(lm_px[a], lm_px[b]) for a, b in MOUTH_V) / (3.0 * h)


def estimate_head_pose(lm_px: np.ndarray, w: int, h: int):
    img = np.array([lm_px[POSE_IDX[k]] for k in ("nose", "chin", "r_eye", "l_eye", "r_mouth", "l_mouth")], dtype=np.float64)
    f = float(max(w, h))
    cam = np.array([[f, 0, w / 2], [0, f, h / 2], [0, 0, 1]], dtype=np.float64)
    ok, rvec, _ = cv2.solvePnP(_MODEL_3D, img, cam, np.zeros(4), flags=cv2.SOLVEPNP_ITERATIVE)
    if not ok: return 0.0, 0.0, 0.0
    R, _ = cv2.Rodrigues(rvec)
    sy = np.hypot(R[0, 0], R[1, 0])
    pitch = np.degrees(np.arctan2(R[2, 1], R[2, 2])); yaw = np.degrees(np.arctan2(-R[2, 0], sy)); roll = np.degrees(np.arctan2(R[1, 0], R[0, 0]))
    wrap = lambda a: float((a + 180.0) % 360.0 - 180.0)
    return wrap(pitch), wrap(yaw), wrap(roll)


def crop_eye(frame_bgr: np.ndarray, eye_pts6: np.ndarray, pad: float = 0.45) -> Optional[np.ndarray]:
    x0, y0 = eye_pts6.min(0); x1, y1 = eye_pts6.max(0)
    w, h = x1 - x0, y1 - y0
    x0, x1, y0, y1 = int(x0 - pad * w), int(x1 + pad * w), int(y0 - pad * w), int(y1 + pad * w)
    H, W = frame_bgr.shape[:2]
    x0, y0, x1, y1 = max(0, x0), max(0, y0), min(W, x1), min(H, y1)
    if x1 - x0 < 8 or y1 - y0 < 8: return None
    return frame_bgr[y0:y1, x0:x1]


def prepare_eye_gray(crop_bgr: np.ndarray, size: int = 96) -> np.ndarray:
    g = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)
    return cv2.resize(g, (size, size), interpolation=cv2.INTER_AREA)


def gray_to_input(g: np.ndarray) -> np.ndarray:
    return np.repeat(g[None, :, :, None], 3, axis=3).astype(np.float32)


def prepare_eye_input(crop_bgr: np.ndarray, size: int = 96) -> np.ndarray:
    return gray_to_input(prepare_eye_gray(crop_bgr, size))


def _load_interpreter_class():
    for mod, attr in (("ai_edge_litert.interpreter", "Interpreter"), ("tflite_runtime.interpreter", "Interpreter")):
        try:
            return getattr(__import__(mod, fromlist=[attr]), attr)
        except Exception:
            continue
    import tensorflow as tf
    return tf.lite.Interpreter


class TFLiteEyeClassifier:
    def __init__(self, tflite_path: str, threshold: float = 0.5, size: int = 96, threads: int = 2):
        Interpreter = _load_interpreter_class()
        self.it = Interpreter(model_path=tflite_path, num_threads=threads); self.it.allocate_tensors()
        self.i = self.it.get_input_details()[0]["index"]; self.o = self.it.get_output_details()[0]["index"]
        self.threshold, self.size = threshold, size

    def predict(self, crop_bgr: np.ndarray):
        t0 = time.perf_counter()
        self.it.set_tensor(self.i, prepare_eye_input(crop_bgr, self.size)); self.it.invoke()
        p = float(self.it.get_tensor(self.o).ravel()[0])
        return p, (time.perf_counter() - t0) * 1000.0

    def predict_eyes(self, crops):
        res = [self.predict(c) for c in crops if c is not None]
        if not res: return None, 0.0
        return float(np.mean([p for p, _ in res])), float(sum(t for _, t in res))


def _input_order(detail) -> int:
    m = re.search(r"keras_tensor(?:_(\d+))?(?::\d+)?$", detail["name"])
    if not m:
        raise ValueError(f"cannot tell the input order of the head model from the input name {detail['name']!r}; export it again with tools/export_custom_cnn_tflite.py")
    return int(m.group(1)) if m.group(1) else 0


class CustomCNNClassifier:
    needs_reference = True
    MIN_REFERENCES = 3

    def __init__(self, encoder_path: str, head_path: str, threshold: float = 0.5, size: int = 96, threads: int = 2):
        Interpreter = _load_interpreter_class()
        self.enc = Interpreter(model_path=encoder_path, num_threads=threads)
        self.enc.allocate_tensors()
        self.head = Interpreter(model_path=head_path, num_threads=threads)
        self.head.allocate_tensors()
        self.enc_in = self.enc.get_input_details()[0]["index"]
        enc_out = self.enc.get_output_details()[0]
        self.enc_out = enc_out["index"]
        self.dim = int(enc_out["shape"][-1])
        head_in = self.head.get_input_details()
        self.head_joint = len(head_in) == 1
        if self.head_joint:
            if int(head_in[0]["shape"][-1]) != 2 * self.dim:
                raise ValueError(f"head model must have one input of length {2 * self.dim} or two inputs of length {self.dim}")
            self.head_in = [head_in[0]["index"]]
        elif len(head_in) == 2 and all(int(d["shape"][-1]) == self.dim for d in head_in):
            self.head_in = [d["index"] for d in sorted(head_in, key=_input_order)]
        else:
            raise ValueError(f"head model must have one input of length {2 * self.dim} or two inputs of length {self.dim}")
        self.head_out = self.head.get_output_details()[0]["index"]
        self.threshold, self.size = threshold, size
        self.reference: Optional[np.ndarray] = None

    @property
    def reference_ready(self) -> bool:
        return self.reference is not None

    def _embed(self, x: np.ndarray) -> np.ndarray:
        self.enc.set_tensor(self.enc_in, x)
        self.enc.invoke()
        return self.enc.get_tensor(self.enc_out).reshape(-1).astype(np.float32).copy()

    def set_reference(self, gray_crops) -> bool:
        embs = [self._embed(gray_to_input(g)) for g in gray_crops if g is not None]
        if len(embs) < self.MIN_REFERENCES:
            self.reference = None
            return False
        self.reference = np.mean(embs, axis=0).astype(np.float32)
        return True

    def predict(self, crop_bgr: np.ndarray):
        t0 = time.perf_counter()
        e = self._embed(prepare_eye_input(crop_bgr, self.size))
        if self.head_joint:
            self.head.set_tensor(self.head_in[0], np.concatenate([e, self.reference])[None, :].astype(np.float32))
        else:
            self.head.set_tensor(self.head_in[0], e[None, :].astype(np.float32))
            self.head.set_tensor(self.head_in[1], self.reference[None, :].astype(np.float32))
        self.head.invoke()
        p = float(self.head.get_tensor(self.head_out).ravel()[0])
        return p, (time.perf_counter() - t0) * 1000.0

    def predict_eyes(self, crops):
        if self.reference is None:
            return None, 0.0
        res = [self.predict(c) for c in crops if c is not None]
        if not res: return None, 0.0
        return float(np.mean([p for p, _ in res])), float(sum(t for _, t in res))


class PerclosTracker:
    def __init__(self, window_s: float = 30.0, max_gap_s: float = 1.0, blink_s: float = 0.4, reopen_s: float = 0.2):
        self.window_s, self.max_gap_s, self.blink_s, self.reopen_s = window_s, max_gap_s, blink_s, reopen_s
        self.buf = deque()
        self.closed_since: Optional[float] = None
        self._last_closed_t: Optional[float] = None
        self._last_t: Optional[float] = None

    def update(self, closed: bool, t: Optional[float] = None) -> float:
        t = time.time() if t is None else t
        if self._last_t is not None and t - self._last_t > self.max_gap_s:
            self.closed_since = self._last_closed_t = None
        self._last_t = t
        if closed:
            if self.closed_since is None: self.closed_since = t
            self._last_closed_t = t
        elif self.closed_since is not None and self._last_closed_t is not None and t - self._last_closed_t < self.reopen_s:
            closed = True
        else:
            self.closed_since = self._last_closed_t = None
        counted = bool(closed) and self.closed_since is not None and (self._last_closed_t - self.closed_since) >= self.blink_s
        self.buf.append((t, counted))
        while self.buf and t - self.buf[0][0] > self.window_s: self.buf.popleft()
        return self.perclos

    @property
    def perclos(self) -> float:
        if len(self.buf) < 2: return 0.0
        tot = closed = 0.0
        for (t0, c), (t1, _) in zip(self.buf, list(self.buf)[1:]):
            dt = min(t1 - t0, self.max_gap_s); tot += dt; closed += dt if c else 0.0
        return closed / max(tot, 0.5 * self.window_s) if tot > 0 else 0.0

    def closure_duration(self, t: Optional[float] = None) -> float:
        t = time.time() if t is None else t
        return 0.0 if self.closed_since is None else t - self.closed_since


class HoldTrigger:
    def __init__(self, min_s: float, memory_s: float = 300.0, grace_s: float = 0.0, min_fraction: float = 1.0):
        self.min_s, self.memory_s, self.grace_s, self.min_fraction = min_s, memory_s, grace_s, min_fraction
        self.t_on, self.fired, self.events = None, False, deque()
        self._last_active, self._win = None, deque()

    def update(self, active: bool, t: Optional[float] = None) -> bool:
        t = time.time() if t is None else t
        while self.events and t - self.events[0] > self.memory_s: self.events.popleft()
        if active:
            self._last_active = t
        bridged = (not active and self.grace_s > 0 and self.t_on is not None
                   and self._last_active is not None and t - self._last_active <= self.grace_s)
        if not active and not bridged:
            self.t_on, self.fired, self._last_active = None, False, None
            self._win.clear()
            return False
        self.t_on = t if self.t_on is None else self.t_on
        self._win.append((t, bool(active)))
        while len(self._win) > 2 and t - self._win[1][0] >= self.min_s: self._win.popleft()
        if not self.fired and self.sustained(t):
            self.fired = True; self.events.append(t); return True
        return False

    def _fraction(self) -> float:
        w = list(self._win)
        if len(w) < 2: return 1.0
        total = on = 0.0
        for (t0, a), (t1, _) in zip(w, w[1:]):
            d = min(t1 - t0, 1.0); total += d; on += d if a else 0.0
        return on / total if total > 0 else 1.0

    def sustained(self, t: Optional[float] = None) -> bool:
        t = time.time() if t is None else t
        return self.t_on is not None and (t - self.t_on) >= self.min_s and self._fraction() >= self.min_fraction

    def recent_weight(self, t: Optional[float] = None, decay_s: float = 45.0, weight: float = 0.6) -> float:
        t = time.time() if t is None else t
        return sum(max(0.0, weight * (1.0 - (t - e) / decay_s)) for e in self.events if t >= e)

    @property
    def count(self) -> int: return len(self.events)
    @property
    def holding(self) -> bool: return self.t_on is not None


@dataclass
class Thresholds:
    ear_closed: float = 0.20
    cnn_closed: float = 0.50
    mar_yawn: float = 0.60
    pitch_nod: float = 15.0
    yawn_hold_s: float = 1.2
    nod_hold_s: float = 1.0
    perclos_alert: float = 0.20
    microsleep_s: float = 1.5
    blink_s: float = 0.4
    warn_score: float = 30.0
    danger_score: float = 60.0
    pitch_neutral: float = 0.0
    cue_decay_s: float = 45.0
    cue_event_weight: float = 0.6


def calibrate(ear_open_samples, mar_closed_samples, pitch_samples, base: Thresholds = Thresholds()) -> Thresholds:
    t = Thresholds(**vars(base))
    t.ear_closed = float(np.clip(0.70 * np.median(ear_open_samples), 0.12, 0.25))
    t.mar_yawn = float(max(0.45, np.median(mar_closed_samples) + 0.35))
    t.pitch_neutral = float(np.median(pitch_samples))
    return t


@dataclass
class DrowsinessState:
    score: float = 0.0
    level: str = "Alert"
    perclos: float = 0.0
    closure_s: float = 0.0
    yawns: int = 0
    nods: int = 0
    reasons: list = field(default_factory=list)


class DrowsinessFusion:
    def __init__(self, th: Thresholds = Thresholds(), window_s: float = 30.0):
        self.th, self.perclos = th, PerclosTracker(window_s, blink_s=th.blink_s)
        self.yawn = HoldTrigger(th.yawn_hold_s, grace_s=0.5, min_fraction=0.7)
        self.nod = HoldTrigger(th.nod_hold_s)

    def set_thresholds(self, th: Thresholds):
        self.th = th; self.yawn.min_s = th.yawn_hold_s; self.nod.min_s = th.nod_hold_s; self.perclos.blink_s = th.blink_s

    def lost_face(self):
        self.perclos.closed_since = None; self.yawn.t_on = self.nod.t_on = None
        self.yawn.fired = self.nod.fired = False; self.yawn._win.clear(); self.nod._win.clear()

    def update(self, eye_closed: bool, mar: float, pitch: float, t: Optional[float] = None) -> DrowsinessState:
        t = time.time() if t is None else t; th = self.th
        perclos = self.perclos.update(eye_closed, t); closure = self.perclos.closure_duration(t)
        self.yawn.update(mar > th.mar_yawn, t); self.nod.update((pitch - th.pitch_neutral) > th.pitch_nod, t)
        eye = min(1.0, max(perclos / th.perclos_alert, closure / th.microsleep_s))
        yaw = 1.0 if self.yawn.sustained(t) else min(1.0, self.yawn.recent_weight(t, th.cue_decay_s, th.cue_event_weight))
        head = 1.0 if self.nod.sustained(t) else min(1.0, self.nod.recent_weight(t, th.cue_decay_s, th.cue_event_weight))
        score = 100.0 * (0.50 * eye + 0.25 * yaw + 0.25 * head)
        reasons = [r for r, on in (("eye closure (PERCLOS)", eye >= 0.6), ("yawning", yaw >= 0.5), ("head nodding", head >= 0.5)) if on]
        level = "Danger" if (score >= th.danger_score or closure >= th.microsleep_s) else "Warning" if score >= th.warn_score else "Alert"
        if closure >= th.microsleep_s: reasons.append("microsleep")
        return DrowsinessState(score, level, perclos, closure, self.yawn.count, self.nod.count, reasons)


SENSITIVITY = {

    "Low (fewer alerts)":     dict(perclos_alert=0.30, microsleep_s=1.0, warn_score=40.0, danger_score=70.0),
    "Normal":                 dict(perclos_alert=0.20, microsleep_s=0.6, warn_score=30.0, danger_score=60.0),
    "High (earlier alerts)":  dict(perclos_alert=0.15, microsleep_s=0.4, warn_score=25.0, danger_score=50.0),
}


def with_sensitivity(th: Thresholds, name: str) -> Thresholds:
    t = Thresholds(**vars(th))
    for k, v in SENSITIVITY.get(name, SENSITIVITY["Normal"]).items(): setattr(t, k, v)
    return t
