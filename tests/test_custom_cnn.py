import os
import sys
import tempfile

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
tf = pytest.importorskip("tensorflow")

from utils.drowsiness_features import CustomCNNClassifier, prepare_eye_gray, prepare_eye_input
from utils.monitor import DriverMonitor

DIM = 16


def _make_models(folder):
    L = tf.keras.layers
    tf.keras.utils.set_random_seed(0)
    inp = L.Input((96, 96, 3))
    x = L.Rescaling(1 / 255.0)(inp)
    x = L.Conv2D(4, 3, strides=4, activation="relu")(x)
    x = L.GlobalAveragePooling2D()(x)
    enc = tf.keras.Model(inp, L.Dense(DIM, activation="relu")(x))
    ex, er = L.Input((DIM,)), L.Input((DIM,))
    z = L.Concatenate()([ex, ex - er])
    z = L.Dense(8, activation="relu")(z)
    head = tf.keras.Model([ex, er], L.Dense(1, activation="sigmoid")(z))
    joint = tf.keras.Input((2 * DIM,))
    head_single = tf.keras.Model(joint, head([joint[:, :DIM], joint[:, DIM:]]))
    paths = []
    for name, m in (("enc.tflite", enc), ("head.tflite", head_single)):
        p = os.path.join(folder, name)
        with open(p, "wb") as f:
            f.write(tf.lite.TFLiteConverter.from_keras_model(m).convert())
        paths.append(p)
    return enc, head, paths


def _crop(seed):
    rng = np.random.RandomState(seed)
    return rng.randint(0, 256, (40, 60, 3)).astype("uint8")


def test_classifier_matches_keras():
    with tempfile.TemporaryDirectory() as d:
        enc, head, (pe, ph) = _make_models(d)
        clf = CustomCNNClassifier(pe, ph, threshold=0.4)
        assert not clf.reference_ready
        assert clf.predict_eyes([_crop(1), _crop(2)]) == (None, 0.0)
        refs = [prepare_eye_gray(_crop(10 + i)) for i in range(6)]
        assert clf.set_reference(refs)
        assert clf.reference_ready
        crop = _crop(3)
        p, ms = clf.predict(crop)
        e_ref = np.mean([enc.predict(np.repeat(g[None, :, :, None], 3, axis=3).astype("float32"), verbose=0)[0] for g in refs], axis=0)
        e_x = enc.predict(prepare_eye_input(crop), verbose=0)
        p_keras = float(head.predict([e_x, e_ref[None, :]], verbose=0).ravel()[0])
        assert abs(p - p_keras) < 1e-4
        assert ms >= 0.0


def test_two_input_head_matches_keras():
    L = tf.keras.layers
    for pad in (0, 5, 13):
        for _ in range(pad):
            L.Input((3,))
        with tempfile.TemporaryDirectory() as d:
            enc, head, (pe, ph) = _make_models(d)
            ex, er = L.Input((DIM,)), L.Input((DIM,))
            z = L.Concatenate()([ex, ex - er])
            z = L.Dense(8, activation="relu")(z)
            head2 = tf.keras.Model([ex, er], L.Dense(1, activation="sigmoid")(z))
            p2 = os.path.join(d, "head2.tflite")
            with open(p2, "wb") as f:
                f.write(tf.lite.TFLiteConverter.from_keras_model(head2).convert())
            clf = CustomCNNClassifier(pe, p2)
            assert not clf.head_joint
            refs = [prepare_eye_gray(_crop(20 + i)) for i in range(5)]
            assert clf.set_reference(refs)
            crop = _crop(4)
            p, _ = clf.predict(crop)
            e_ref = np.mean([enc.predict(np.repeat(g[None, :, :, None], 3, axis=3).astype("float32"), verbose=0)[0] for g in refs], axis=0)
            e_x = enc.predict(prepare_eye_input(crop), verbose=0)
            p_keras = float(head2.predict([e_x, e_ref[None, :]], verbose=0).ravel()[0])
            assert abs(p - p_keras) < 1e-4


def test_too_few_references_disables_model():
    with tempfile.TemporaryDirectory() as d:
        _, _, (pe, ph) = _make_models(d)
        clf = CustomCNNClassifier(pe, ph)
        assert not clf.set_reference([prepare_eye_gray(_crop(1))])
        assert not clf.reference_ready


class _Provider:
    def __init__(self):
        self.lm = None

    def detect(self, frame):
        return self.lm


def _landmarks():
    from utils import drowsiness_features as F
    lm = np.zeros((468, 2))
    cx, cy = 100.0, 100.0
    for idx, (ox, oy) in ((F.LEFT_EYE, (130, 100)), (F.RIGHT_EYE, (70, 100))):
        pts = [(-15, 0), (-5, -6), (5, -6), (15, 0), (5, 6), (-5, 6)]
        for k, (dx, dy) in zip(idx, pts):
            lm[k] = (ox + dx, oy + dy)
    return lm


def test_monitor_builds_reference_from_calibration_and_clears_on_recalibrate():
    with tempfile.TemporaryDirectory() as d:
        _, _, (pe, ph) = _make_models(d)
        clf = CustomCNNClassifier(pe, ph)
        prov = _Provider()
        prov.lm = _landmarks()
        mon = DriverMonitor(prov, "Custom CNN", clf, calib_seconds=1.0)
        frame = np.random.RandomState(0).randint(0, 256, (200, 200, 3)).astype("uint8")
        t = 0.0
        while mon.last_result.status != "Monitoring" and t < 5:
            mon.process(frame, t, annotate=False)
            t += 0.1
        assert clf.reference_ready
        res, _ = mon.process(frame, t, annotate=False)
        assert res.p_closed is not None
        mon.recalibrate()
        assert not clf.reference_ready
        other = DriverMonitor(prov, "EAR rule (no model)", None, calib_seconds=1.0)
        other.set_detector("Custom CNN", clf)
        assert not clf.reference_ready
