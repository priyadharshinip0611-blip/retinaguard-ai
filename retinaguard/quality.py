"""Fundus image-quality assessment trained WITHOUT labelled poor-quality images.

Idea: take good images, apply physically-motivated degradations (blur, under/over-exposure,
noise, field-of-view clipping), and train a logistic model on interpretable features to tell
clean from degraded. Output is a 0..1 quality score plus a human-readable reason.
"""
import cv2, numpy as np, pickle
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

FEATS = ["sharpness", "brightness", "contrast", "fov_coverage", "clip_dark", "clip_bright", "noise"]


def fov_mask(rgb):
    return cv2.erode((rgb.mean(2) > 15).astype(np.uint8), np.ones((9, 9), np.uint8)).astype(bool)


def features(rgb):
    g = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    m = fov_mask(rgb)
    if m.sum() < 100: return np.zeros(len(FEATS))
    gm = g[m].astype(np.float32)
    lap = cv2.Laplacian(g, cv2.CV_32F)
    noise = (g.astype(np.float32) - cv2.GaussianBlur(g, (0, 0), 1.5))[m].std()
    return np.array([np.log1p(lap[m].var()), gm.mean() / 255, gm.std() / 255, m.mean(),
                     (gm < 25).mean(), (gm > 235).mean(), noise / 255])


def degrade(rgb, rng):
    kind = rng.integers(0, 4)
    x = rgb.copy()
    if kind == 0: x = cv2.GaussianBlur(x, (0, 0), rng.uniform(2.0, 6.0))
    elif kind == 1: x = np.clip(x.astype(np.float32) * rng.uniform(0.2, 0.5), 0, 255).astype(np.uint8)
    elif kind == 2: x = np.clip(x.astype(np.float32) * rng.uniform(1.8, 2.8) + 20, 0, 255).astype(np.uint8)
    else: x = np.clip(x.astype(np.float32) + rng.normal(0, rng.uniform(25, 50), x.shape), 0, 255).astype(np.uint8)
    return x


class QualityModel:
    def __init__(self): self.clf = None

    def fit(self, images, seed=0):
        rng = np.random.default_rng(seed)
        X, y = [], []
        for im in images:
            X.append(features(im)); y.append(1)
            X.append(features(degrade(im, rng))); y.append(0)
        self.clf = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=1000)).fit(np.array(X), y)
        return self

    def score(self, rgb): return float(self.clf.predict_proba(features(rgb)[None])[0, 1])

    def reason(self, rgb):
        f = dict(zip(FEATS, features(rgb)))
        if f["brightness"] < 0.18: return "image is too dark"
        if f["brightness"] > 0.65 or f["clip_bright"] > 0.15: return "image is over-exposed"
        if f["noise"] > 0.07: return "image is noisy"
        if f["sharpness"] < 3.0: return "image is blurred / out of focus"
        return "acceptable"

    def save(self, p): pickle.dump(self.clf, open(p, "wb"))

    @classmethod
    def load(cls, p):
        q = cls(); q.clf = pickle.load(open(p, "rb")); return q
