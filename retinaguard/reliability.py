"""Reliability meta-model + triage.

Fuses image quality, ensemble confidence, model disagreement (mutual information), conformal set width
and Grad-CAM focus into ONE calibrated probability that the grade is correct, learned on a held-out
calibration split (replaces hand-set fixed thresholds such as 0.7). Triage then routes each case:
  RETAKE  - image unsuitable          REFER - uncertain, send to clinician          ACCEPT - auto-grade
"""
import json, numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

NAMES = ["quality", "confidence", "disagreement", "set_width", "cam_in_fov", "cam_conc"]


def feature_matrix(quality, H, MI, sets, cam_in_fov, cam_conc):
    width = (sets[:, 1] - sets[:, 0] + 1).astype(float)
    return np.c_[quality, 1 - H, MI, width, cam_in_fov, cam_conc]


class Reliability:
    def __init__(self): self.clf = None; self.tau = 0.5; self.q_thr = 0.5

    def fit(self, X, correct):
        self.clf = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=2000)).fit(X, correct)
        return self

    def score(self, X): return self.clf.predict_proba(X)[:, 1]

    def tune(self, score, quality, correct, target_acc=0.90, q_thr=0.5):
        """Smallest tau such that accuracy of auto-accepted cases >= target (maximises automation)."""
        self.q_thr = q_thr; best = None
        for t in np.unique(np.r_[score, 1.0]):
            m = (score >= t) & (quality >= q_thr)
            if m.sum() >= 20 and correct[m].mean() >= target_acc: best = t; break
        self.tau = float(best if best is not None else 1.01); return self.tau

    def triage(self, score, quality, set_width):
        out = np.full(len(score), "REFER", dtype=object)
        out[(score >= self.tau) & (set_width <= 2)] = "ACCEPT"
        out[quality < self.q_thr] = "RETAKE"
        return out

    def to_json(self):
        s = self.clf.named_steps
        return {"mean": s["standardscaler"].mean_.tolist(), "scale": s["standardscaler"].scale_.tolist(),
                "coef": s["logisticregression"].coef_[0].tolist(), "b": float(s["logisticregression"].intercept_[0]),
                "tau": self.tau, "q_thr": self.q_thr}

    @classmethod
    def from_json(cls, d):
        r = cls(); r.tau, r.q_thr = d["tau"], d["q_thr"]; r._d = d
        r.score = lambda X: 1 / (1 + np.exp(-(((np.asarray(X) - d["mean"]) / d["scale"]) @ np.array(d["coef"]) + d["b"])))
        return r
