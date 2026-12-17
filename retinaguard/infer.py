"""Single-image inference used by the Streamlit app and CLI."""
import json, numpy as np, torch
from pathlib import Path
from . import data, models, uncertainty as U, gradcam, reliability as R, quality as Q, GRADES


class Predictor:
    def __init__(self, art="artifacts"):
        art = Path(art); self.dev = models.device()
        cal = json.load(open(art / "calibration.json")); self.cal = cal
        self.names = cal["backbones"]; self.size = cal["size"]; self.T = cal["T"]; self.qhat = cal["qhat"]
        self.models = [models.load(art / f"{n}.pt", self.dev)[:2] for n in self.names]
        self.qm = Q.QualityModel.load(art / "quality.pkl"); self.rel = R.Reliability.from_json(cal["R"])
        self.cf = U.OrdinalConformal(cal["alpha"]); self.cf.qhat = self.qhat; self.cf.q_by = {int(k): v for k, v in cal.get("q_by", {}).items()}; self.cf.mondrian = bool(cal.get("q_by"))

    def predict(self, rgb):
        raw = data.standardize(rgb, self.size); x = data.to_tensor(data.enhance(raw))[None].to(self.dev)
        with torch.no_grad():
            member = np.stack([U.softmax(((m(x) + m(x.flip(3))) / 2).cpu().numpy(), T) for (m, _), T in zip(self.models, self.T)])
        p, H, MI = U.ensemble_stats(member)
        sets = self.cf.sets(p); q = self.qm.score(raw)
        m0, a0 = self.models[0]; cam, _ = gradcam.gradcam(m0, models.cam_layer(m0, a0), x)
        fi, fc = gradcam.focus_features(cam, Q.fov_mask(raw).astype(np.float32))
        X = R.feature_matrix(np.array([q]), H, MI, sets, np.array([fi]), np.array([fc]))
        s = float(self.rel.score(X)[0]); w = int(sets[0, 1] - sets[0, 0] + 1)
        tri = self.rel.triage(np.array([s]), np.array([q]), np.array([w]))[0]
        return {"raw": raw, "cam": cam, "overlay": gradcam.overlay(raw, cam), "probs": p[0], "member": member[:, 0], "names": self.names,
                "grade": int(p[0].argmax()), "set": (int(sets[0, 0]), int(sets[0, 1])), "quality": q, "quality_note": self.qm.reason(raw),
                "reliability": s, "disagreement": float(MI[0]), "entropy": float(H[0]), "cam_in_fov": fi, "triage": tri}
