"""Run: PYTHONPATH=. python -m pytest -q tests   (no dataset needed)"""
import numpy as np
from retinaguard import quality as Q, synthetic as S, uncertainty as U, reliability as R


def test_conformal_coverage_holds():
    rng = np.random.default_rng(0)
    def sim(n):
        p = rng.dirichlet(np.ones(5) * .4, n); return p, np.array([rng.choice(5, p=q) for q in p])
    pc, yc = sim(1500); pt, yt = sim(3000)
    s = U.OrdinalConformal(0.1).fit(pc, yc).sets(pt)
    assert ((s[:, 0] <= yt) & (yt <= s[:, 1])).mean() >= 0.88


def test_quality_gate_flags_dark_and_overexposed():
    rng = np.random.default_rng(1); imgs = [S.make(g, rng, 256) for g in [0, 1, 2, 3, 4] * 6]
    qm = Q.QualityModel().fit(imgs); good = imgs[0]
    import cv2
    assert qm.score(good) > 0.5
    assert qm.score((good * 0.3).astype(np.uint8)) < 0.5
    assert qm.score(np.clip(good * 2.3 + 20, 0, 255).astype(np.uint8)) < 0.5


def test_ensemble_disagreement_zero_when_members_agree():
    p = np.tile(np.array([.7, .1, .1, .05, .05]), (3, 4, 1)); _, _, mi = U.ensemble_stats(p)
    assert np.allclose(mi, 0, atol=1e-9)


def test_triage_routes_cases():
    r = R.Reliability(); r.tau, r.q_thr = 0.8, 0.5
    t = r.triage(np.array([.9, .9, .3]), np.array([.9, .2, .9]), np.array([1, 1, 3]))
    assert list(t) == ["ACCEPT", "RETAKE", "REFER"]
