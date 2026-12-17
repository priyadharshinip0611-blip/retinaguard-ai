"""Synthetic fundus generator (SMOKE TEST ONLY - not clinical data). Lets the whole pipeline run end-to-end
before real APTOS/IDRiD data are downloaded. 'domain' shifts colour/vessel style to mimic a second camera."""
import argparse, cv2, numpy as np, pandas as pd
from pathlib import Path


def make(grade, rng, size=320, domain=0):
    base = np.array([[(190, 90, 45), (150, 100, 70)][domain]], np.float32)[0] * rng.uniform(0.85, 1.15, 3)
    img = np.zeros((size, size, 3), np.float32); c = size // 2; r = int(size * 0.46)
    yy, xx = np.mgrid[:size, :size]; d = np.hypot(yy - c, xx - c) / r
    img[:] = base[None, None] * (1.15 - 0.5 * d[..., None])
    cv2.circle(img, (int(c + r * 0.45), c), int(r * 0.09), (240, 220, 160), -1)            # optic disc
    for _ in range(14 if domain == 0 else 8):                                               # vessels
        a = rng.uniform(0, 2 * np.pi); p = [(int(c + r * 0.45), c)]; ang = a
        for _ in range(30):
            ang += rng.normal(0, 0.18); p.append((int(p[-1][0] + 5 * np.cos(ang)), int(p[-1][1] + 5 * np.sin(ang))))
        cv2.polylines(img, [np.array(p)], False, (110, 30, 25), 2 if domain == 0 else 1)
    n_red = [0, 6, 18, 40, 55][grade]; n_ex = [0, 0, 6, 16, 22][grade]
    for _ in range(n_red):                                                                  # microaneurysms / haemorrhages
        a, rr = rng.uniform(0, 2 * np.pi), rng.uniform(0, 0.8) * r
        cv2.circle(img, (int(c + rr * np.cos(a)), int(c + rr * np.sin(a))), int(rng.integers(2, 4 + grade)), (120, 15, 15), -1)
    for _ in range(n_ex):                                                                   # exudates
        a, rr = rng.uniform(0, 2 * np.pi), rng.uniform(0, 0.8) * r
        cv2.circle(img, (int(c + rr * np.cos(a)), int(c + rr * np.sin(a))), int(rng.integers(2, 5)), (235, 215, 90), -1)
    if grade == 4:
        for _ in range(6):                                                                  # neovascular tufts
            cv2.ellipse(img, (int(c + rng.normal(0, r / 3)), int(c + rng.normal(0, r / 3))), (14, 5), rng.uniform(0, 180), 0, 360, (150, 20, 20), 1)
    img *= (d < 1)[..., None]
    img = np.clip(img + rng.normal(0, 4, img.shape), 0, 255).astype(np.uint8)
    return cv2.GaussianBlur(img, (0, 0), 1.0)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); ap.add_argument("--n", type=int, default=600)
    ap.add_argument("--domain", type=int, default=0); ap.add_argument("--seed", type=int, default=0); a = ap.parse_args()
    out = Path(a.out); (out / "images").mkdir(parents=True, exist_ok=True); rng = np.random.default_rng(a.seed)
    probs = np.array([.4, .15, .25, .1, .1]); rows = []
    for i in range(a.n):
        g = int(rng.choice(5, p=probs)); name = f"syn{a.domain}_{i:05d}"
        cv2.imwrite(str(out / "images" / (name + ".png")), cv2.cvtColor(make(g, rng, domain=a.domain), cv2.COLOR_RGB2BGR))
        rows.append((name, g))
    pd.DataFrame(rows, columns=["id_code", "diagnosis"]).to_csv(out / "labels.csv", index=False)
    print("wrote", a.n, "synthetic images to", out)


if __name__ == "__main__": main()
