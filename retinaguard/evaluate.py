"""Calibrate (temperature, conformal, reliability meta-model, triage threshold) and evaluate internal + external."""
import argparse, json, numpy as np, pandas as pd
from pathlib import Path
from sklearn.metrics import cohen_kappa_score, f1_score, roc_auc_score, confusion_matrix
from torch.utils.data import DataLoader
from . import data, models, uncertainty as U, gradcam, reliability as R, quality as Q


def collect(df, mods, arch0, size):
    """Run every backbone + Grad-CAM focus over a dataframe. Returns dict of arrays."""
    dev = models.device(); df = df.reset_index(drop=True)
    logits = np.stack([U.logits_of(m, DataLoader(data.FundusDS(df, size), batch_size=32, num_workers=2), dev) for m, _ in mods])
    raws = [data.load_fundus(p, size) for p in df.path]
    m0, a0 = mods[0]; layer = models.cam_layer(m0, a0); cam_f = []
    for r in raws:
        x = data.to_tensor(data.enhance(r))[None].to(dev)
        cam, _ = gradcam.gradcam(m0, layer, x); cam_f.append(gradcam.focus_features(cam, Q.fov_mask(r).astype(np.float32)))
    return {"logits": logits, "raws": raws, "cam": np.array(cam_f), "y": df.label.values}


def metrics(probs, y, sets, tri, score, quality):
    pred = probs.argmax(1); err = (pred != y)
    ref_t, ref_p = y >= 2, pred >= 2
    acc_m = tri == "ACCEPT"
    d = {"n": int(len(y)), "accuracy": float((pred == y).mean()), "within_1": float((abs(pred - y) <= 1).mean()),
         "macro_f1": float(f1_score(y, pred, average="macro")), "qwk": float(cohen_kappa_score(y, pred, weights="quadratic")),
         "referable_sens": float((ref_p & ref_t).sum() / max(1, ref_t.sum())), "referable_spec": float((~ref_p & ~ref_t).sum() / max(1, (~ref_t).sum())),
         "ece": U.ece(probs, y),
         "conformal_coverage": float(((sets[:, 0] <= y) & (y <= sets[:, 1])).mean()), "conformal_mean_width": float((sets[:, 1] - sets[:, 0] + 1).mean()),
         "conformal_coverage_by_grade": {str(k): float(((sets[y == k, 0] <= k) & (k <= sets[y == k, 1])).mean()) for k in range(5) if (y == k).any()},
         "pct_accept": float(acc_m.mean()), "pct_refer": float((tri == "REFER").mean()), "pct_retake": float((tri == "RETAKE").mean()),
         "accuracy_on_accepted": float((pred[acc_m] == y[acc_m]).mean()) if acc_m.any() else None,
         "within1_on_accepted": float((abs(pred[acc_m] - y[acc_m]) <= 1).mean()) if acc_m.any() else None,
         "mean_quality": float(quality.mean())}
    if 0 < err.sum() < len(err):
        d["error_detection_auroc"] = float(roc_auc_score(err, -score)); d["baseline_maxprob_auroc"] = float(roc_auc_score(err, -probs.max(1)))
    return d


def make_corrupted(test_df, out, size):
    """Degraded copies of the held-out APTOS test photos (blur / dark / bright / noise): labels unchanged, quality worse."""
    import cv2; out.mkdir(exist_ok=True, parents=True); rng = np.random.default_rng(123); rows = []
    for i, (p, y) in enumerate(zip(test_df.path, test_df.label)):
        f = out / f"c{i:04d}.png"
        if not f.exists(): cv2.imwrite(str(f), cv2.cvtColor(Q.degrade(data.load_fundus(p, size), rng), cv2.COLOR_RGB2BGR))
        rows.append((str(f), int(y)))
    return pd.DataFrame(rows, columns=["path", "label"])


def bootstrap(s, B=1000):
    rng = np.random.default_rng(0); y = s["y"]; pred = s["p"].argmax(1); n = len(y); acc, qwk = [], []
    for _ in range(B):
        i = rng.integers(0, n, n); acc.append((pred[i] == y[i]).mean()); qwk.append(cohen_kappa_score(y[i], pred[i], weights="quadratic"))
    return {"accuracy": [float(np.percentile(acc, 2.5)), float(np.percentile(acc, 97.5))], "qwk": [float(np.percentile(qwk, 2.5)), float(np.percentile(qwk, 97.5))]}


def ablation(S, rel_full, a):
    """Refit the reliability model on cal with one signal removed; report AURC (lower = better) on every eval set."""
    out = {}; c = S["cal"]; okc = (c["p"].argmax(1) == c["y"]).astype(int)
    variants = {"full": list(range(6))}
    for j, nme in enumerate(R.NAMES): variants["minus_" + nme] = [i for i in range(6) if i != j]
    variants["maxprob_only"] = [1]; variants["quality_only"] = [0]
    for vn, cols in variants.items():
        r = R.Reliability().fit(c["X"][:, cols], okc); out[vn] = {}
        for k, s in S.items():
            if k == "cal": continue
            ok = s["p"].argmax(1) == s["y"]; out[vn][k] = risk_coverage(r.score(s["X"][:, cols]), ok)[2]
    return out


def risk_coverage(conf, correct):
    o = np.argsort(-conf, kind="stable"); c = correct[o].astype(float); n = np.arange(1, len(c) + 1)
    risk = 1 - np.cumsum(c) / n
    return n / len(c), risk, float(risk.mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--artifacts", default="artifacts"); ap.add_argument("--ext", nargs=3, action="append", metavar=("NAME", "CSV", "DIR"), default=[])
    ap.add_argument("--alpha", type=float, default=0.1); ap.add_argument("--target-acc", type=float, default=0.90)
    ap.add_argument("--q-thr", type=float, default=0.5); ap.add_argument("--global-conformal", action="store_true"); a = ap.parse_args()
    art = Path(a.artifacts); df = pd.read_csv(art / "split.csv"); dev = models.device()
    ckpts = sorted(art.glob("*.pt"))
    loaded = [models.load(p, dev) for p in ckpts]
    mods = [(m, ar) for m, ar, _ in loaded]; names = [p.stem for p in ckpts]
    size = loaded[0][2].get("size", 256); print("backbones:", names)
    tr = df[df.split == "train"].sample(min(250, (df.split == "train").sum()), random_state=0)
    qm = Q.QualityModel().fit([data.load_fundus(p, size) for p in tr.path]); qm.save(art / "quality.pkl")
    S = {"cal": collect(df[df.split == "cal"], mods, names[0], size), "test": collect(df[df.split == "test"], mods, names[0], size)}
    for nm, csv, d in a.ext: S["ext_" + nm] = collect(data.load_table(csv, d), mods, names[0], size)
    S["ext_corrupted"] = collect(make_corrupted(df[df.split == "test"], art / "corrupted", size), mods, names[0], size)  # same labels, degraded photos
    for s in S.values(): s["quality"] = np.array([qm.score(r) for r in s["raws"]])
    T = [U.fit_temperature(S["cal"]["logits"][i], S["cal"]["y"]) for i in range(len(mods))]
    for s in S.values():
        s["member"] = np.stack([U.softmax(s["logits"][i], T[i]) for i in range(len(mods))])
        s["p"], s["H"], s["MI"] = U.ensemble_stats(s["member"])
    cf = U.OrdinalConformal(a.alpha, mondrian=not a.global_conformal).fit(S["cal"]["p"], S["cal"]["y"])
    for s in S.values():
        s["sets"] = cf.sets(s["p"]); s["X"] = R.feature_matrix(s["quality"], s["H"], s["MI"], s["sets"], s["cam"][:, 0], s["cam"][:, 1])
    c = S["cal"]; ok = c["p"].argmax(1) == c["y"]
    rel = R.Reliability().fit(c["X"], ok.astype(int)); c["score"] = rel.score(c["X"]); rel.tune(c["score"], c["quality"], ok, a.target_acc, a.q_thr)
    res = {"backbones": names, "temperatures": T, "conformal_qhat": cf.qhat, "alpha": a.alpha, "tau": rel.tau, "q_thr": rel.q_thr}
    for k in [k for k in S if k != "cal"]:
        s = S[k]; s["score"] = rel.score(s["X"]); s["tri"] = rel.triage(s["score"], s["quality"], s["sets"][:, 1] - s["sets"][:, 0] + 1)
        res[k] = metrics(s["p"], s["y"], s["sets"], s["tri"], s["score"], s["quality"])
        res[k]["per_backbone_accuracy"] = {n: float((s["member"][i].argmax(1) == s["y"]).mean()) for i, n in enumerate(names)}
        res[k]["per_backbone_qwk"] = {n: float(cohen_kappa_score(s["y"], s["member"][i].argmax(1), weights="quadratic")) for i, n in enumerate(names)}
    for k in [k for k in S if k != "cal"]:
        res[k]["ci95"] = bootstrap(S[k]); 
    res["ablation"] = ablation(S, rel, a)
    json.dump(res, open(art / "results.json", "w"), indent=2)
    json.dump({"R": rel.to_json(), "T": T, "qhat": cf.qhat, "q_by": cf.q_by, "alpha": a.alpha, "backbones": names, "size": size}, open(art / "calibration.json", "w"), indent=2)
    plots(S, art, loaded[0])
    print(json.dumps({k: v for k, v in res.items() if k.startswith(("test", "ext_", "ablation"))}, indent=1))


def plots(S, art, first):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.4))
    cols = dict(zip([k for k in S if k != "cal"], ["#1f77b4", "#d62728", "#2ca02c", "#9467bd", "#ff7f0e"]))
    for k, col in cols.items():
        s = S[k]; ok = (s["p"].argmax(1) == s["y"])
        for lab, conf, ls in [("RetinaGuard reliability", s["score"], "-"), ("max-prob baseline", s["p"].max(1), "--")]:
            cov, risk, aurc = risk_coverage(conf, ok); ax[0].plot(cov, risk, ls, color=col, label=f"{k}: {lab} (AURC {aurc:.3f})", lw=1.2)
    ax[0].set_xlabel("coverage (fraction auto-graded)"); ax[0].set_ylabel("error rate on covered"); ax[0].set_title("Risk-coverage"); ax[0].legend(fontsize=5)
    for k, col in cols.items(): ax[1].hist(S[k]["score"], bins=20, alpha=.4, color=col, label=k, density=True)
    ax[1].set_title("Reliability score by dataset"); ax[1].legend(fontsize=7)
    s = S["test"]; cm = confusion_matrix(s["y"], s["p"].argmax(1), labels=range(5)); ax[2].imshow(cm, cmap="Blues")
    for i in range(5):
        for j in range(5): ax[2].text(j, i, cm[i, j], ha="center", va="center", fontsize=8)
    ax[2].set_title("Test confusion matrix"); ax[2].set_xlabel("predicted"); ax[2].set_ylabel("true")
    plt.tight_layout(); plt.savefig(art / "evaluation.png", dpi=140); plt.close()
    m0, a0, _ = first; dev = models.device()
    fig, ax = plt.subplots(2, 6, figsize=(15, 5.2)); idx = np.random.default_rng(0).choice(len(s["raws"]), 6, replace=False)
    for j, i in enumerate(idx):
        r = s["raws"][i]; cam, _ = gradcam.gradcam(m0, models.cam_layer(m0, a0), data.to_tensor(data.enhance(r))[None].to(dev))
        ax[0, j].imshow(r); ax[1, j].imshow(gradcam.overlay(r, cam))
        ax[0, j].set_title(f"true {s['y'][i]} / pred {int(s['p'][i].argmax())}\nq={s['quality'][i]:.2f} rel={s['score'][i]:.2f} {s['tri'][i]}", fontsize=8)
        ax[0, j].axis("off"); ax[1, j].axis("off")
    plt.tight_layout(); plt.savefig(art / "gradcam_gallery.png", dpi=130); plt.close()


if __name__ == "__main__": main()
