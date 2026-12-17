"""Train one backbone. Creates a stratified train/val/cal/test split (70/10/10/10) shared by all backbones."""
import argparse, time, numpy as np, pandas as pd, torch, torch.nn as nn
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.metrics import cohen_kappa_score
from torch.utils.data import DataLoader, WeightedRandomSampler
from . import data, models, NUM_CLASSES


def make_split(df, out, seed=42):
    if Path(out).exists(): return pd.read_csv(out)
    tr, rest = train_test_split(df, test_size=0.3, stratify=df.label, random_state=seed)
    va, rest = train_test_split(rest, test_size=2 / 3, stratify=rest.label, random_state=seed)
    cal, te = train_test_split(rest, test_size=0.5, stratify=rest.label, random_state=seed)
    df = pd.concat([tr.assign(split="train"), va.assign(split="val"), cal.assign(split="cal"), te.assign(split="test")])
    df.to_csv(out, index=False); return df


def ordinal_loss(logits, y, tau=1.0, lam=0.3):
    """Distance-aware soft labels (neighbouring grades get probability mass) + expected-grade L1.
    Penalises 'off by 3 grades' far more than 'off by 1', unlike plain cross-entropy."""
    k = torch.arange(NUM_CLASSES, device=logits.device)[None].float()
    tgt = torch.softmax(-(k - y[:, None].float()).abs() / tau, 1)
    lp = torch.log_softmax(logits, 1); exp_grade = (lp.exp() * k).sum(1)
    return -(tgt * lp).sum(1).mean() + lam * (exp_grade - y.float()).abs().mean()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True); ap.add_argument("--img-dir", required=True)
    ap.add_argument("--arch", default="resnet50", choices=models.ARCHS); ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--size", type=int, default=256); ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-4); ap.add_argument("--out", default="artifacts")
    ap.add_argument("--no-pretrained", action="store_true"); ap.add_argument("--loss", default="ordinal", choices=["ce", "ordinal"])
    ap.add_argument("--distill", help="folder with teacher *.pt; trains a small student on the ensemble soft labels"); ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(exist_ok=True, parents=True)
    df = make_split(data.load_table(a.csv, a.img_dir), out / "split.csv")
    tr, va = df[df.split == "train"], df[df.split == "val"]
    w = 1.0 / np.bincount(tr.label, minlength=NUM_CLASSES)[tr.label.values]            # class-balanced sampling
    mk = lambda d, t, **k: DataLoader(data.FundusDS(d, a.size, t), batch_size=a.bs, num_workers=a.workers, **k)
    tl = mk(tr, True, sampler=WeightedRandomSampler(w, len(tr))); vl = mk(va, False)
    dev = models.device(); m = models.build(a.arch, not a.no_pretrained).to(dev)
    opt = torch.optim.AdamW(m.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr * 3, total_steps=a.epochs * len(tl))
    lossf = nn.CrossEntropyLoss(label_smoothing=0.1) if a.loss == "ce" else ordinal_loss; best = -1
    teachers = [models.load(p, dev)[0] for p in sorted(Path(a.distill).glob("*.pt"))] if a.distill else []
    if teachers: print(f"distilling from {len(teachers)} teachers")
    for ep in range(a.epochs):
        m.train(); t0 = time.time(); tot = 0
        for x, y in tl:
            x, y = x.to(dev), y.to(dev); opt.zero_grad(); out_ = m(x); l = lossf(out_, y)
            if teachers:
                with torch.no_grad(): tp = torch.stack([torch.softmax(t(x) / 2.0, 1) for t in teachers]).mean(0)
                l = 0.5 * l + 0.5 * torch.nn.functional.kl_div(torch.log_softmax(out_ / 2.0, 1), tp, reduction="batchmean") * 4
            l.backward(); opt.step(); sched.step(); tot += l.item()
        m.eval(); P, Y = [], []
        with torch.no_grad():
            for x, y in vl: P.append(m(x.to(dev)).argmax(1).cpu()); Y.append(y)
        P, Y = torch.cat(P).numpy(), torch.cat(Y).numpy()
        qwk = cohen_kappa_score(Y, P, weights="quadratic")
        print(f"[{a.arch}] ep{ep+1}/{a.epochs} loss {tot/len(tl):.3f} val_acc {(P==Y).mean():.3f} val_QWK {qwk:.3f} ({time.time()-t0:.0f}s)", flush=True)
        if qwk > best: best = qwk; models.save(m, a.arch, out / f"{a.arch}.pt", {"size": a.size, "val_qwk": float(qwk)})
    print("best val QWK", round(best, 4))


if __name__ == "__main__": main()
