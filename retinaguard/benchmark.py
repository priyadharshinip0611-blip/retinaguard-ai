"""Efficiency benchmark: params, size, CPU latency, accuracy/QWK for each backbone, the ensemble and the distilled student."""
import argparse, io, json, time, numpy as np, pandas as pd, torch
from pathlib import Path
from sklearn.metrics import cohen_kappa_score
from torch.utils.data import DataLoader
from . import data, models, uncertainty as U


def stats(m, size):
    n = sum(p.numel() for p in m.parameters()); buf = io.BytesIO(); torch.save(m.state_dict(), buf)
    c = m.cpu().eval(); x = torch.randn(1, 3, size, size); torch.set_num_threads(4)
    with torch.no_grad():
        for _ in range(3): c(x)
        t = time.perf_counter(); [c(x) for _ in range(20)]; lat = (time.perf_counter() - t) / 20 * 1000
    return n / 1e6, buf.getbuffer().nbytes / 1e6, lat


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--artifacts", default="artifacts"); ap.add_argument("--student", default="artifacts/student")
    ap.add_argument("--ext", nargs=3, action="append", default=[], metavar=("NAME", "CSV", "DIR")); a = ap.parse_args()
    art = Path(a.artifacts); df = pd.read_csv(art / "split.csv"); dev = models.device()
    sets = {"test": df[df.split == "test"]}
    for nm, csv, d in a.ext: sets[nm] = data.load_table(csv, d)
    ck = {p.stem: p for p in sorted(art.glob("*.pt"))}; sp = sorted(Path(a.student).glob("*.pt"))
    if sp: ck["student(distilled)"] = sp[0]
    size = models.load(next(iter(ck.values())), dev)[2].get("size", 256); rows = []; logits = {k: {} for k in sets}
    for name, p in ck.items():
        m, arch, _ = models.load(p, dev); row = {"model": name}
        for s, d in sets.items():
            lg = U.logits_of(m, DataLoader(data.FundusDS(d, size), batch_size=32, num_workers=2), dev); logits[s][name] = lg
            pr = lg.argmax(1); row[f"acc_{s}"] = round(float((pr == d.label.values).mean()), 4); row[f"qwk_{s}"] = round(float(cohen_kappa_score(d.label.values, pr, weights="quadratic")), 4)
        row["params_M"], row["size_MB"], row["cpu_ms_per_image"] = [round(v, 2) for v in stats(m, size)]; rows.append(row)
    members = [k for k in ck if k != "student(distilled)"]; ens = {"model": f"ensemble x{len(members)}"}
    for s, d in sets.items():
        pr = np.mean([U.softmax(logits[s][k]) for k in members], 0).argmax(1)
        ens[f"acc_{s}"] = round(float((pr == d.label.values).mean()), 4); ens[f"qwk_{s}"] = round(float(cohen_kappa_score(d.label.values, pr, weights="quadratic")), 4)
    tot = [r for r in rows if r["model"] in members]
    ens["params_M"] = round(sum(r["params_M"] for r in tot), 2); ens["size_MB"] = round(sum(r["size_MB"] for r in tot), 2); ens["cpu_ms_per_image"] = round(sum(r["cpu_ms_per_image"] for r in tot), 2)
    rows.append(ens); out = pd.DataFrame(rows); out.to_csv(art / "benchmark.csv", index=False); print(out.to_string(index=False))


if __name__ == "__main__": main()
