"""One-off: crop + resize every image to SIZE px PNG so training reads small files (10-50x faster) and originals can be deleted."""
import argparse, cv2
from pathlib import Path
from multiprocessing import Pool
import pandas as pd
from . import data


def _do(a):
    src, dst, size = a
    if not Path(dst).exists():
        cv2.imwrite(dst, cv2.cvtColor(data.load_fundus(src, size), cv2.COLOR_RGB2BGR))
    return dst


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--csv", required=True); ap.add_argument("--img-dir", required=True)
    ap.add_argument("--out-dir", required=True); ap.add_argument("--out-csv", required=True); ap.add_argument("--size", type=int, default=256)
    ap.add_argument("--id-col"); ap.add_argument("--label-col"); a = ap.parse_args()
    df = data.load_table(a.csv, a.img_dir, a.id_col, a.label_col); out = Path(a.out_dir); out.mkdir(parents=True, exist_ok=True)
    jobs = [(p, str(out / (Path(p).stem + ".png")), a.size) for p in df.path]
    with Pool() as pool: res = pool.map(_do, jobs, chunksize=16)
    pd.DataFrame({"id_code": [Path(r).stem for r in res], "diagnosis": df.label.values}).to_csv(a.out_csv, index=False)
    print("cached", len(res), "->", out)


if __name__ == "__main__": main()
