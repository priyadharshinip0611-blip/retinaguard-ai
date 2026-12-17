"""Fundus loading, preprocessing and dataset tables (APTOS 2019, IDRiD, EyePACS-style CSVs)."""
from pathlib import Path
import cv2, numpy as np, pandas as pd, torch
from torch.utils.data import Dataset

MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
EXTS = [".png", ".jpg", ".jpeg", ".tif", ".tiff"]


def load_table(csv, img_dir, id_col=None, label_col=None):
    """Return DataFrame[path,label]. Auto-detects APTOS (id_code,diagnosis) and IDRiD columns."""
    df = pd.read_csv(csv)
    cols = {c.strip().lower(): c for c in df.columns}
    id_col = id_col or next(cols[c] for c in ["id_code", "image name", "image", "id"] if c in cols)
    label_col = label_col or next(cols[c] for c in ["diagnosis", "retinopathy grade", "level", "label"] if c in cols)
    img_dir = Path(img_dir)
    paths = []
    for i in df[id_col].astype(str):
        p = img_dir / i
        if not p.suffix.lower() in EXTS:
            p = next((img_dir / (i + e) for e in EXTS if (img_dir / (i + e)).exists()), img_dir / (i + ".png"))
        paths.append(str(p))
    return pd.DataFrame({"path": paths, "label": df[label_col].astype(int).values})


def load_fundus(path, size=256):
    """Read, crop black border, pad to square, resize. Returns RGB uint8 (un-enhanced, used for quality)."""
    img = cv2.imread(str(path))
    if img is None:
        raise FileNotFoundError(path)
    return standardize(cv2.cvtColor(img, cv2.COLOR_BGR2RGB), size)


def standardize(rgb, size=256):
    g = rgb.mean(2)
    ys, xs = np.where(g > 12)
    if len(ys) > 100:
        rgb = rgb[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    h, w = rgb.shape[:2]
    s = max(h, w)
    canvas = np.zeros((s, s, 3), np.uint8)
    canvas[(s - h) // 2:(s - h) // 2 + h, (s - w) // 2:(s - w) // 2 + w] = rgb
    return cv2.resize(canvas, (size, size), interpolation=cv2.INTER_AREA)


def enhance(rgb):
    """Ben Graham local-contrast normalisation (suppresses illumination differences between cameras)."""
    s = rgb.shape[0]
    blur = cv2.GaussianBlur(rgb, (0, 0), s / 30)
    out = cv2.addWeighted(rgb, 4, blur, -4, 128)
    mask = np.zeros(out.shape[:2], np.uint8)
    cv2.circle(mask, (s // 2, s // 2), int(s * 0.48), 1, -1)
    return out * mask[..., None] + 128 * (1 - mask[..., None])


def to_tensor(rgb_enh):
    x = (rgb_enh.astype(np.float32) / 255.0 - MEAN) / STD
    return torch.from_numpy(x.transpose(2, 0, 1).copy())


def domain_augment(rgb, rng):
    """Camera/colour-style randomisation so the model stops keying on one camera (helps cross-dataset shift)."""
    x = rgb.astype(np.float32) / 255.0
    x = x * rng.uniform(0.85, 1.15, 3)[None, None]                     # per-channel gain (white balance)
    x = np.clip(x, 0, 1) ** rng.uniform(0.75, 1.3)                      # gamma
    mu = x.mean(); x = (x - mu) * rng.uniform(0.8, 1.25) + mu          # contrast
    out = np.clip(x * 255, 0, 255).astype(np.uint8)
    if rng.random() < 0.3: out = cv2.GaussianBlur(out, (0, 0), rng.uniform(0.5, 1.6))
    if rng.random() < 0.2:                                              # simulate down/up-sampling of a lower-res camera
        s = out.shape[0]; f = rng.uniform(0.5, 0.8); out = cv2.resize(cv2.resize(out, (int(s * f), int(s * f))), (s, s))
    return out


def augment(rgb, rng):
    if rng.random() < 0.5: rgb = rgb[:, ::-1]
    if rng.random() < 0.5: rgb = rgb[::-1]
    s = rgb.shape[0]
    M = cv2.getRotationMatrix2D((s / 2, s / 2), rng.uniform(0, 360), rng.uniform(0.9, 1.1))
    rgb = cv2.warpAffine(np.ascontiguousarray(rgb), M, (s, s))
    rgb = np.clip(rgb.astype(np.float32) * rng.uniform(0.85, 1.15) + rng.uniform(-12, 12), 0, 255).astype(np.uint8)
    return domain_augment(rgb, rng) if rng.random() < 0.7 else rgb


class FundusDS(Dataset):
    def __init__(self, df, size=256, train=False, seed=0):
        self.df, self.size, self.train = df.reset_index(drop=True), size, train
        self.rng = np.random.default_rng(seed)

    def __len__(self): return len(self.df)

    def __getitem__(self, i):
        raw = load_fundus(self.df.path[i], self.size)
        if self.train: raw = augment(raw, self.rng)
        return to_tensor(enhance(raw)), int(self.df.label[i])
