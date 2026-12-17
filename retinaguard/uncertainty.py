"""Ensemble statistics, temperature scaling and ORDINAL conformal prediction sets."""
import numpy as np, torch, torch.nn.functional as F
from . import NUM_CLASSES

LOGK = np.log(NUM_CLASSES)


@torch.no_grad()
def logits_of(model, loader, dev, tta=True):
    out = []
    for x, _ in loader:
        x = x.to(dev); l = model(x)
        if tta: l = (l + model(x.flip(3))) / 2
        out.append(l.float().cpu())
    return torch.cat(out).numpy()


def softmax(l, T=1.0):
    z = l / T; z = z - z.max(-1, keepdims=True); e = np.exp(z)
    return e / e.sum(-1, keepdims=True)


def fit_temperature(logits, y):
    l = torch.tensor(logits); t = torch.tensor(y)
    logT = torch.zeros(1, requires_grad=True)
    opt = torch.optim.LBFGS([logT], lr=0.1, max_iter=100)
    def closure():
        opt.zero_grad(); loss = F.cross_entropy(l / logT.exp(), t); loss.backward(); return loss
    opt.step(closure)
    return float(logT.exp().detach())


def entropy(p): return -(p * np.log(p + 1e-12)).sum(-1)


def ensemble_stats(member_probs):
    """member_probs: (M,N,K). Returns mean probs, normalised predictive entropy, mutual information (disagreement)."""
    mp = member_probs.mean(0)
    H = entropy(mp)
    MI = H - entropy(member_probs).mean(0)
    return mp, H / LOGK, np.clip(MI, 0, None) / LOGK


def _grow(p):
    """Nested contiguous grade intervals grown from the mode. Returns list of (lo,hi,cum_mass)."""
    lo = hi = int(p.argmax()); m = p[lo]; seq = [(lo, hi, m)]
    while lo > 0 or hi < len(p) - 1:
        l = p[lo - 1] if lo > 0 else -1; r = p[hi + 1] if hi < len(p) - 1 else -1
        if l >= r: lo -= 1; m += p[lo]
        else: hi += 1; m += p[hi]
        seq.append((lo, hi, m))
    return seq


class OrdinalConformal:
    """Split conformal prediction with contiguous (ordinal) sets: 'Grade 2-3' not '{0,3}'.
    mondrian=True calibrates a separate quantile per predicted grade, so rare severe grades are not under-covered
    (coverage then holds conditional on the predicted grade). Falls back to the global quantile for tiny groups."""
    def __init__(self, alpha=0.1, mondrian=True, min_group=25): self.alpha, self.mondrian, self.min_group = alpha, mondrian, min_group; self.qhat = 1.0; self.q_by = {}

    def _q(self, s):
        n = len(s); lvl = min(1.0, np.ceil((n + 1) * (1 - self.alpha)) / n); return float(np.quantile(s, lvl, method="higher"))

    def fit(self, probs, y):
        s = np.array([next(m for lo, hi, m in _grow(p) if lo <= t <= hi) for p, t in zip(probs, y)]); self.qhat = self._q(s)
        self.q_by = {}
        if self.mondrian:
            mode = probs.argmax(1)
            for k in range(probs.shape[1]):
                if (mode == k).sum() >= self.min_group: self.q_by[k] = self._q(s[mode == k])
        return self

    def sets(self, probs):
        out = []
        for p in probs:
            q = self.q_by.get(int(p.argmax()), self.qhat) if self.mondrian else self.qhat
            seq = _grow(p)
            keep = [(lo, hi) for lo, hi, m in seq if m <= q]
            out.append(keep[-1] if keep else (seq[0][0], seq[0][1]))
        return np.array(out)


def ece(probs, y, bins=10):
    conf, pred = probs.max(1), probs.argmax(1); acc = (pred == y).astype(float); e = 0
    edges = np.linspace(0, 1, bins + 1)
    for a, b in zip(edges[:-1], edges[1:]):
        m = (conf > a) & (conf <= b)
        if m.any(): e += m.mean() * abs(acc[m].mean() - conf[m].mean())
    return float(e)
