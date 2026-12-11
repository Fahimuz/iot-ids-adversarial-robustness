"""Core library: leakage-resistant partitioning, preprocessing, lightweight models, calibration,
operating thresholds, abstention, metrics, and resource measurement."""
import os, io, time, pickle, warnings
import numpy as np, pandas as pd
import torch, torch.nn as nn
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn import metrics as skm
from common import *

warnings.filterwarnings("ignore")
THREADS = int(os.environ.get("IDS_THREADS", "4"))
torch.set_num_threads(THREADS)

LEAK = ["Number", "Tot sum", "ack_count", "syn_count", "fin_count", "rst_count"]   # window-size artefacts
NZV_RULE = 0.995                                                                    # modal share threshold
BENIGN_ID = CLASSES.index("Benign_Final")
FAM_ID = np.array([(["Benign"] + FAMILIES).index(FAMILY_OF[c]) for c in CLASSES])    # 0 = benign, 1..7 families


# ----------------------------------------------------------------------------- data
def load_cohort():
    X = np.load(os.path.join(CACHE, "X_raw.npy"))
    m = np.load(os.path.join(CACHE, "meta.npz"))
    finfo = pd.read_pickle(os.path.join(CACHE, "file_info.pkl"))
    cid = m["cid"].astype(int)
    nfiles = finfo.groupby("cls").size()
    by_file = np.array([nfiles[c] >= FILE_GROUP_MIN for c in CLASSES])[cid]
    gid = m["fid"].astype(np.int64) * 100 + np.where(by_file, 0, m["block"].astype(np.int64))
    Xf = np.where(np.isfinite(X), X, np.nan)                    # +/- infinity -> missing
    return dict(X=Xf, cid=cid, y=(cid != BENIGN_ID).astype(np.int8), fam=FAM_ID[cid], gid=gid,
                fid=m["fid"], block=m["block"], row=m["row"], finfo=finfo)


def row_hash(X):
    return pd.util.hash_pandas_object(pd.DataFrame(np.nan_to_num(X, nan=-1.0)), index=False).to_numpy()


def make_split(D, seed, mode="group", dup="grouped", panel_idx=None):
    """Return partition code per record: 0 train, 1 calibration-fit, 2 validation-select, 3 locked test,
    -1 excluded (duplicate handling). mode: 'group' (capture file / temporal block) or 'random' (row-level)."""
    rng = np.random.default_rng(1000 + seed)
    n = len(D["y"]); part = np.zeros(n, np.int8)
    Xp = D["X"] if panel_idx is None else D["X"][:, panel_idx]
    h = row_hash(Xp)
    alive = np.ones(n, bool)
    if dup == "removed":
        _, first = np.unique(h, return_index=True)
        alive[:] = False; alive[first] = True
    for c in range(len(CLASSES)):
        idx = np.flatnonzero((D["cid"] == c) & alive)
        if mode == "random":
            p = rng.permutation(len(idx)); nt = len(idx)
            part[idx[p[: int(.2 * nt)]]] = 3
            part[idx[p[int(.2 * nt): int(.3 * nt)]]] = 2
            part[idx[p[int(.3 * nt): int(.4 * nt)]]] = 1
            continue
        g = D["gid"][idx]; ug, inv, cnt = np.unique(g, return_inverse=True, return_counts=True)
        order = rng.permutation(len(ug)); cum = np.cumsum(cnt[order]) / cnt.sum()
        code = np.zeros(len(ug), np.int8)
        prev = np.concatenate([[0.0], cum[:-1]])
        code[order[prev < 0.20 - 1e-9]] = 3
        code[order[(prev >= 0.20 - 1e-9) & (prev < 0.30 - 1e-9)]] = 2
        code[order[(prev >= 0.30 - 1e-9) & (prev < 0.40 - 1e-9)]] = 1
        part[idx] = code[inv]
    part[~alive] = -1
    n_cross = 0
    if dup == "grouped":            # confine every duplicate-connected set to its earliest partition
        seen = h[part == 0]
        for code in (1, 2, 3):
            m = (part == code) & np.isin(h, seen)
            n_cross += int(m.sum()); part[m] = -1
            seen = np.concatenate([seen, h[part == code]])
    return part, n_cross


class Prep:
    """Median imputation + min-max scaling, both estimated on the training partition only (no clipping)."""
    def fit(self, X):
        self.med = np.nanmedian(X, 0)
        Xi = np.where(np.isnan(X), self.med, X)
        self.mn = Xi.min(0); self.rg = Xi.max(0) - self.mn
        self.rg[self.rg == 0] = 1.0
        return self
    def transform(self, X):
        Xi = np.where(np.isnan(X), self.med, X)
        return ((Xi - self.mn) / self.rg).astype(np.float32)


class LogPrep(Prep):
    """Sensitivity variant: log1p before min-max scaling."""
    def fit(self, X): return super().fit(np.log1p(np.clip(X, 0, None)))
    def transform(self, X): return super().transform(np.log1p(np.clip(X, 0, None)))


def select_panel(D, part, include_leak=False):
    names = [f for f in FEATURES if include_leak or f not in LEAK]
    idx = [FI[f] for f in names]
    Xtr = D["X"][part == 0][:, idx]
    miss = np.isnan(Xtr).mean(0)
    mode_share = np.array([pd.Series(Xtr[:, j]).value_counts(normalize=True).iloc[0] for j in range(len(idx))])
    keep = (miss <= 0.20) & (mode_share < NZV_RULE)
    audit = pd.DataFrame({"feature": names, "missing_train": miss, "modal_share_train": mode_share, "retained": keep})
    return [n for n, k in zip(names, keep) if k], audit


# ----------------------------------------------------------------------------- models
class MLP(nn.Module):
    def __init__(self, d, hidden=(64, 32), dropout=0.0, out=1):
        super().__init__()
        L, p = [], d
        for h in hidden:
            L += [nn.Linear(p, h), nn.ReLU()]
            if dropout > 0: L.append(nn.Dropout(dropout))
            p = h
        L.append(nn.Linear(p, out)); self.net = nn.Sequential(*L); self.out = out
    def forward(self, x):
        z = self.net(x)
        return z.squeeze(-1) if self.out == 1 else z


def mlp_score(model, X, bs=65536):
    model.eval(); out = []
    with torch.no_grad():
        for i in range(0, len(X), bs):
            out.append(model(torch.as_tensor(X[i:i + bs], dtype=torch.float32)).numpy())
    return np.concatenate(out).astype(np.float64)


def train_mlp(Xtr, ytr, Xva, yva, hidden=(64, 32), dropout=0.0, wd=1e-5, seed=0, adv=None, attack_ctx=None,
              max_epochs=30, patience=4, bs=1024, lr=1e-3, pos_weight=None, out=1, lam=0.5):
    """Compact ReLU MLP with weight decay. adv in {None, 'fgsm', 'psca'}: 50% of malicious records in each
    minibatch are replaced with adversarial versions; epsilon drawn from {0.01, 0.03, 0.05} per minibatch."""
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    model = MLP(Xtr.shape[1], hidden, dropout, out)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    Xt = torch.as_tensor(Xtr); yt = torch.as_tensor(ytr.astype(np.int64 if out > 1 else np.float32))
    Xv = torch.as_tensor(Xva); yv = torch.as_tensor(yva.astype(np.int64 if out > 1 else np.float32))
    if out > 1: lossf = nn.CrossEntropyLoss()
    else: lossf = nn.BCEWithLogitsLoss(pos_weight=None if pos_weight is None else torch.tensor(float(pos_weight)))
    aux_t = aux_v = None
    if adv is not None:
        from attacks import fgsm, psca_fast
        aux_t = torch.as_tensor(attack_ctx["num_tr"]); aux_v = torch.as_tensor(attack_ctx["num_va"])
        vm = torch.as_tensor(np.flatnonzero(yva == 1)[:: max(1, int((yva == 1).sum() // 20000))])
    best, best_state, bad, hist, t0 = np.inf, None, 0, [], time.time()
    for ep in range(max_epochs):
        model.train(); perm = torch.as_tensor(rng.permutation(len(Xt)))
        for i in range(0, len(perm), bs * 4):            # adversarial examples are generated per block of 4 minibatches
            B = perm[i:i + bs * 4]; xB = Xt[B]; yB = yt[B]
            if adv is not None:
                mal = torch.nonzero(yB == 1).squeeze(1)
                sel = mal[torch.rand(len(mal)) < 0.5]
                if len(sel):
                    eps = float(rng.choice([0.01, 0.03, 0.05])); model.eval()
                    if adv == "fgsm": xa = fgsm(model, xB[sel], eps)
                    else: xa = psca_fast(model, attack_ctx["contract"], xB[sel], aux_t[B][sel], eps, k=8, steps=5)
                    model.train(); xB = xB.clone(); xB[sel] = xa
            for j in range(0, len(B), bs):
                opt.zero_grad(); loss = lossf(model(xB[j:j + bs]), yB[j:j + bs]); loss.backward(); opt.step()
        model.eval()
        with torch.no_grad():
            vl = sum(lossf(model(Xv[i:i + 65536]), yv[i:i + 65536]).item() * len(Xv[i:i + 65536])
                     for i in range(0, len(Xv), 65536)) / len(Xv)
        obj = vl
        if adv is not None:                      # early-stopping objective: clean loss + lam * robust penalty
            if adv == "fgsm": xa = fgsm(model, Xv[vm], 0.05)
            else: xa = psca_fast(model, attack_ctx["contract"], Xv[vm], aux_v[vm], 0.05, k=8, steps=5)
            with torch.no_grad(): rl = lossf(model(xa), yv[vm]).item()
            obj = vl + lam * rl
        hist.append((ep, vl, obj))
        if obj < best - 1e-5: best, bad = obj, 0; best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience: break
    model.load_state_dict(best_state); model.eval()
    model.train_time = time.time() - t0; model.history = hist
    return model


def to_logit(p):
    p = np.clip(p, 1e-7, 1 - 1e-7); return np.log(p / (1 - p))


class FlatForest:
    """Array-based forest predictor (all trees traversed simultaneously); numerically identical to
    scikit-learn's predict_proba but without per-tree Python overhead - used for edge-style inference."""
    def __init__(self, rf):
        trees = [e.tree_ for e in rf.estimators_]; T = len(trees); N = max(t.node_count for t in trees)
        self.F = np.full((T, N), -2, np.int64); self.TH = np.zeros((T, N)); self.L = np.zeros((T, N), np.int64)
        self.R = np.zeros((T, N), np.int64); self.V = np.zeros((T, N)); self.depth = max(t.max_depth for t in trees)
        for i, t in enumerate(trees):
            n = t.node_count; self.F[i, :n] = t.feature; self.TH[i, :n] = t.threshold
            self.L[i, :n] = t.children_left; self.R[i, :n] = t.children_right
            v = t.value[:, 0, :]; self.V[i, :n] = v[:, 1] / v.sum(1)
        self.tix = np.arange(T)[None, :]
    def proba1(self, X):
        X = np.asarray(X, np.float32); node = np.zeros((len(X), self.F.shape[0]), np.int64); rows = np.arange(len(X))[:, None]
        for _ in range(self.depth):
            f = self.F[self.tix, node]; leaf = f < 0
            go_left = X[rows, np.maximum(f, 0)] <= self.TH[self.tix, node]
            node = np.where(leaf, node, np.where(go_left, self.L[self.tix, node], self.R[self.tix, node]))
        return self.V[self.tix, node].mean(1)


class Model:
    """Uniform wrapper: .score(Xscaled) returns a monotone raw score (logit scale)."""
    def __init__(self, kind, est): self.kind, self.est = kind, est
    def score(self, X):
        if self.kind == "MLP": return mlp_score(self.est, X)
        if self.kind == "LR": return self.est.decision_function(X).astype(np.float64)
        if self.kind == "RF" and len(X) <= 4096 and getattr(self, "use_flat", True):
            if not hasattr(self, "flat"): self.flat = FlatForest(self.est)
            return to_logit(self.flat.proba1(X))
        return to_logit(self.est.predict_proba(X)[:, 1])
    def size_bytes(self):
        buf = io.BytesIO()
        if self.kind == "MLP": torch.save(self.est.state_dict(), buf)
        else: pickle.dump(self.est, buf, protocol=pickle.HIGHEST_PROTOCOL)
        return buf.getbuffer().nbytes


def fit_model(kind, hp, Xtr, ytr, Xva, yva, seed, **kw):
    t0 = time.time()
    if kind == "LR":
        est = LogisticRegression(C=hp["C"], class_weight=hp.get("class_weight"), max_iter=300, solver="lbfgs").fit(Xtr, ytr)
    elif kind == "DT":
        est = DecisionTreeClassifier(max_depth=hp["max_depth"], min_samples_leaf=hp["min_samples_leaf"],
                                     ccp_alpha=hp.get("ccp_alpha", 0.0), class_weight=hp.get("class_weight"),
                                     random_state=seed).fit(Xtr, ytr)
    elif kind == "RF":
        est = RandomForestClassifier(n_estimators=hp["n_estimators"], max_depth=hp["max_depth"],
                                     max_features=hp["max_features"], class_weight=hp.get("class_weight"),
                                     n_jobs=THREADS, random_state=seed).fit(Xtr, ytr)
        est.n_jobs = 1
    else:
        est = train_mlp(Xtr, ytr, Xva, yva, hidden=tuple(hp["hidden"]), dropout=hp["dropout"], wd=hp["wd"],
                        seed=seed, pos_weight=hp.get("pos_weight"), **kw)
    m = Model("MLP" if kind.startswith("MLP") else kind, est); m.train_time = time.time() - t0; m.hp = hp
    return m


# ----------------------------------------------------------------------------- calibration / thresholds
class Calibrator:
    def __init__(self, kind): self.kind = kind
    def fit(self, s, y):
        if self.kind == "platt": self.m = LogisticRegression(C=1e6, max_iter=500).fit(s.reshape(-1, 1), y)
        elif self.kind == "isotonic": self.m = IsotonicRegression(y_min=0, y_max=1, out_of_bounds="clip").fit(s, y)
        return self
    def __call__(self, s):
        s = np.asarray(s, np.float64)
        if self.kind == "platt": return self.m.predict_proba(s.reshape(-1, 1))[:, 1]
        if self.kind == "isotonic": return self.m.predict(s)
        return 1 / (1 + np.exp(-s))


def fpr_threshold(p, y, fpr):
    """Smallest threshold t (predict attack iff p >= t) whose benign false-positive rate does not exceed fpr.
    Exact under ties: candidates are the largest benign scores and the next representable value above each."""
    pb = np.sort(p[y == 0])[::-1]; k = int(np.floor(fpr * len(pb)))
    top = np.unique(pb[: k + 2])
    cand = np.unique(np.concatenate([top, np.nextafter(top, np.inf)]))
    for t in cand:                       # ascending: first admissible threshold = maximum recall
        if (pb >= t).mean() <= fpr: return float(t)
    return float(np.nextafter(pb[0], np.inf))


def f1_threshold(p, y):
    ts = np.unique(np.quantile(p, np.linspace(0, 1, 801))); best, bt = -1, 0.5
    for t in ts:
        f = skm.f1_score(y, p >= t, average="macro")
        if f > best: best, bt = f, float(t)
    return bt


def uncertainty(p, t):
    """One minus the calibrated probability assigned to the predicted class (prediction made at threshold t)."""
    return np.where(p >= t, 1 - p, p)


def abstain_threshold(u, coverage):
    """Largest tau such that accepting u <= tau gives at least the target coverage on validation data."""
    return float(np.quantile(u, coverage, method="higher"))


def score_threshold(cal, t, lo=-60.0, hi=60.0):
    """Raw-score value s* such that cal(s) >= t  iff  s >= s* (monotone calibrators)."""
    if cal(np.array([hi]))[0] < t: return np.inf
    if cal(np.array([lo]))[0] >= t: return -np.inf
    for _ in range(80):
        mid = (lo + hi) / 2
        if cal(np.array([mid]))[0] >= t: hi = mid
        else: lo = mid
    return hi


# ----------------------------------------------------------------------------- metrics
def wsum(a, w): return float(a.sum()) if w is None else float((a * w).sum())


def confusion(y, pred, w=None):
    y = y.astype(bool); pred = pred.astype(bool)
    return dict(TP=wsum(y & pred, w), FN=wsum(y & ~pred, w), FP=wsum(~y & pred, w), TN=wsum(~y & ~pred, w))


def from_conf(c):
    TP, FN, FP, TN = c["TP"], c["FN"], c["FP"], c["TN"]
    rec = TP / max(TP + FN, 1e-12); spec = TN / max(TN + FP, 1e-12)
    prec = TP / max(TP + FP, 1e-12); npv = TN / max(TN + FN, 1e-12)
    f1a = 2 * prec * rec / max(prec + rec, 1e-12); f1b = 2 * npv * spec / max(npv + spec, 1e-12)
    den = np.sqrt(max((TP + FP) * (TP + FN) * (TN + FP) * (TN + FN), 1e-12))
    return dict(recall=rec, specificity=spec, fpr=1 - spec, precision=prec, macro_f1=(f1a + f1b) / 2,
                bal_acc=(rec + spec) / 2, mcc=(TP * TN - FP * FN) / den, accuracy=(TP + TN) / max(TP + FN + FP + TN, 1e-12))


def ece_score(p, y, bins=15, w=None):
    w = np.ones(len(p)) if w is None else w
    b = np.minimum((p * bins).astype(int), bins - 1); tot = w.sum(); e = 0.0
    for k in range(bins):
        m = b == k
        if m.any() and w[m].sum() > 0: e += w[m].sum() / tot * abs(np.average(p[m], weights=w[m]) - np.average(y[m], weights=w[m]))
    return float(e)


def cal_slope_intercept(p, y):
    """Calibration slope (logistic recalibration) and calibration-in-the-large intercept (offset model)."""
    lp = to_logit(p)
    try:
        m = LogisticRegression(C=1e6, max_iter=500).fit(lp.reshape(-1, 1), y); slope = float(m.coef_[0, 0])
    except Exception: slope = np.nan
    a = 0.0
    for _ in range(50):                                   # Newton iterations, intercept-only with offset
        q = 1 / (1 + np.exp(-(lp + a))); g = (y - q).sum(); hss = (q * (1 - q)).sum()
        if hss < 1e-12: break
        step = g / hss; a += step
        if abs(step) < 1e-8: break
    return slope, float(a)


def clean_metrics(y, p, t, w=None, full=True):
    out = from_conf(confusion(y, p >= t, w))
    if full:
        out["auroc"] = float(skm.roc_auc_score(y, p, sample_weight=w))
        out["auprc"] = float(skm.average_precision_score(y, p, sample_weight=w))
        out["brier"] = float(np.average((p - y) ** 2, weights=w)); out["ece"] = ece_score(p, y, w=w)
        out["cal_slope"], out["cal_intercept"] = cal_slope_intercept(p, y)
    return out


C_FN, C_FP, C_DEF = 5.0, 1.0, 0.2          # workload-adjusted utility weights (analyst-specified)


def selective_metrics(y, p, t, tau, w=None):
    """Three-way decision: accept (benign / attack) when uncertainty <= tau, otherwise defer."""
    u = uncertainty(p, t); acc = u <= tau; pred = p >= t; yb = y.astype(bool)
    ww = np.ones(len(y)) if w is None else w
    c = confusion(y[acc], pred[acc], None if w is None else w[acc]); m = from_conf(c)
    N = ww.sum(); D = ww[~acc].sum()
    return dict(coverage=float(ww[acc].sum() / N), fn_risk=c["FN"] / max(c["TP"] + c["FN"], 1e-12),
                fn_all=c["FN"] / max(ww[yb].sum(), 1e-12),
                attack_deferral=float(ww[~acc & yb].sum() / max(ww[yb].sum(), 1e-12)),
                benign_deferral=float(ww[~acc & ~yb].sum() / max(ww[~yb].sum(), 1e-12)),
                sel_macro_f1=m["macro_f1"], sel_fpr=m["fpr"], sel_recall=m["recall"],
                utility=float((c["TP"] + c["TN"] - C_FN * c["FN"] - C_FP * c["FP"] - C_DEF * D) / N))


def risk_coverage(y, p, t, w=None, grid=200):
    """Selective false-negative risk among accepted malicious records as a function of overall coverage."""
    u = uncertainty(p, t); o = np.argsort(u, kind="stable"); ww = np.ones(len(y)) if w is None else w
    yb = y[o].astype(bool); pr = (p[o] >= t); wo = ww[o]
    cov = np.cumsum(wo) / wo.sum(); fn = np.cumsum(wo * (yb & ~pr)); pos = np.cumsum(wo * yb)
    risk = fn / np.maximum(pos, 1e-12)
    g = np.linspace(0.02, 1, grid); i = np.minimum(np.searchsorted(cov, g), len(cov) - 1)
    return g, risk[i], float(np.trapz(risk[i], g))


def conformal_sets(p_cal, y_cal, p, alpha=0.10):
    """Class-conditional split conformal prediction; returns (benign in set, attack in set)."""
    s0 = np.sort(p_cal[y_cal == 0]); s1 = np.sort(1 - p_cal[y_cal == 1])     # nonconformity per class
    q0 = np.quantile(s0, min(1, np.ceil((len(s0) + 1) * (1 - alpha)) / len(s0)), method="higher")
    q1 = np.quantile(s1, min(1, np.ceil((len(s1) + 1) * (1 - alpha)) / len(s1)), method="higher")
    return p <= q0, (1 - p) <= q1


# ----------------------------------------------------------------------------- resources
def latency(fn, X, batch=1, n=1500, warm=200):
    """Median / 95th-percentile wall-clock latency (ms) of fn on consecutive batches after warm-up."""
    idx = np.arange(0, len(X) - batch, batch)[: n + warm]
    ts = []
    for k, i in enumerate(idx):
        xb = X[i:i + batch]; t0 = time.perf_counter(); fn(xb); dt = time.perf_counter() - t0
        if k >= warm: ts.append(dt)
    ts = np.array(ts) * 1e3
    return float(np.median(ts)), float(np.quantile(ts, .95))


class Pipeline:
    """Frozen deployment pipeline: raw record -> impute/scale -> model -> calibrate -> 3-way decision."""
    def __init__(self, prep, model, cal, t, tau): self.prep, self.model, self.cal, self.t, self.tau = prep, model, cal, t, tau
    def proba(self, Xraw): return self.cal(self.model.score(self.prep.transform(Xraw)))
    def decide(self, Xraw):
        p = self.proba(Xraw); d = (p >= self.t).astype(np.int8); d[uncertainty(p, self.t) > self.tau] = 2
        return d
