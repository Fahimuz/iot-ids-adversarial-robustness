"""Step 6 - statistical analysis: clean metrics with stratified cluster-bootstrap CIs, paired comparisons with
Benjamini-Hochberg control, adversarial / transfer / unseen-family / selective-classification estimands,
sensitivity analyses, GEE trend model, exploratory Spearman correlation. Writes results.pkl and CSV tables."""
import os, json, pickle, itertools, warnings
import numpy as np, pandas as pd
from scipy import stats
from sklearn import metrics as skm
from lib import *

warnings.filterwarnings("ignore")
M = {s: pickle.load(open(os.path.join(CACHE, f"main_s{s}.pkl"), "rb")) for s in SEEDS}
L = {s: pickle.load(open(os.path.join(CACHE, f"lofo_s{s}.pkl"), "rb")) for s in SEEDS}
SN = {s: pickle.load(open(os.path.join(CACHE, f"sens_s{s}.pkl"), "rb")) for s in SEEDS}
# ---- numerical consistency: stored probabilities are float32; thresholds were selected in float64 and can sit exactly
# ---- on a calibration plateau. Re-derive every threshold in the stored (float32) representation so that decisions
# ---- are identical to those taken by the pipelines; verify against the per-run logs.
import re
def _f64(d, keys=None):
    for k in (d if keys is None else keys): d[k] = np.asarray(d[k], np.float64)
for s_, R_ in M.items():
    for m_, r_ in R_["models"].items():
        pv_ = r_["P_vs"][r_["chosen"]].astype(np.float64); yv_ = R_["y_vs"]
        r_["t"] = fpr_threshold(pv_, yv_, FPR_PRIMARY); r_["t5"] = fpr_threshold(pv_, yv_, FPR_SENS)
        r_["tau"] = {c: abstain_threshold(uncertainty(pv_, r_["t"]), c) for c in COVERAGES}
    A_ = R_["attack"]
    for k_ in ("fgsm", "pgd", "pgd_first", "pgd_transfer"): _f64(A_[k_])
    for k_ in ("psca", "cs", "transfer"):
        for o_ in A_[k_].values(): _f64(o_, ["p_mc", "p_best"])
    chk = {}
    for line in open(f"logs/main_s{s_}.log"):
        g_ = re.search(r"\] (\S+)\s+cal=\S+\s+t=\S+ recall=([\d.]+) fpr=([\d.]+)", line)
        if g_: chk[g_.group(1)] = (float(g_.group(2)), float(g_.group(3)))
    for m_, (rec_, fpr_) in chk.items():
        r_ = R_["models"][m_]; p_ = r_["P_te"][r_["chosen"]].astype(np.float64); y_ = R_["y_te"]
        d_ = max(abs((p_[y_ == 1] >= r_["t"]).mean() - rec_), abs((p_[y_ == 0] >= r_["t"]).mean() - fpr_))
        assert d_ < 6e-4, ("threshold inconsistency", s_, m_, d_)
for s_, L_ in L.items():
    logd = {}
    for line in open(f"logs/lofo_s{s_}.log"):
        g_ = re.search(r"\] (\S+) (\S+)\s+held-out recall=([\d.]+) known recall=([\d.]+) fpr=([\d.]+)", line)
        if g_: logd[g_.group(1), g_.group(2)] = tuple(float(g_.group(i)) for i in (3, 4, 5))
    for F_, dF in L_["fam"].items():
        for m_, r_ in dF["res"].items():
            r_["_t64"] = r_["t"]; r_["tau"] = {c: v + 1e-6 for c, v in r_["tau"].items()}; _f64(r_["stress"], ["p_best", "p_mc"])
    L_["_log"] = logd
print("float32 threshold re-derivation verified against main logs")
D = load_cohort(); RES = {}
MAIN6 = ["LR", "DT", "RF", "MLP", "MLP-FGSM", "MLP-PSCA"]; STD4 = ["LR", "DT", "RF", "MLP"]; MLPS = ["MLP", "MLP-FGSM", "MLP-PSCA"]
tot = pd.read_csv(os.path.join(CACHE, "class_totals.csv"), index_col=0)
w_nat_class = np.array([tot.loc[c, "records"] / tot.loc[c, "sampled"] for c in CLASSES])     # inverse sampling fraction
def msd(v): v = np.asarray(v, float); return float(np.nanmean(v)), float(np.nanstd(v, ddof=1)) if len(v) > 1 else 0.0
def P(s, m, k="te"): r = M[s]["models"][m]; return (r["P_te"] if k == "te" else r["P_vs"])[r["chosen"]].astype(np.float64)

for s_, L_ in L.items():
    fam_te_ = D["fam"][L_["idx_test"]]
    for fi_, F_ in enumerate(FAMILIES, start=1):
        for m_, r_ in L_["fam"][F_]["res"].items():
            p_ = r_["P_te"].astype(np.float64); q0 = float(np.float32(r_["_t64"])); best = None
            for cand in (q0, float(np.nextafter(q0, np.inf)), float(np.nextafter(q0, -np.inf))):
                v_ = ((p_[fam_te_ == fi_] >= cand).mean(), (p_[(fam_te_ != fi_) & (fam_te_ > 0)] >= cand).mean(), (p_[fam_te_ == 0] >= cand).mean())
                err = max(abs(a - b) for a, b in zip(v_, L_["_log"][F_, m_]))
                if best is None or err < best[0]: best = (err, cand)
            assert best[0] < 6e-4, ("LOFO threshold inconsistency", s_, F_, m_, best)
            r_["t"] = best[1]
print("LOFO thresholds verified against logs")

# ============================================================== 1. cohort description
part0 = M[0]["part"]; rows = []
h_all = row_hash(D["X"]); _, inv, cnt = np.unique(h_all, return_inverse=True, return_counts=True); dup_any = cnt[inv] > 1
for fam in ["Benign"] + FAMILIES:
    cls = [c for c in CLASSES if FAMILY_OF[c] == fam]; m = np.isin(D["cid"], [CLASSES.index(c) for c in cls])
    rows.append(dict(family=FAMILY_LABEL[fam], classes=len(cls), capture_files=int(tot.loc[cls, "files"].sum()),
                     source_records=int(tot.loc[cls, "records"].sum()), cohort_records=int(m.sum()),
                     groups=int(len(np.unique(D["gid"][m]))), train=int((m & (part0 == 0)).sum()),
                     calibration=int((m & ((part0 == 1) | (part0 == 2))).sum()), test=int((m & (part0 == 3)).sum()),
                     dup_excluded=int((m & (part0 == -1)).sum()), exact_dup_pct=100 * float(dup_any[m].mean()),
                     source_dup_within_file_pct=100 * float(tot.loc[cls, "dup_within"].sum() / tot.loc[cls, "records"].sum())))
T1 = pd.DataFrame(rows); s = T1.sum(numeric_only=True); s["family"] = "Total"
s["exact_dup_pct"] = 100 * dup_any.mean(); s["source_dup_within_file_pct"] = 100 * tot.dup_within.sum() / tot.records.sum()
T1 = pd.concat([T1, pd.DataFrame([s])], ignore_index=True); T1.to_csv(os.path.join(TAB_DIR, "Table1_cohort.csv"), index=False)
RES["T1"] = T1
Xp = D["X"][:, [FI[f] for f in M[0]["panel"]]]; hp_ = row_hash(Xp); yb = D["y"]
g = pd.DataFrame({"h": hp_, "y": yb}).groupby("h")["y"].agg(["size", "mean"])
def sig3(a):
    a = np.nan_to_num(a, nan=-1.0); out = np.zeros_like(a); nz = a != 0
    mag = np.floor(np.log10(np.abs(a[nz]))); out[nz] = np.round(a[nz] / 10 ** mag, 2) * 10 ** mag; return out
hn = row_hash(sig3(Xp)); _, invn, cntn = np.unique(hn, return_inverse=True, return_counts=True)
RES["dups"] = dict(panel_exact_dup_rows=int((g["size"][g["size"] > 1]).sum()), panel_dup_sets=int((g["size"] > 1).sum()),
                   mixed_label_sets=int(((g["mean"] > 0) & (g["mean"] < 1)).sum()),
                   mixed_label_rows=int(g.loc[(g["mean"] > 0) & (g["mean"] < 1), "size"].sum()),
                   near_dup_rows=int((cntn[invn] > 1).sum()), n=len(yb),
                   cross_dropped={s_: int(M[s_]["n_cross_dup"]) for s_ in SEEDS},
                   source_total=int(tot.records.sum()), source_dup_within=int(tot.dup_within.sum()),
                   source_nonfinite=int(tot.nonfinite.sum()))
n = D["X"][:, FI["Number"]]
RES["window"] = pd.DataFrame({"cls": np.array(CLASSES)[D["cid"]], "w100": n == 100, "w10": n == 10}).groupby("cls").mean()
print("cohort done", RES["dups"])

# ============================================================== 2. clean performance
def boot_weights(gid, strata, B, seed=0):
    """Stratified cluster bootstrap: resample groups with replacement within class; returns B x n multiplicities."""
    rng = np.random.default_rng(seed); ug, ginv = np.unique(gid, return_inverse=True); gs = np.zeros(len(ug), int)
    gs[ginv] = strata; W = np.zeros((B, len(ug)), np.float32)
    for st in np.unique(gs):
        idx = np.flatnonzero(gs == st)
        for b in range(B): np.add.at(W[b], rng.choice(idx, len(idx)), 1)
    return W, ginv

clean = {};
for s in SEEDS:
    y = M[s]["y_te"]; cid = D["cid"][M[s]["idx_test"]]; wn = w_nat_class[cid]
    for m in M[s]["models"]:
        r = M[s]["models"][m]; p = P(s, m)
        clean[s, m] = clean_metrics(y, p, r["t"])
        clean[s, m, "nat"] = clean_metrics(y, p, r["t"], w=wn)
        clean[s, m, "fpr5"] = clean_metrics(y, p, r["t5"], full=False)
        tf = f1_threshold(P(s, m, "vs"), M[s]["y_vs"]); clean[s, m, "f1thr"] = dict(clean_metrics(y, p, tf, full=False), t=tf)
        for kind in ("none", "platt", "isotonic"):
            pk = r["P_te"][kind].astype(np.float64)
            clean[s, m, "cal", kind] = dict(brier=float(np.mean((pk - y) ** 2)), ece=ece_score(pk, y))
RES["clean"] = clean
KEYS = ["recall", "fpr", "specificity", "macro_f1", "bal_acc", "mcc", "auroc", "auprc", "brier", "ece", "cal_slope", "cal_intercept"]
RES["clean_seed"] = {m: {k: msd([clean[s, m][k] for s in SEEDS]) for k in KEYS} for m in M[0]["models"]}
# cluster bootstrap on the principal split (seed 0)
s = 0; y = M[s]["y_te"]; it = M[s]["idx_test"]; cid = D["cid"][it]; gid = D["gid"][it]
B1, B2 = 1000, 200; W, ginv = boot_weights(gid, cid, B1, seed=11); G = W.shape[1]
def gsum(v): return np.bincount(ginv, weights=v, minlength=G)
boot = {}
for m in MAIN6:
    p = P(s, m); t = M[s]["models"][m]["t"]; pred = p >= t; yb_ = y == 1
    cc = {k: W @ gsum(v.astype(float)) for k, v in dict(TP=yb_ & pred, FN=yb_ & ~pred, FP=~yb_ & pred, TN=~yb_ & ~pred).items()}
    bm = pd.DataFrame([from_conf({k: cc[k][b] for k in cc}) for b in range(B1)])
    bm["brier"] = (W @ gsum((p - y) ** 2)) / (W @ gsum(np.ones(len(y))))
    wrec = W[:B2][:, ginv]
    bm.loc[:B2 - 1, "auroc"] = [skm.roc_auc_score(y, p, sample_weight=wrec[b]) for b in range(B2)]
    bm.loc[:B2 - 1, "auprc"] = [skm.average_precision_score(y, p, sample_weight=wrec[b]) for b in range(B2)]
    bm.loc[:B2 - 1, "ece"] = [ece_score(p, y, w=wrec[b]) for b in range(B2)]
    boot[m] = bm; print("bootstrap", m, flush=True)
RES["clean_ci"] = {m: {k: (float(clean[0, m][k]), float(np.nanquantile(boot[m][k], .025)), float(np.nanquantile(boot[m][k], .975)))
                       for k in ["recall", "fpr", "specificity", "macro_f1", "bal_acc", "mcc", "auroc", "auprc", "brier", "ece"]} for m in MAIN6}
# paired comparisons among the four standard models + defended MLPs vs standard MLP, BH-adjusted
comp = []
pairs = list(itertools.combinations(STD4, 2)) + [("MLP-FGSM", "MLP"), ("MLP-PSCA", "MLP")]
for (a, b), k in itertools.product(pairs, ["recall", "macro_f1", "bal_acc", "mcc"]):
    d = (boot[a][k] - boot[b][k]).to_numpy(); pv = min(1.0, 2 * min((d <= 0).mean() + 1 / len(d), (d >= 0).mean() + 1 / len(d)))
    comp.append(dict(a=a, b=b, metric=k, diff=clean[0, a][k] - clean[0, b][k], lo=np.quantile(d, .025), hi=np.quantile(d, .975), p=pv))
comp = pd.DataFrame(comp); o = np.argsort(comp.p.values); mtests = len(comp)
adj = np.minimum.accumulate((comp.p.values[o] * mtests / (np.arange(mtests) + 1))[::-1])[::-1]; q = np.empty(mtests); q[o] = np.minimum(adj, 1)
comp["q_bh"] = q; comp.to_csv(os.path.join(TAB_DIR, "S_paired_comparisons_BH.csv"), index=False); RES["comp"] = comp
# per-class recall and reliability data
pc = {}
for m in MAIN6:
    for c in range(len(CLASSES)):
        if c == BENIGN_ID: continue
        pc[m, CLASSES[c]] = msd([np.mean(P(s_, m)[D["cid"][M[s_]["idx_test"]] == c] >= M[s_]["models"][m]["t"]) for s_ in SEEDS])
RES["per_class_recall"] = pc
rel = {}
for m in MAIN6:
    for kind in ("none", M[0]["models"][m]["chosen"]):
        p = M[0]["models"][m]["P_te"][kind].astype(np.float64); b = np.minimum((p * 10).astype(int), 9)
        rel[m, kind] = [(float(p[b == k].mean()), float(y[b == k].mean()), int((b == k).sum())) for k in range(10) if (b == k).any()]
RES["reliability"] = rel
RES["roc"] = {m: skm.roc_curve(y, P(0, m)) [:2] for m in MAIN6}; RES["pr"] = {m: skm.precision_recall_curve(y, P(0, m))[:2] for m in MAIN6}
RES["prevalence_test"] = float(y.mean())
print("clean done"); print(pd.DataFrame({m: {k: round(v[0], 4) for k, v in RES["clean_seed"][m].items()} for m in MAIN6}).T.to_string())

# ============================================================== 3. adversarial robustness
adv = {}
def wasr(succ, det, w): return float((w * succ * det).sum() / max((w * det).sum(), 1e-12))
for s in SEEDS:
    A = M[s]["attack"]; w = A["w"]; samp = A["samp"]; y = M[s]["y_te"]; fam_s = FAM_ID[A["cid"]]
    for m in MLPS:
        t = M[s]["models"][m]["t"]; det = P(s, m)[samp] >= t; rec = clean[s, m]["recall"]
        for eps in EPSILONS:
            adv[s, m, "FGSM", eps] = wasr(A["fgsm"][m, eps] < t, det, w)
            adv[s, m, "PGD", eps] = wasr(A["pgd"][m, eps] < t, det, w)
            adv[s, m, "PGD1", eps] = wasr(A["pgd_first"][m, eps] < t, det, w)
            sv = (A["pgd"][m, eps] < t) & det
            adv[s, m, "PGD_valid", eps] = float(A["pgd_valid"][m, eps]["valid"][sv].mean()) if sv.any() else np.nan
            adv[s, m, "PGD_viol", eps] = {k: v for k, v in A["pgd_valid"][m, eps].items() if k != "valid"}
            sv = (A["fgsm"][m, eps] < t) & det
            adv[s, m, "FGSM_valid", eps] = float(A["fgsm_valid"][m, eps][sv].mean()) if sv.any() else np.nan
            for k in K_BUDGETS:
                o = A["psca"][m, eps, k]; su = o["success"] & det
                adv[s, m, "PSCA", eps, k] = wasr(o["success"], det, w)
                adv[s, m, "PSCA_detail", eps, k] = dict(
                    cost_expert=float(np.median(o["cost_expert"][su])) if su.any() else np.nan,
                    cost_equal=float(np.median(o["cost_equal"][su])) if su.any() else np.nan,
                    l0_base=float(o["l0_base"][su].mean()) if su.any() else np.nan, l0_all=float(o["l0_all"][su].mean()) if su.any() else np.nan,
                    l1=float(o["l1"][su].mean()) if su.any() else np.nan, linf=float(o["linf"][su].mean()) if su.any() else np.nan,
                    reject_rate=o["n_invalid"] / max(o["n_cand"], 1), valid_final=float(o["valid_best"].mean()),
                    asr_conf=wasr(o["p_best"] < t, det, w))
                for f in range(1, 8):
                    mf = fam_s == f
                    adv[s, m, "PSCA_fam", eps, k, FAMILIES[f - 1]] = wasr(o["success"][mf], det[mf], w[mf]) if (det & mf).any() else np.nan
        c0 = confusion(y, P(s, m) >= t)
        for key, a in [("PSCA", adv[s, m, "PSCA", 0.10, 8]), ("PGD", adv[s, m, "PGD", 0.10]), ("FGSM", adv[s, m, "FGSM", 0.10])]:
            c1 = dict(c0, TP=c0["TP"] * (1 - a), FN=c0["FN"] + c0["TP"] * a); r1 = from_conf(c1)
            adv[s, m, "robust", key] = dict(recall=r1["recall"], macro_f1=r1["macro_f1"], rel_deg=1 - r1["recall"] / max(rec, 1e-12))
    for tgt in ["LR", "DT", "RF", "MLP-FGSM", "MLP-PSCA"]:            # transfer from the standard MLP
        t = M[s]["models"][tgt]["t"]; det = (P(s, tgt)[samp] >= t); dets = det & (P(s, "MLP")[samp] >= M[s]["models"]["MLP"]["t"])
        for eps in EPSILONS:
            adv[s, tgt, "PGD_transfer", eps] = wasr(A["pgd_transfer"][tgt, eps] < t, det, w)
            for k in K_BUDGETS:
                adv[s, tgt, "PSCA_transfer", eps, k] = wasr(A["transfer"][tgt, eps, k]["p_best"] < t, det, w)
                src_ok = A["psca"]["MLP", eps, k]["success"]
                adv[s, tgt, "PSCA_transfer_cond", eps, k] = wasr(A["transfer"][tgt, eps, k]["p_mc"] < t, dets & src_ok, w)
    for m in ["LR", "DT", "RF"]:                                      # direct query-access constrained attack
        t = M[s]["models"][m]["t"]; det = P(s, m)[samp] >= t; c0 = confusion(y, P(s, m) >= t)
        for (eps, k), o in [(kk[1:], vv) for kk, vv in A["cs"].items() if kk[0] == m]:
            adv[s, m, "PSCA", eps, k] = wasr(o["success"], det, w)
            su = o["success"] & det
            adv[s, m, "PSCA_detail", eps, k] = dict(cost_expert=float(np.median(o["cost_expert"][su])) if su.any() else np.nan,
                                                    cost_equal=float(np.median(o["cost_equal"][su])) if su.any() else np.nan,
                                                    l0_base=float(o["l0_base"][su].mean()) if su.any() else np.nan,
                                                    asr_conf=wasr(o["p_best"] < t, det, w), reject_rate=o["n_invalid"] / max(o["n_cand"], 1))
        for eps in EPSILONS:                                           # attacker uses the better of transfer and query access
            adv[s, m, "PSCA_union", eps, 8] = wasr(A["cs"][m, eps, 8]["success"] | (A["transfer"][m, eps, 8]["p_best"] < t), det, w)
        a = adv[s, m, "PSCA_union", 0.10, 8]; c1 = dict(c0, TP=c0["TP"] * (1 - a), FN=c0["FN"] + c0["TP"] * a); r1 = from_conf(c1)
        adv[s, m, "robust", "PSCA"] = dict(recall=r1["recall"], macro_f1=r1["macro_f1"], rel_deg=1 - r1["recall"] / max(clean[s, m]["recall"], 1e-12))
RES["adv"] = adv
def A_(m, *key): return msd([adv[(s_, m) + key] for s_ in SEEDS])
RES["A_"] = {k[1:]: msd([adv[(s_,) + k[1:]] for s_ in SEEDS]) for k in adv if k[0] == 0 and not isinstance(adv[k], dict)}
# cluster-bootstrap CI for headline ASRs (principal split)
A = M[0]["attack"]; samp = A["samp"]; w = A["w"]; g_s = D["gid"][M[0]["idx_test"]][samp]; Wb, gi = boot_weights(g_s, A["cid"], 1000, seed=5)
def ci_asr(succ, det):
    num = Wb @ np.bincount(gi, weights=w * succ * det, minlength=Wb.shape[1]); den = Wb @ np.bincount(gi, weights=w * det, minlength=Wb.shape[1])
    v = num / np.maximum(den, 1e-12); return float(np.quantile(v, .025)), float(np.quantile(v, .975))
ci = {}
for m in MLPS:
    t = M[0]["models"][m]["t"]; det = P(0, m)[samp] >= t
    for eps in EPSILONS:
        ci[m, "FGSM", eps] = ci_asr(A["fgsm"][m, eps] < t, det); ci[m, "PGD", eps] = ci_asr(A["pgd"][m, eps] < t, det)
        for k in K_BUDGETS: ci[m, "PSCA", eps, k] = ci_asr(A["psca"][m, eps, k]["success"], det)
for m in ["LR", "DT", "RF"]:
    t = M[0]["models"][m]["t"]; det = P(0, m)[samp] >= t
    for (mm, eps, k), o in A["cs"].items():
        if mm == m: ci[m, "PSCA", eps, k] = ci_asr(o["success"], det)
RES["adv_ci"] = ci
# paired difference PGD - PSCA (overestimation by unconstrained attack), principal split
t = M[0]["models"]["MLP"]["t"]; det = P(0, "MLP")[samp] >= t; over = {}
for eps in EPSILONS:
    a = (A["pgd"]["MLP", eps] < t).astype(float); b = A["psca"]["MLP", eps, 8]["success"].astype(float)
    den = Wb @ np.bincount(gi, weights=w * det, minlength=Wb.shape[1])
    dd = (Wb @ np.bincount(gi, weights=w * (a - b) * det, minlength=Wb.shape[1])) / den
    over[eps] = (wasr(a, det, w) - wasr(b, det, w), float(np.quantile(dd, .025)), float(np.quantile(dd, .975)))
RES["overestimation"] = over
# gradient-masking diagnostics
gm = {}
for m in MLPS:
    f = [A_(m, "FGSM", e)[0] for e in EPSILONS]; p_ = [A_(m, "PGD", e)[0] for e in EPSILONS]; p1 = [A_(m, "PGD1", e)[0] for e in EPSILONS]
    gm[m] = dict(pgd_ge_fgsm=bool(all(a >= b - 1e-9 for a, b in zip(p_, f))), monotone_pgd=bool(all(np.diff(p_) >= -1e-9)),
                 monotone_fgsm=bool(all(np.diff(f) >= -1e-9)), restart_gain=[a - b for a, b in zip(p_, p1)], fgsm=f, pgd=p_, pgd1=p1)
RES["grad_mask"] = gm
print("adversarial done")
for m in MLPS: print(m, "FGSM", np.round(gm[m]["fgsm"], 3), "PGD", np.round(gm[m]["pgd"], 3), "PSCA k8", [round(A_(m, "PSCA", e, 8)[0], 3) for e in EPSILONS])
for m in ["LR", "DT", "RF"]: print(m, "CS k8", [round(A_(m, "PSCA", e, 8)[0], 3) for e in EPSILONS], "transfer", [round(A_(m, "PSCA_transfer", e, 8)[0], 3) for e in EPSILONS])

# GEE (linear-probability, cluster-robust) for trends across perturbation budgets
try:
    import statsmodels.api as sm, statsmodels.formula.api as smf
    rows = []
    for s in SEEDS:
        A = M[s]["attack"]; samp = A["samp"]; rng = np.random.default_rng(s)
        det = np.all([P(s, m)[samp] >= M[s]["models"][m]["t"] for m in MLPS], 0); idx = np.flatnonzero(det)
        idx = rng.choice(idx, min(len(idx), 4000), replace=False)
        for m in MLPS:
            t = M[s]["models"][m]["t"]
            for eps in EPSILONS:
                for meth, su in [("FGSM", A["fgsm"][m, eps] < t), ("PGD", A["pgd"][m, eps] < t), ("PSCA", A["psca"][m, eps, 8]["success"])]:
                    rows.append(pd.DataFrame({"y": su[idx].astype(float), "rec": s * 10**6 + idx, "seed": s, "defense": m, "method": meth,
                                              "leps": np.log2(eps / 0.01)}))
    gd = pd.concat(rows, ignore_index=True)
    gee = smf.gee("y ~ leps * C(method, Treatment('PSCA')) * C(defense, Treatment('MLP'))", "rec", gd,
                  family=sm.families.Gaussian(), cov_struct=sm.cov_struct.Independence()).fit()
    gt = pd.DataFrame({"coef": gee.params, "se": gee.bse, "lo": gee.conf_int()[0], "hi": gee.conf_int()[1], "p": gee.pvalues})
    gt.to_csv(os.path.join(TAB_DIR, "S_GEE_budget_trend.csv")); RES["gee"] = gt; RES["gee_n"] = (len(gd), gd.rec.nunique())
    print(gt.round(4).to_string())
except Exception as e:
    RES["gee"] = None; print("GEE failed:", repr(e))

# ============================================================== 4. leave-one-family-out
lofo = {}
for s in SEEDS:
    it = L[s]["idx_test"]; fam_te = D["fam"][it]; y = (fam_te > 0).astype(int); gid_te = D["gid"][it]
    for fi, F in enumerate(FAMILIES, start=1):
        for m in MAIN6:
            r = L[s]["fam"][F]["res"][m]; p = r["P_te"].astype(np.float64); t = r["t"]; tau = r["tau"][0.90]
            held, ben, known = fam_te == fi, fam_te == 0, (fam_te > 0) & (fam_te != fi)
            u = uncertainty(p, t); hb = held | ben
            d = dict(held_recall=float((p[held] >= t).mean()), known_recall=float((p[known] >= t).mean()), fpr=float((p[ben] >= t).mean()),
                     held_auprc=float(skm.average_precision_score(y[hb], p[hb])), held_auroc=float(skm.roc_auc_score(y[hb], p[hb])),
                     u_held=float(u[held].mean()), u_known=float(u[known].mean()), u_ben=float(u[ben].mean()),
                     defer_held=float((u[held] > tau).mean()), defer_known=float((u[known] > tau).mean()), defer_ben=float((u[ben] > tau).mean()),
                     recall_drop=float(clean[s, m]["recall"]))
            for cov in COVERAGES:
                sm_ = selective_metrics(y[hb], p[hb], t, r["tau"][cov]); d[f"sel{int(cov*100)}"] = sm_
            d["sel_all"] = selective_metrics(y, p, t, tau); d["rc"] = risk_coverage(y[hb], p[hb], t)
            st = r["stress"]; sp = L[s]["fam"][F]["samp"]; det = p[sp] >= t
            d["stress_asr"] = float(st["success"][det].mean()) if det.any() else np.nan
            d["stress_n_det"] = int(det.sum())
            # combined stress with abstention: withheld-family sample (adversarial if detected) + clean benign
            pa = np.where(det, st["p_best"], p[sp]).astype(np.float64)
            pc_ = np.concatenate([pa, p[ben]]); yc = np.concatenate([np.ones(len(pa)), np.zeros(ben.sum())]).astype(int)
            wc = np.concatenate([np.full(len(pa), held.sum() / len(pa)), np.ones(ben.sum())])
            d["stress_sel"] = selective_metrics(yc, pc_, t, tau, w=wc); d["stress_fn_noabst"] = float((pa < t).mean())
            pm = np.where(det, st["p_mc"], p[sp]).astype(np.float64)
            d["stress_sel_mc"] = selective_metrics(yc, np.concatenate([pm, p[ben]]), t, tau, w=wc)
            lofo[s, F, m] = d
RES["lofo"] = lofo
RES["lofo_macro"] = {m: {k: msd([np.mean([lofo[s, F, m][k] for F in FAMILIES]) for s in SEEDS])
                         for k in ["held_recall", "known_recall", "fpr", "held_auprc", "u_held", "u_known", "u_ben", "defer_held", "defer_ben", "stress_asr"]}
                     for m in MAIN6}
RES["lofo_fam"] = {(m, F): {k: msd([lofo[s, F, m][k] for s in SEEDS]) for k in ["held_recall", "known_recall", "fpr", "held_auprc", "defer_held", "defer_ben", "stress_asr", "u_held"]}
                   for m in MAIN6 for F in FAMILIES}
# family-level cluster bootstrap CI for held-out recall (principal split)
it = L[0]["idx_test"]; fam_te = D["fam"][it]; gid_te = D["gid"][it]; lci = {}
for fi, F in enumerate(FAMILIES, start=1):
    held = fam_te == fi; Wf, gif = boot_weights(gid_te[held], D["cid"][it][held], 1000, seed=fi)
    for m in MAIN6:
        r = L[0]["fam"][F]["res"][m]; hit = (r["P_te"][held] >= r["t"]).astype(float)
        v = (Wf @ np.bincount(gif, weights=hit, minlength=Wf.shape[1])) / (Wf @ np.bincount(gif, minlength=Wf.shape[1]))
        lci[m, F] = (float(hit.mean()), float(np.quantile(v, .025)), float(np.quantile(v, .975)))
RES["lofo_ci"] = lci
print("LOFO done"); print(pd.DataFrame({m: {F: round(RES["lofo_fam"][m, F]["held_recall"][0], 3) for F in FAMILIES} for m in MAIN6}).T.to_string())

# ============================================================== 5. selective classification
sel = {}
def adv_set(s, m, p_adv):
    """Benign test records (clean) + sampled malicious records, adversarial where initially detected."""
    A = M[s]["attack"]; samp = A["samp"]; y = M[s]["y_te"]; p = P(s, m); t = M[s]["models"][m]["t"]; det = p[samp] >= t
    pa = np.where(det, p_adv, p[samp]); ben = y == 0
    return (np.concatenate([np.ones(len(samp)), np.zeros(ben.sum())]).astype(int), np.concatenate([pa, p[ben]]).astype(np.float64),
            np.concatenate([A["w"], np.ones(ben.sum())]))
for s in SEEDS:
    y = M[s]["y_te"]; A = M[s]["attack"]
    for m in MAIN6:
        r = M[s]["models"][m]; p = P(s, m); t = r["t"]; pv = P(s, m, "vs"); yv = M[s]["y_vs"]
        conds = {"clean": (y, p, None)}
        if m in MLPS:
            conds["PGD"] = adv_set(s, m, A["pgd"][m, 0.10])
            conds["PSCA_mc"] = adv_set(s, m, A["psca"][m, 0.10, 8]["p_mc"]); conds["PSCA_conf"] = adv_set(s, m, A["psca"][m, 0.10, 8]["p_best"])
        else:
            conds["PSCA_mc"] = adv_set(s, m, A["cs"][m, 0.10, 8]["p_mc"])
            conds["PSCA_conf"] = adv_set(s, m, np.minimum(A["cs"][m, 0.10, 8]["p_best"], A["transfer"][m, 0.10, 8]["p_best"]))
            conds["transfer"] = adv_set(s, m, A["transfer"][m, 0.10, 8]["p_best"])
        if m != "MLP" and m in MLPS: conds["transfer"] = adv_set(s, m, A["transfer"][m, 0.10, 8]["p_best"])
        ub = uncertainty(pv, t)[yv == 0]; tau_b = float(np.quantile(ub, 0.95, method="higher"))      # benign deferral burden <= 5 %
        inb, ina = conformal_sets(pv, yv, p)
        for cn, (yy, pp, ww) in conds.items():
            base = from_conf(confusion(yy, pp >= t, ww))
            for cov in COVERAGES: sel[s, m, cn, cov] = dict(selective_metrics(yy, pp, t, r["tau"][cov], ww), fn_noabst=1 - base["recall"], macro_f1_noabst=base["macro_f1"])
            sel[s, m, cn, "benign5"] = dict(selective_metrics(yy, pp, t, tau_b, ww), fn_noabst=1 - base["recall"])
            g_, rk, aurc = risk_coverage(yy, pp, t, ww); sel[s, m, cn, "rc"] = (g_, rk, aurc)
            cb, ca = conformal_sets(pv, yv, pp); single = cb ^ ca; ww_ = np.ones(len(yy)) if ww is None else ww
            acc_att = single & ca; acc_ben = single & cb; yb_ = yy == 1
            sel[s, m, cn, "conformal"] = dict(coverage=float(ww_[single].sum() / ww_.sum()),
                                              fn_risk=float(ww_[acc_ben & yb_].sum() / max(ww_[single & yb_].sum(), 1e-12)),
                                              attack_deferral=float(ww_[~single & yb_].sum() / ww_[yb_].sum()),
                                              benign_deferral=float(ww_[~single & ~yb_].sum() / ww_[~yb_].sum()),
                                              empty=float(ww_[~cb & ~ca].sum() / ww_.sum()), both=float(ww_[cb & ca].sum() / ww_.sum()),
                                              class_cov_benign=float(ww_[cb & ~yb_].sum() / ww_[~yb_].sum()), class_cov_attack=float(ww_[ca & yb_].sum() / ww_[yb_].sum()))
        # unseen-family and combined-stress conditions (macro-average over the seven experiments)
        for cov in COVERAGES:
            k = f"sel{int(cov*100)}"
            d = {q: float(np.mean([lofo[s, F, m][k][q] for F in FAMILIES])) for q in lofo[s, FAMILIES[0], m][k]}
            d["fn_noabst"] = float(np.mean([1 - lofo[s, F, m]["held_recall"] for F in FAMILIES])); sel[s, m, "LOFO", cov] = d
        d = {q: float(np.mean([lofo[s, F, m]["stress_sel"][q] for F in FAMILIES])) for q in lofo[s, FAMILIES[0], m]["stress_sel"]}
        d["fn_noabst"] = float(np.mean([lofo[s, F, m]["stress_fn_noabst"] for F in FAMILIES])); sel[s, m, "LOFO+PSCA", 0.90] = d
        sel[s, m, "LOFO", "rc"] = (lofo[s, FAMILIES[0], m]["rc"][0], np.mean([lofo[s, F, m]["rc"][1] for F in FAMILIES], 0),
                                    float(np.mean([lofo[s, F, m]["rc"][2] for F in FAMILIES])))
RES["sel"] = sel
def S_(m, cn, cov, k): return msd([sel[s_, m, cn, cov][k] for s_ in SEEDS])
RES["sel_seed"] = {(m, cn, cov): {k: S_(m, cn, cov, k) for k in sel[0, m, cn, cov]} for (s_, m, cn, cov) in sel if s_ == 0 and cov != "rc"}
print("selective done")
for m in MAIN6:
    print(m, {cn: (round(S_(m, cn, 0.90, "fn_noabst")[0], 3), round(S_(m, cn, 0.90, "fn_risk")[0], 3), round(S_(m, cn, 0.90, "coverage")[0], 3))
              for cn in ["clean", "PSCA_mc", "PSCA_conf", "LOFO", "LOFO+PSCA"]})

# ============================================================== 6. resources, eligibility, selection rule
rj = json.load(open(os.path.join(CACHE, "resources.json")))      # isolated single-thread measurements (principal split)
res = {}
for m in MAIN6:
    d = {k: msd([M[s]["models"][m][k] for s in SEEDS]) for k in ["size_mb", "train_time"]}
    d.update({k: (rj[m][k], 0.0) for k in rj[m] if k != "peak_rss"})
    d["contended"] = {k: msd([M[s]["models"][m][k] for s in SEEDS]) for k in ["lat1_med", "lat1_p95", "lat128_med"]}
    d["peak_rss"] = rj[m]["peak_rss"]; d["rss_baseline"] = rj["baseline"]["peak_rss"]
    d["fpr_test"] = RES["clean_seed"][m]["fpr"]; d["chosen"] = [M[s]["models"][m]["chosen"] for s in SEEDS]
    d["eligible_resource"] = bool(d["size_mb"][0] <= SIZE_CEIL_MB and d["lat1_med"][0] <= LAT_CEIL_MS)
    worst = {cn: S_(m, cn, 0.90, "fn_risk")[0] for cn in ["PSCA_conf", "LOFO"]}
    d["worst_fn_risk"] = max(worst.values()); d["worst_cond"] = max(worst, key=worst.get); d["worst_detail"] = worst
    d["min_cov"] = min(S_(m, cn, 0.90, "coverage")[0] for cn in ["PSCA_conf", "LOFO"])
    res[m] = d
objs = lambda m: np.array([res[m]["worst_fn_risk"], res[m]["lat1_med"][0], res[m]["size_mb"][0], -RES["clean_seed"][m]["recall"][0]])
for m in MAIN6: res[m]["pareto"] = not any(np.all(objs(o) <= objs(m)) and np.any(objs(o) < objs(m)) for o in MAIN6 if o != m)
RES["resources"] = res; RES["HP"] = M[0]["HP"]
print({m: (round(res[m]["worst_fn_risk"], 3), res[m]["worst_cond"], res[m]["pareto"], res[m]["eligible_resource"]) for m in MAIN6})

# ============================================================== 7. sensitivity analyses
sens = {}
for tag in SN[0]["variants"]:
    for m in SN[0]["variants"][tag]["models"]:
        sens[tag, m] = {k: msd([SN[s]["variants"][tag]["models"][m]["metrics"][k] for s in SEEDS]) for k in ["recall", "fpr", "macro_f1", "bal_acc", "auroc", "auprc", "mcc"]}
for m in STD4:
    sens["primary", m] = {k: RES["clean_seed"][m][k] for k in ["recall", "fpr", "macro_f1", "bal_acc", "auroc", "auprc", "mcc"]}
    sens["class_weighted", m] = {k: RES["clean_seed"][m + "-bal"][k] for k in ["recall", "fpr", "macro_f1", "bal_acc", "auroc", "auprc", "mcc"]}
    sens["natural_prevalence", m] = {k: msd([clean[s, m, "nat"][k] for s in SEEDS]) for k in ["recall", "fpr", "macro_f1", "bal_acc", "auroc", "auprc", "mcc"]}
    sens["fpr5_threshold", m] = {k: msd([clean[s, m, "fpr5"][k] for s in SEEDS]) for k in ["recall", "fpr", "macro_f1", "bal_acc", "mcc"]}
    sens["f1_threshold", m] = {k: msd([clean[s, m, "f1thr"][k] for s in SEEDS]) for k in ["recall", "fpr", "macro_f1", "bal_acc", "mcc"]}
    for kind in ("none", "platt", "isotonic"):
        sens["cal_" + kind, m] = {k: msd([clean[s, m, "cal", kind][k] for s in SEEDS]) for k in ["brier", "ece"]}
RES["sens"] = sens; RES["sens_n"] = {tag: SN[0]["variants"][tag]["n"] for tag in SN[0]["variants"]}
rows = [dict(analysis=tag, model=m, **{f"{k}_mean": v[0] for k, v in d.items()}, **{f"{k}_sd": v[1] for k, v in d.items()}) for (tag, m), d in sens.items()]
pd.DataFrame(rows).to_csv(os.path.join(TAB_DIR, "S_sensitivity_analyses.csv"), index=False)
mc = {m: dict(macro_f1=msd([skm.f1_score(SN[s]["multiclass"]["y"], SN[s]["multiclass"]["pred"][m], average="macro") for s in SEEDS]),
              accuracy=msd([skm.accuracy_score(SN[s]["multiclass"]["y"], SN[s]["multiclass"]["pred"][m]) for s in SEEDS]),
              bal_acc=msd([skm.balanced_accuracy_score(SN[s]["multiclass"]["y"], SN[s]["multiclass"]["pred"][m]) for s in SEEDS])) for m in STD4}
best_mc = max(mc, key=lambda m: mc[m]["macro_f1"][0])
RES["multiclass"] = mc; RES["multiclass_best"] = best_mc
RES["multiclass_cm"] = skm.confusion_matrix(SN[0]["multiclass"]["y"], SN[0]["multiclass"]["pred"][best_mc], labels=range(8), normalize="true")
print("sensitivity done"); print(pd.DataFrame({k: {kk: round(v[0], 4) for kk, v in d.items()} for k, d in sens.items() if "recall" in d}).T.to_string())
print("multiclass", {m: round(v["macro_f1"][0], 4) for m, v in mc.items()})

# ============================================================== 8. exploratory robustness vs unseen-family recall
pts = [dict(model=m, seed=s, robust_recall=adv[s, m, "robust", "PSCA"]["recall"], asr=adv[s, m, "PSCA" if m in MLPS else "PSCA_union", 0.10, 8],
            lofo_recall=float(np.mean([lofo[s, F, m]["held_recall"] for F in FAMILIES]))) for m in MAIN6 for s in SEEDS]
pts = pd.DataFrame(pts); rho = stats.spearmanr(pts.robust_recall, pts.lofo_recall).statistic; rng = np.random.default_rng(3); bs = []
for _ in range(5000):
    ss = rng.choice(SEEDS, len(SEEDS)); q = pd.concat([pts[pts.seed == a] for a in ss])
    bs.append(stats.spearmanr(q.robust_recall, q.lofo_recall).statistic)
rho2 = stats.spearmanr(1 - pts.asr, pts.lofo_recall).statistic
RES["spearman"] = dict(rho=float(rho), lo=float(np.nanquantile(bs, .025)), hi=float(np.nanquantile(bs, .975)), points=pts, rho_asr=float(rho2), n=len(pts))
print("spearman", RES["spearman"]["rho"], RES["spearman"]["lo"], RES["spearman"]["hi"])
pickle.dump(RES, open(os.path.join(CACHE, "results.pkl"), "wb"), protocol=4)
print("results saved")
