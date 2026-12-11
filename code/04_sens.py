"""Step 4 - sensitivity / ablation refits for one seed: row-level random split, duplicate handling, leakage-prone
window-size predictors, log-scaling, and the exploratory multiclass (attack-family) task."""
import os, sys, json, time, pickle
import numpy as np, torch
from sklearn import metrics as skm
from lib import *

seed = int(sys.argv[1]); FAST = os.environ.get("IDS_FAST") == "1"
t00 = time.time()
def log(*a): print(f"[sens s{seed} {time.time()-t00:6.0f}s]", *a, flush=True)
D = load_cohort(); panel = json.load(open(os.path.join(CACHE, "panel.json"))); pidx = [FI[f] for f in panel]
HP = json.load(open(os.path.join(CACHE, "hp.json")))
for k in ("LR", "DT", "RF"):
    cw = HP[k].get("class_weight")
    if isinstance(cw, dict): HP[k]["class_weight"] = {int(a): b for a, b in cw.items()}
y = D["y"].astype(int); out = dict(seed=seed, variants={})


def run(tag, part, cols, prep_cls=Prep, kinds=("LR", "DT", "RF", "MLP")):
    if FAST:
        r0 = np.random.default_rng(0); part = part.copy(); part[(r0.random(len(part)) > 0.15)] = -1
    X = D["X"][:, cols]; prep = prep_cls().fit(X[part == 0])
    S = {k: prep.transform(X[part == c]) for k, c in zip(["tr", "cf", "vs", "te"], range(4))}
    Y = {k: y[part == c] for k, c in zip(["tr", "cf", "vs", "te"], range(4))}
    Xva = np.concatenate([S["cf"], S["vs"]]); yva = np.concatenate([Y["cf"], Y["vs"]])
    res = dict(n={k: len(v) for k, v in Y.items()}, idx_test=np.flatnonzero(part == 3), models={})
    for kind in kinds:
        m = fit_model(kind, HP[kind], S["tr"], Y["tr"], Xva, yva, seed)
        s = {k: m.score(S[k]) for k in ("cf", "vs", "te")}
        cals = {"platt": Calibrator("platt").fit(s["cf"], Y["cf"]), "isotonic": Calibrator("isotonic").fit(s["cf"], Y["cf"])}
        br = {k: float(np.mean((c(s["vs"]) - Y["vs"]) ** 2)) for k, c in cals.items()}
        cal = cals["platt" if br["platt"] <= br["isotonic"] else "isotonic"]
        t = fpr_threshold(cal(s["vs"]), Y["vs"], FPR_PRIMARY); p = cal(s["te"])
        res["models"][kind] = dict(t=t, P_te=p.astype(np.float32), metrics=clean_metrics(Y["te"], p, t))
        mm = res["models"][kind]["metrics"]
        log(tag, kind, f"recall={mm['recall']:.4f} fpr={mm['fpr']:.4f} F1={mm['macro_f1']:.4f} AUROC={mm['auroc']:.4f}")
    out["variants"][tag] = res


leak_names = [f for f in FEATURES if f in panel or f in LEAK]; lidx = [FI[f] for f in leak_names]
run("random_split_dup_retained", make_split(D, seed, mode="random", dup="retained", panel_idx=pidx)[0], pidx)
run("group_dup_retained", make_split(D, seed, dup="retained", panel_idx=pidx)[0], pidx)
run("group_dup_removed", make_split(D, seed, dup="removed", panel_idx=pidx)[0], pidx)
run("group_leak_panel", make_split(D, seed, panel_idx=lidx)[0], lidx)
run("group_log_scaling", make_split(D, seed, panel_idx=pidx)[0], pidx, prep_cls=LogPrep, kinds=("LR", "MLP"))

# ---- exploratory multiclass task: benign + seven attack families
part, _ = make_split(D, seed, panel_idx=pidx)
if FAST:
    r0 = np.random.default_rng(0); part[(r0.random(len(part)) > 0.15)] = -1
X = D["X"][:, pidx]; prep = Prep().fit(X[part == 0]); f = D["fam"]
Str, Ste, Sva = prep.transform(X[part == 0]), prep.transform(X[part == 3]), prep.transform(X[(part == 1) | (part == 2)])
ytr, yte, yva = f[part == 0], f[part == 3], f[(part == 1) | (part == 2)]
mc = {}
est = {"LR": LogisticRegression(C=HP["LR"]["C"], max_iter=300).fit(Str, ytr),
       "DT": DecisionTreeClassifier(max_depth=HP["DT"]["max_depth"], min_samples_leaf=HP["DT"]["min_samples_leaf"],
                                    ccp_alpha=HP["DT"].get("ccp_alpha", 0.0), random_state=seed).fit(Str, ytr),
       "RF": RandomForestClassifier(n_estimators=HP["RF"]["n_estimators"], max_depth=HP["RF"]["max_depth"],
                                    max_features=HP["RF"]["max_features"], n_jobs=THREADS, random_state=seed).fit(Str, ytr)}
for k, e in est.items(): mc[k] = e.predict(Ste)
net = train_mlp(Str, ytr, Sva, yva, hidden=tuple(HP["MLP"]["hidden"]), dropout=HP["MLP"]["dropout"], wd=HP["MLP"]["wd"], seed=seed, out=8)
with torch.no_grad(): mc["MLP"] = net(torch.as_tensor(Ste)).argmax(1).numpy()
out["multiclass"] = dict(y=yte, pred=mc, idx_test=np.flatnonzero(part == 3))
for k, p in mc.items(): log("multiclass", k, f"macroF1={skm.f1_score(yte, p, average='macro'):.4f} acc={skm.accuracy_score(yte, p):.4f}")
pickle.dump(out, open(os.path.join(CACHE, f"sens_s{seed}{'_fast' if FAST else ''}.pkl"), "wb"), protocol=4)
log("saved")
