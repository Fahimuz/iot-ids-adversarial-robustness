"""Step 2 - principal benchmark for one seed: tuning (seed 0), six models, calibration, operating threshold,
abstention thresholds, unconstrained and protocol-semantic constrained attacks, transfer, resources."""
import os, sys, json, time, pickle, itertools
import numpy as np, pandas as pd, torch
from lib import *
from attacks import *

seed = int(sys.argv[1]); FAST = os.environ.get("IDS_FAST") == "1"
t00 = time.time()
def log(*a): print(f"[s{seed} {time.time()-t00:6.0f}s]", *a, flush=True)
D = load_cohort()
panel_file = os.path.join(CACHE, "panel.json")
if seed == 0 or not os.path.exists(panel_file):
    p0, _ = make_split(D, 0, dup="retained")
    panel, audit = select_panel(D, p0); audit.to_csv(os.path.join(TAB_DIR, "S_feature_eligibility.csv"), index=False)
    json.dump(panel, open(panel_file, "w"))
panel = json.load(open(panel_file)); pidx = [FI[f] for f in panel]
part, n_cross = make_split(D, seed, panel_idx=pidx)
if FAST:
    rng = np.random.default_rng(0); part[(rng.random(len(part)) > 0.15)] = -1
X = D["X"][:, pidx]; y = D["y"].astype(int); num = np.nan_to_num(D["X"][:, FI["Number"]], nan=10.0)
prep = Prep().fit(X[part == 0])
KEYS = ["tr", "cf", "vs", "te"]
S = {k: prep.transform(X[part == c]) for k, c in zip(KEYS, range(4))}
Y = {k: y[part == c] for k, c in zip(KEYS, range(4))}
NUM = {k: num[part == c] for k, c in zip(KEYS, range(4))}
Xva = np.concatenate([S["cf"], S["vs"]]); yva = np.concatenate([Y["cf"], Y["vs"]]); numva = np.concatenate([NUM["cf"], NUM["vs"]])
C = Contract(panel, prep)
if seed == 0: C.to_json(os.path.join(OUT_DIR, "feature_semantic_contract.json"))
ctx = dict(contract=C, num_tr=NUM["tr"], num_va=numva)
log("panel", len(panel), "sizes", {k: len(v) for k, v in Y.items()}, "dropped cross-partition duplicates", n_cross)


def lat_ms(model, n=300):
    torch.set_num_threads(1); x = S["te"][:2000]
    r = latency(lambda xb: model.score(xb), x, batch=1, n=n, warm=50); torch.set_num_threads(THREADS); return r[0]


def val_select(model):
    s = model.score(Xva); t = fpr_threshold(s, yva, FPR_PRIMARY)
    return from_conf(confusion(yva, s >= t))


# ------------------------------------------------------------------ hyper-parameter search (seed 0 only)
hp_file = os.path.join(CACHE, "hp.json")
if seed == 0 and not os.path.exists(hp_file):
    rows, HP = [], {}
    rs = np.random.default_rng(7); sub = rs.choice(len(Y["tr"]), min(250_000, len(Y["tr"])), replace=False)

    def consider(kind, hp, Xt=S["tr"], Yt=Y["tr"]):
        m = fit_model(kind, hp, Xt, Yt, Xva, yva, 0); v = val_select(m)
        size = m.size_bytes() / 2**20; lat = lat_ms(m)
        rows.append(dict(model=kind, hp=json.dumps(hp), val_macro_f1=v["macro_f1"], val_recall=v["recall"], val_fpr=v["fpr"],
                         size_mb=size, latency_ms=lat, eligible=bool(size <= SIZE_CEIL_MB and lat <= LAT_CEIL_MS)))
        log(kind, hp, f"F1={v['macro_f1']:.4f} rec={v['recall']:.4f} size={size:.3f}MB lat={lat:.3f}ms"); return m

    for Cc, cw in itertools.product([0.01, 0.1, 1, 10], [None, "balanced", {0: 2, 1: 1}, {0: 5, 1: 1}]):
        consider("LR", dict(C=Cc, class_weight=cw))
    for d, l in itertools.product([3, 5, 8, 12], [10, 50, 200]):
        consider("DT", dict(max_depth=d, min_samples_leaf=l))
    r = pd.DataFrame(rows); b = r[(r.model == "DT") & r.eligible].sort_values("val_macro_f1").iloc[-1]; hp = json.loads(b.hp)
    path = DecisionTreeClassifier(max_depth=hp["max_depth"], min_samples_leaf=hp["min_samples_leaf"], random_state=0
                                  ).cost_complexity_pruning_path(S["tr"][sub], Y["tr"][sub]).ccp_alphas
    for a in np.unique(np.quantile(path[path > 0], [.25, .5, .75, .9, .97])):
        consider("DT", dict(hp, ccp_alpha=float(a)))
    for n, d, mf in itertools.product([50, 100, 200], [6, 10, 14], ["sqrt", 0.5]):
        consider("RF", dict(n_estimators=n, max_depth=d, max_features=mf), S["tr"][sub], Y["tr"][sub])
    for h, dr, wd in itertools.product([(32, 16), (64, 32)], [0.0, 0.1], [1e-5, 1e-4]):
        consider("MLP", dict(hidden=h, dropout=dr, wd=wd))
    r = pd.DataFrame(rows)
    for kind in ["LR", "DT", "RF", "MLP"]:
        q = r[r.model == kind]; e = q[q.eligible]
        if len(e) == 0:                    # no configuration meets both ceilings: keep size-eligible best, flag it
            e = q[q.size_mb <= SIZE_CEIL_MB]; log("WARNING: no fully eligible configuration for", kind)
        HP[kind] = json.loads(e.sort_values("val_macro_f1").iloc[-1].hp)
    r["selected"] = [json.loads(h) == HP[m] for m, h in zip(r.model, r.hp)]
    r.to_csv(os.path.join(TAB_DIR, "S_hyperparameter_search.csv"), index=False)
    if not FAST: json.dump(HP, open(hp_file, "w"))
else:
    HP = json.load(open(hp_file))
if os.environ.get("IDS_HPONLY") == "1": sys.exit(0)
for k in ("LR", "DT", "RF"):
    cw = HP[k].get("class_weight")
    if isinstance(cw, dict): HP[k]["class_weight"] = {int(a): b for a, b in cw.items()}
log("HP", HP)

# ------------------------------------------------------------------ fit the six systems
models = {}
models["LR"] = fit_model("LR", HP["LR"], S["tr"], Y["tr"], Xva, yva, seed)
models["DT"] = fit_model("DT", HP["DT"], S["tr"], Y["tr"], Xva, yva, seed)
models["RF"] = fit_model("RF", HP["RF"], S["tr"], Y["tr"], Xva, yva, seed)
models["MLP"] = fit_model("MLP", HP["MLP"], S["tr"], Y["tr"], Xva, yva, seed); log("std models fitted")
models["MLP-FGSM"] = fit_model("MLP", HP["MLP"], S["tr"], Y["tr"], Xva, yva, seed, adv="fgsm", attack_ctx=ctx); log("FGSM-AT fitted")
models["MLP-PSCA"] = fit_model("MLP", HP["MLP"], S["tr"], Y["tr"], Xva, yva, seed, adv="psca", attack_ctx=ctx); log("PSCA-AT fitted")
ratio = float((Y["tr"] == 0).sum() / (Y["tr"] == 1).sum())
bal = {"LR-bal": ("LR", dict(HP["LR"], class_weight=None if HP["LR"].get("class_weight") == "balanced" else "balanced")),
       "DT-bal": ("DT", dict(HP["DT"], class_weight="balanced")), "RF-bal": ("RF", dict(HP["RF"], class_weight="balanced")),
       "MLP-bal": ("MLP", dict(HP["MLP"], pos_weight=ratio))}
for k, (kind, hp) in bal.items(): models[k] = fit_model(kind, hp, S["tr"], Y["tr"], Xva, yva, seed)
log("class-weighted variants fitted")

R = dict(seed=seed, panel=panel, HP=HP, n_cross_dup=n_cross, idx_test=np.flatnonzero(part == 3), idx_vs=np.flatnonzero(part == 2),
         part=part, models={}, lr_weighting_alt=str(bal["LR-bal"][1].get("class_weight")))
CAL, THR, TAU = {}, {}, {}
for name, m in models.items():
    s = {k: m.score(S[k]) for k in ("cf", "vs", "te")}
    cals = {"none": Calibrator("none"), "platt": Calibrator("platt").fit(s["cf"], Y["cf"]),
            "isotonic": Calibrator("isotonic").fit(s["cf"], Y["cf"])}
    brier = {k: float(np.mean((c(s["vs"]) - Y["vs"]) ** 2)) for k, c in cals.items()}
    chosen = "platt" if brier["platt"] <= brier["isotonic"] else "isotonic"
    cal = cals[chosen]; pv = cal(s["vs"]); t = fpr_threshold(pv, Y["vs"], FPR_PRIMARY)
    tau = {c: abstain_threshold(uncertainty(pv, t), c) for c in COVERAGES}
    CAL[name], THR[name], TAU[name] = cal, t, tau
    R["models"][name] = dict(chosen=chosen, brier_val=brier, t=t, t5=fpr_threshold(pv, Y["vs"], FPR_SENS), tau=tau,
                             P_te={k: c(s["te"]).astype(np.float32) for k, c in cals.items()},
                             P_vs={k: c(s["vs"]).astype(np.float32) for k, c in cals.items()},
                             P_cf=cal(s["cf"]).astype(np.float32), s_thr=score_threshold(cal, t),
                             size_mb=m.size_bytes() / 2**20, train_time=m.train_time, hp=m.hp)
    cm = clean_metrics(Y["te"], cal(s["te"]), t, full=False)
    log(f"{name:9s} cal={chosen:8s} t={t:.4f} recall={cm['recall']:.4f} fpr={cm['fpr']:.4f} F1={cm['macro_f1']:.4f} "
        f"size={R['models'][name]['size_mb']:.3f}MB train={m.train_time:.0f}s")

# ------------------------------------------------------------------ resources (single thread, warmed)
main6 = ["LR", "DT", "RF", "MLP", "MLP-FGSM", "MLP-PSCA"]
Xraw_te = X[part == 3]; torch.set_num_threads(1); os.makedirs(os.path.join(CACHE, "models"), exist_ok=True)
for name in main6:
    pipe = Pipeline(prep, models[name], CAL[name], THR[name], TAU[name][0.90]); r = R["models"][name]
    r["lat1_med"], r["lat1_p95"] = latency(pipe.decide, Xraw_te, batch=1, n=3000, warm=300)
    r["lat128_med"], r["lat128_p95"] = latency(pipe.decide, Xraw_te, batch=128, n=300, warm=30)
    r["throughput_b1"] = 1e3 / r["lat1_med"]; r["throughput_b128"] = 128e3 / r["lat128_med"]
    t0 = time.process_time(); pipe.decide(Xraw_te[:10000]); r["cpu_s_per_10k"] = time.process_time() - t0
    r["lat_model_only"] = latency(lambda xb: models[name].score(xb), S["te"], batch=1, n=3000, warm=300)[0]
    if name == "RF":                       # reference scikit-learn predictor for comparison with the array-based one
        models[name].use_flat = False
        r["lat_sklearn"] = latency(pipe.decide, Xraw_te, batch=1, n=400, warm=50)[0]; models[name].use_flat = True
    if not FAST: pickle.dump(pipe, open(os.path.join(CACHE, "models", f"pipe_s{seed}_{name}.pkl"), "wb"))
    log(f"{name:9s} latency b1 {r['lat1_med']:.3f} ms (p95 {r['lat1_p95']:.3f}) b128 {r['lat128_med']:.3f} ms  model-only {r['lat_model_only']:.3f}")
torch.set_num_threads(THREADS)
if not FAST: np.save(os.path.join(CACHE, f"xraw_sample_s{seed}.npy"), Xraw_te[:20000])

# ------------------------------------------------------------------ adversarial evaluation
rng = np.random.default_rng(500 + seed); cid_te = D["cid"][part == 3]; mal = np.flatnonzero(Y["te"] == 1); samp = []
for c in np.unique(cid_te[mal]):
    i = mal[cid_te[mal] == c]; samp.append(rng.choice(i, min(len(i), 100 if FAST else 600), replace=False))
samp = np.sort(np.concatenate(samp)); cs = cid_te[samp]
w = np.array([(cid_te[mal] == c).sum() / (cs == c).sum() for c in cs])
xs = torch.as_tensor(S["te"][samp]); ns = torch.as_tensor(NUM["te"][samp])
A = dict(samp=samp, w=w, cid=cs, fgsm={}, pgd={}, pgd_first={}, pgd_valid={}, fgsm_valid={}, psca={}, cs={}, transfer={}, pgd_transfer={})
def others(src): return [m for m in main6 if m != src]
for name in ["MLP", "MLP-FGSM", "MLP-PSCA"]:
    net, cal = models[name].est, CAL[name]
    for eps in EPSILONS:
        xa = fgsm(net, xs, eps); A["fgsm"][name, eps] = cal(mlp_score(net, xa.numpy())).astype(np.float32)
        A["fgsm_valid"][name, eps] = C.validate(xs.double(), xa.double(), ns, eps, None).numpy()
        bx, bz, fz = pgd(net, xs, eps, seed=seed)
        A["pgd"][name, eps] = cal(bz.numpy().astype(np.float64)).astype(np.float32)
        A["pgd_first"][name, eps] = cal(fz.numpy().astype(np.float64)).astype(np.float32)
        valid, det = C.validate(xs.double(), bx.double(), ns, eps, None, detail=True)
        A["pgd_valid"][name, eps] = dict(valid=valid.numpy(), **{k: float(v.float().mean()) for k, v in det.items()})
        if name == "MLP":
            for tgt in others(name): A["pgd_transfer"][tgt, eps] = CAL[tgt](models[tgt].score(bx.numpy())).astype(np.float32)
    log(name, "FGSM/PGD done")
    for eps, k in itertools.product(EPSILONS, K_BUDGETS):
        o = psca(C, xs, ns, eps, k, R["models"][name]["s_thr"], model=net, seed=seed)
        o["p_mc"] = cal(mlp_score(net, o["x_mc"])).astype(np.float32); o["p_best"] = cal(o["s_best"]).astype(np.float32)
        if name == "MLP":
            for tgt in others(name):
                A["transfer"][tgt, eps, k] = dict(p_best=CAL[tgt](models[tgt].score(o["x_best"])).astype(np.float32),
                                                  p_mc=CAL[tgt](models[tgt].score(o["x_mc"])).astype(np.float32))
        if not (name == "MLP" and eps == 0.10 and k == 8): o.pop("x_mc"); o.pop("x_best")
        A["psca"][name, eps, k] = o
    log(name, "PSCA done", {(e, k): round(float(A['psca'][name, e, k]['success'].mean()), 3) for e, k in [(0.01, 1), (0.05, 4), (0.10, 8)]})
combos = [(e, 8) for e in EPSILONS] + [(0.10, k) for k in (1, 2, 4)]
for name in ["LR", "DT", "RF"]:                   # query-access coordinate-search variant of PSCA
    if name == "RF": models[name].est.n_jobs = THREADS
    for eps, k in combos:
        o = psca(C, xs, ns, eps, k, R["models"][name]["s_thr"], score_fn=models[name].score, seed=seed)
        o["p_mc"] = CAL[name](models[name].score(o["x_mc"])).astype(np.float32); o["p_best"] = CAL[name](o["s_best"]).astype(np.float32)
        o.pop("x_mc"); o.pop("x_best"); A["cs"][name, eps, k] = o
    if name == "RF": models[name].est.n_jobs = 1
    log(name, "coordinate-search PSCA done", round(float(A["cs"][name, 0.10, 8]["success"].mean()), 3))
R["attack"] = A; R["y_te"] = Y["te"]; R["y_vs"] = Y["vs"]; R["y_cf"] = Y["cf"]
pickle.dump(R, open(os.path.join(CACHE, f"main_s{seed}{'_fast' if FAST else ''}.pkl"), "wb"), protocol=4)
log("saved")
