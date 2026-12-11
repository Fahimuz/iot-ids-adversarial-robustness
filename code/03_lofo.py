"""Step 3 - seven leave-one-attack-family-out experiments for one seed (frozen hyper-parameters), including the
combined stress condition (constrained attack on correctly detected records of the withheld family)."""
import os, sys, json, time, pickle
import numpy as np, torch
from lib import *
from attacks import *

seed = int(sys.argv[1]); FAST = os.environ.get("IDS_FAST") == "1"
t00 = time.time()
def log(*a): print(f"[lofo s{seed} {time.time()-t00:6.0f}s]", *a, flush=True)
D = load_cohort(); panel = json.load(open(os.path.join(CACHE, "panel.json"))); pidx = [FI[f] for f in panel]
HP = json.load(open(os.path.join(CACHE, "hp.json")))
for k in ("LR", "DT", "RF"):
    cw = HP[k].get("class_weight")
    if isinstance(cw, dict): HP[k]["class_weight"] = {int(a): b for a, b in cw.items()}
part, _ = make_split(D, seed, panel_idx=pidx)
if FAST:
    r0 = np.random.default_rng(0); part[(r0.random(len(part)) > 0.15)] = -1
X = D["X"][:, pidx]; y = D["y"].astype(int); fam = D["fam"]; num = np.nan_to_num(D["X"][:, FI["Number"]], nan=10.0)
te = part == 3; out = dict(seed=seed, idx_test=np.flatnonzero(te), fam={})
main6 = ["LR", "DT", "RF", "MLP", "MLP-FGSM", "MLP-PSCA"]
for fi, F in enumerate(FAMILIES, start=1):
    known = fam != fi
    tr, cf, vs = (part == 0) & known, (part == 1) & known, (part == 2) & known
    prep = Prep().fit(X[tr]); S = {k: prep.transform(X[m]) for k, m in zip(["tr", "cf", "vs", "te"], [tr, cf, vs, te])}
    Y = {k: y[m] for k, m in zip(["tr", "cf", "vs", "te"], [tr, cf, vs, te])}
    Xva = np.concatenate([S["cf"], S["vs"]]); yva = np.concatenate([Y["cf"], Y["vs"]])
    C = Contract(panel, prep); ctx = dict(contract=C, num_tr=num[tr], num_va=np.concatenate([num[cf], num[vs]]))
    models = {k: fit_model(k, HP[k], S["tr"], Y["tr"], Xva, yva, seed) for k in ("LR", "DT", "RF", "MLP")}
    models["MLP-FGSM"] = fit_model("MLP", HP["MLP"], S["tr"], Y["tr"], Xva, yva, seed, adv="fgsm", attack_ctx=ctx)
    models["MLP-PSCA"] = fit_model("MLP", HP["MLP"], S["tr"], Y["tr"], Xva, yva, seed, adv="psca", attack_ctx=ctx)
    res = {}
    fam_te = fam[te]; held = np.flatnonzero(fam_te == fi); rng = np.random.default_rng(900 + seed * 10 + fi)
    samp = np.sort(rng.choice(held, min(len(held), 300 if FAST else 2000), replace=False))
    xs = torch.as_tensor(S["te"][samp]); ns = torch.as_tensor(num[te][samp])
    for name in main6:
        m = models[name]; s = {k: m.score(S[k]) for k in ("cf", "vs", "te")}
        cals = {"platt": Calibrator("platt").fit(s["cf"], Y["cf"]), "isotonic": Calibrator("isotonic").fit(s["cf"], Y["cf"])}
        br = {k: float(np.mean((c(s["vs"]) - Y["vs"]) ** 2)) for k, c in cals.items()}
        ch = "platt" if br["platt"] <= br["isotonic"] else "isotonic"; cal = cals[ch]
        pv = cal(s["vs"]); t = fpr_threshold(pv, Y["vs"], FPR_PRIMARY)
        tau = {c: abstain_threshold(uncertainty(pv, t), c) for c in COVERAGES}
        thr = score_threshold(cal, t)
        if name.startswith("MLP"): o = psca(C, xs, ns, 0.10, 8, thr, model=m.est, seed=seed)
        else:
            if name == "RF": m.est.n_jobs = THREADS
            o = psca(C, xs, ns, 0.10, 8, thr, score_fn=m.score, seed=seed)
        stress = dict(success=o["success"], p_best=cal(o["s_best"]).astype(np.float32),
                      p_mc=cal(m.score(o["x_mc"])).astype(np.float32), cost=o["cost_expert"])
        res[name] = dict(chosen=ch, t=t, tau=tau, P_te=cal(s["te"]).astype(np.float32), stress=stress)
        pt = res[name]["P_te"]
        log(F, f"{name:9s} held-out recall={np.mean(pt[fam_te == fi] >= t):.4f} known recall="
               f"{np.mean(pt[(fam_te != fi) & (fam_te > 0)] >= t):.4f} fpr={np.mean(pt[fam_te == 0] >= t):.4f} "
               f"stress ASR={o['success'][pt[samp] >= t].mean() if (pt[samp] >= t).any() else float('nan'):.3f}")
    out["fam"][F] = dict(res=res, samp=samp)
pickle.dump(out, open(os.path.join(CACHE, f"lofo_s{seed}{'_fast' if FAST else ''}.pkl"), "wb"), protocol=4)
log("saved")
