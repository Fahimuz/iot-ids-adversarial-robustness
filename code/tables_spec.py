"""Manuscript tables built from results.pkl (shared by the .docx builder and the CSV export)."""
import numpy as np
from common import *

MAIN6 = ["LR", "DT", "RF", "MLP", "MLP-FGSM", "MLP-PSCA"]; MLPS = MAIN6[3:]
NAME = {"LR": "Logistic regression", "DT": "Decision tree", "RF": "Random forest", "MLP": "MLP (standard)",
        "MLP-FGSM": "MLP (FGSM-AT)", "MLP-PSCA": "MLP (PSCA-AT)"}
SHORT = {"LR": "LR", "DT": "DT", "RF": "RF", "MLP": "MLP", "MLP-FGSM": "MLP (FGSM-AT)", "MLP-PSCA": "MLP (PSCA-AT)"}
FAMX = {"DDoS": "DDoS", "DoS": "DoS", "Mirai": "Mirai", "Recon": "Recon.", "Spoofing": "Spoofing", "Web": "Web", "BruteForce": "Brute force"}
def n(x): return f"{int(round(x)):,}"
def ms(v, d=3, scale=1.0): return f"{scale * v[0]:.{d}f} ± {scale * v[1]:.{d}f}"
def ci(v, d=3, scale=1.0): return f"{scale * v[0]:.{d}f}\n({scale * v[1]:.{d}f}–{scale * v[2]:.{d}f})"


def table1(R):
    T = R["T1"]; rows = []
    for _, r in T.iterrows():
        rows.append([r.family, n(r.classes), n(r.capture_files), n(r.source_records), n(r.cohort_records), n(r.groups), n(r.train),
                     n(r.calibration), n(r.test), n(r.dup_excluded), f"{r.exact_dup_pct:.1f}"])
    head = ["Traffic family", "Classes", "Capture files", "Source records", "Cohort records", "Partition groups", "Training",
            "Calibration / validation", "Locked test", "Duplicates excluded", "Exact duplicates in cohort (%)"]
    return head, rows, [1.0, 0.5, 0.55, 0.78, 0.65, 0.6, 0.6, 0.68, 0.55, 0.65, 0.64]


def table2(R):
    keys = ["recall", "fpr", "macro_f1", "bal_acc", "mcc", "auroc", "auprc"]; rows = []
    for m in MAIN6:
        rows.append([f"**{NAME[m]}**", "Principal split (95% CI)"] + [ci(R["clean_ci"][m][k]) for k in keys])
        rows.append(["", "Five seeds (mean ± SD)"] + [ms(R["clean_seed"][m][k]) for k in keys])
    head = ["Model", "Estimate", "Attack recall", "Benign FPR", "Macro-F1", "Balanced accuracy", "MCC", "AUROC", "AUPRC"]
    return head, rows, [1.0, 0.95, 0.68, 0.68, 0.68, 0.68, 0.68, 0.68, 0.68]


def table3(R):
    rows = []
    for m in MAIN6:
        r = R["resources"][m]; c = R["clean_seed"][m]; ch = r["chosen"]
        cal = "Platt" if ch.count("platt") == 5 else ("Isotonic" if ch.count("isotonic") == 5 else f"Platt {ch.count('platt')}/5; isotonic {ch.count('isotonic')}/5")
        rows.append([NAME[m], cal, ms(c["brier"]), ms(c["ece"]), ms(c["cal_slope"], 2), ms(c["cal_intercept"], 2),
                     f"{1024 * r['size_mb'][0]:.1f}", f"{r['lat1_med'][0]:.3f} / {r['lat1_p95'][0]:.3f}", n(r["throughput_b128"][0]),
                     f"{r['peak_rss'] - r['rss_baseline']:.1f}", f"{r['train_time'][0]:.0f}",
                     "Yes" if (r["eligible_resource"] and R["clean_ci"][m]["fpr"][0] <= 0.01) else ("Resource only" if r["eligible_resource"] else "No")])
    head = ["Model", "Calibrator selected", "Brier score", "ECE", "Calibration slope", "Calibration intercept", "Model size (KB)",
            "Latency, batch 1: median / P95 (ms)", "Throughput, batch 128 (records/s)", "Peak memory above baseline (MB)", "Training time (s)", "Deployment-eligible"]
    return head, rows, [0.95, 0.72, 0.62, 0.62, 0.55, 0.55, 0.42, 0.68, 0.6, 0.5, 0.42, 0.5]


def table4(R):
    A = R["A_"]; rows = []; E = EPSILONS
    def line(lab, access, key_fn, rob=None):
        return [lab, access] + [ms(A[key_fn(e)], 1, 100) for e in E] + [rob or "–"]
    for m in MLPS:
        rr = R["adv"]
        rob = lambda key: ms((np.mean([rr[s, m, "robust", key]["recall"] for s in SEEDS]), np.std([rr[s, m, "robust", key]["recall"] for s in SEEDS], ddof=1)))
        rows.append(line(f"**{NAME[m]}**", "FGSM, unconstrained (white-box)", lambda e: (m, "FGSM", e), rob("FGSM")))
        rows.append(line("", "PGD, unconstrained (white-box)", lambda e: (m, "PGD", e), rob("PGD")))
        for k in K_BUDGETS:
            rows.append(line("", f"PSCA, k = {k} (white-box)", lambda e: (m, "PSCA", e, k), rob("PSCA") if k == 8 else None))
    for m in ["LR", "DT", "RF"]:
        rr = R["adv"]
        rob = ms((np.mean([rr[s, m, "robust", "PSCA"]["recall"] for s in SEEDS]), np.std([rr[s, m, "robust", "PSCA"]["recall"] for s in SEEDS], ddof=1)))
        rows.append(line(f"**{NAME[m]}**", "PGD transferred from standard MLP", lambda e: (m, "PGD_transfer", e)))
        rows.append(line("", "PSCA (k = 8) transferred from standard MLP", lambda e: (m, "PSCA_transfer", e, 8)))
        rows.append(line("", "PSCA, k = 8 (query-based coordinate search)", lambda e: (m, "PSCA", e, 8)))
        rows.append(line("", "PSCA, k = 8 (best of transfer and query)", lambda e: (m, "PSCA_union", e, 8), rob))
    head = ["Target model", "Attack (access)"] + [f"ε = {e:.2f}" for e in E] + ["Robust attack recall at ε = 0.10"]
    return head, rows, [1.05, 2.0, 0.72, 0.72, 0.72, 0.72, 0.9]


def table5(R):
    rows = []
    for m in MAIN6:
        rows.append([NAME[m]] + [ms(R["lofo_fam"][m, F]["held_recall"], 2) for F in FAMILIES] +
                    [ms(R["lofo_macro"][m]["held_recall"]), ms(R["lofo_macro"][m]["known_recall"]), ms(R["lofo_macro"][m]["fpr"], 4)])
    head = ["Model"] + [FAMX[F] for F in FAMILIES] + ["Macro-average withheld recall", "Known-family recall", "Benign FPR"]
    return head, rows, [0.95] + [0.62] * 7 + [0.72, 0.72, 0.72]


def table6(R):
    conds = [("clean", "Clean test data"), ("PSCA_conf", "PSCA, ε = 0.10, k = 8"), ("LOFO", "Withheld family"), ("LOFO+PSCA", "Withheld family + PSCA")]
    rows = []; rule = []
    for ci_, (cn, lab) in enumerate(conds):
        if ci_: rule.append(len(rows))
        for i, m in enumerate(MAIN6):
            d = R["sel_seed"][m, cn, 0.90]
            rows.append([f"**{lab}**" if i == 0 else "", SHORT[m], ms(d["fn_noabst"], 1, 100), ms(d["fn_risk"], 1, 100), ms(d["coverage"], 1, 100),
                         ms(d["attack_deferral"], 1, 100), ms(d["benign_deferral"], 1, 100), ms(d["sel_macro_f1"]), ms(d["utility"], 3)])
    head = ["Condition", "Model", "FN rate, forced decision (%)", "FN risk among accepted (%)", "Achieved coverage (%)", "Attack deferral (%)",
            "Benign deferral (%)", "Selective macro-F1", "Workload-adjusted utility"]
    return head, rows, [1.15, 0.95, 0.72, 0.72, 0.68, 0.68, 0.68, 0.72, 0.72], rule
