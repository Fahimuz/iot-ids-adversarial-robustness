"""Step 7 - manuscript figures (600 dpi, no figure titles, axis titles 17 pt bold, tick labels 15 pt bold)."""
import os, pickle, sys
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from common import *

RES = pickle.load(open(os.path.join(CACHE, "results.pkl"), "rb"))
ONLY = sys.argv[1:]
MAIN6 = ["LR", "DT", "RF", "MLP", "MLP-FGSM", "MLP-PSCA"]; STD4 = MAIN6[:4]; MLPS = MAIN6[3:]
NAME = {"LR": "LR", "DT": "DT", "RF": "RF", "MLP": "MLP", "MLP-FGSM": "MLP (FGSM-AT)", "MLP-PSCA": "MLP (PSCA-AT)"}
COL = {"LR": "#0072B2", "DT": "#E69F00", "RF": "#009E73", "MLP": "#D55E00", "MLP-FGSM": "#CC79A7", "MLP-PSCA": "#56B4E9"}   # Okabe-Ito
MK = {"LR": "o", "DT": "s", "RF": "^", "MLP": "D", "MLP-FGSM": "v", "MLP-PSCA": "P"}
LS = {"LR": "-", "DT": "--", "RF": "-.", "MLP": "-", "MLP-FGSM": "--", "MLP-PSCA": ":"}
SEQ = LinearSegmentedColormap.from_list("seq", ["#F7FBFF", "#C6DBEF", "#6BAED6", "#2171B5", "#08306B"])
plt.rcParams.update({"font.family": "DejaVu Sans", "axes.labelsize": 17, "axes.labelweight": "bold", "axes.linewidth": 1.2,
                     "xtick.labelsize": 15, "ytick.labelsize": 15, "legend.fontsize": 13, "savefig.dpi": 600, "figure.dpi": 100,
                     "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False})
INK = "#222222"


def style(ax, grid="y"):
    for l in ax.get_xticklabels() + ax.get_yticklabels(): l.set_fontweight("bold"); l.set_fontsize(15)
    ax.xaxis.label.set_fontweight("bold"); ax.yaxis.label.set_fontweight("bold")
    ax.xaxis.label.set_fontsize(17); ax.yaxis.label.set_fontsize(17)
    if grid: ax.grid(axis=grid, color="#DDDDDD", lw=0.8, zorder=0); ax.set_axisbelow(True)


def panel(ax, s, x=-0.02, y=1.04):
    ax.text(x, y, s, transform=ax.transAxes, fontsize=17, fontweight="bold", va="bottom", ha="right", color=INK)


def save(fig, name):
    fig.savefig(os.path.join(FIG_DIR, name + ".png"), dpi=600, bbox_inches="tight", facecolor="white")
    fig.savefig(os.path.join(FIG_DIR, name + ".tiff"), dpi=600, bbox_inches="tight", facecolor="white",
                pil_kwargs={"compression": "tiff_lzw"})
    plt.close(fig); print("saved", name, flush=True)


def short(c): return c.replace("_Final", "").replace("DDoS-", "DDoS ").replace("DoS-", "DoS ").replace("Recon-", "Recon ") \
    .replace("Mirai-", "Mirai ").replace("MITM-", "MITM ").replace("_", " ").replace("FLOOD", "Flood").replace("RSTFINFlood", "RSTFIN Flood")


def heat(ax, Z, xl, yl, fmt="{:.2f}", vmin=0, vmax=1, fs=12, cmap=SEQ):
    im = ax.imshow(Z, cmap=cmap, vmin=vmin, vmax=vmax, aspect="auto")
    ax.set_xticks(range(len(xl))); ax.set_xticklabels(xl); ax.set_yticks(range(len(yl))); ax.set_yticklabels(yl)
    for i in range(Z.shape[0]):
        for j in range(Z.shape[1]):
            if np.isfinite(Z[i, j]):
                ax.text(j, i, fmt.format(Z[i, j]), ha="center", va="center", fontsize=fs, fontweight="bold",
                        color="white" if (Z[i, j] - vmin) / (vmax - vmin) > 0.55 else INK)
    ax.set_xticks(np.arange(-.5, len(xl)), minor=True); ax.set_yticks(np.arange(-.5, len(yl)), minor=True)
    ax.grid(which="minor", color="white", lw=2); ax.tick_params(which="both", length=0)
    for sp in ax.spines.values(): sp.set_visible(False)
    return im


def cbar(fig, im, ax, label):
    cb = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02); cb.set_label(label, fontsize=17, fontweight="bold")
    for l in cb.ax.get_yticklabels(): l.set_fontweight("bold"); l.set_fontsize(15)
    cb.outline.set_visible(False); return cb


def want(k): return not ONLY or k in ONLY

# ------------------------------------------------------------------ Fig 1: window-size artefact and leakage inflation
if want("1"):
    fig, ax = plt.subplots(1, 2, figsize=(17, 11), gridspec_kw={"width_ratios": [1.0, 1.15], "wspace": 0.55})
    order = [c for f in ["Benign"] + FAMILIES for c in CLASSES if FAMILY_OF[c] == f][::-1]
    FCOL = dict(zip(["Benign"] + FAMILIES, ["#999999", "#0072B2", "#56B4E9", "#009E73", "#E69F00", "#CC79A7", "#D55E00", "#F0E442"]))
    v = [100 * RES["window"].loc[c, "w100"] for c in order]
    ax[0].barh(range(len(order)), v, color=[FCOL[FAMILY_OF[c]] for c in order], height=0.72, zorder=3)
    ax[0].set_yticks(range(len(order))); ax[0].set_yticklabels([short(c) for c in order]); ax[0].set_ylim(-0.7, len(order) - 0.3)
    ax[0].set_xlabel("Records with a 100-packet window (%)"); ax[0].set_ylabel("Traffic class"); ax[0].set_xlim(0, 100)
    h = [plt.Rectangle((0, 0), 1, 1, color=FCOL[f]) for f in ["DDoS", "DoS", "Mirai"]]
    ax[0].legend(h, ["DDoS", "DoS", "Mirai"], loc="lower right", fontsize=13, frameon=True, facecolor="white", edgecolor="none")
    ax[0].text(3, 6.5, "Benign and all other attack classes: < 0.1%", fontsize=13, color="#444444", va="center")
    style(ax[0], "x"); panel(ax[0], "(a)")
    for l in ax[0].get_yticklabels(): l.set_fontsize(15)
    tags = [("primary", "Primary (grouped split,\nleakage-prone features removed)"), ("group_dup_retained", "Cross-partition\nduplicates retained"),
            ("random_split_dup_retained", "Row-level random split"), ("group_leak_panel", "Window-size features\nincluded")]
    cc = ["#08306B", "#2171B5", "#6BAED6", "#D55E00"]; wbar = 0.2
    for i, (tag, lab) in enumerate(tags):
        mu = [100 * RES["sens"][tag, m]["recall"][0] for m in STD4]; sd = [100 * RES["sens"][tag, m]["recall"][1] for m in STD4]
        ax[1].bar(np.arange(4) + (i - 1.5) * wbar, mu, wbar * 0.92, yerr=sd, color=cc[i], label=lab, zorder=3, error_kw=dict(lw=1.2, capsize=3))
    ax[1].set_xticks(range(4)); ax[1].set_xticklabels([NAME[m] for m in STD4]); ax[1].set_ylabel("Attack recall at 1% benign FPR (%)")
    ax[1].set_xlabel("Model"); ax[1].set_ylim(0, 118); ax[1].set_yticks(range(0, 101, 20))
    ax[1].legend(loc="upper center", ncol=2, fontsize=12, columnspacing=1.0, handlelength=1.2)
    style(ax[1]); panel(ax[1], "(b)"); save(fig, "Figure_01_window_artifact_leakage")

# ------------------------------------------------------------------ Fig 2: ROC and precision-recall
if want("2"):
    fig, ax = plt.subplots(1, 2, figsize=(15, 6.6), gridspec_kw={"wspace": 0.28})
    for m in MAIN6:
        fpr, tpr = RES["roc"][m]; ax[0].plot(np.maximum(fpr, 1e-5), tpr, color=COL[m], ls=LS[m], lw=2.2, label=NAME[m])
        pr, rc = RES["pr"][m]; ax[1].plot(rc, pr, color=COL[m], ls=LS[m], lw=2.2, label=NAME[m])
    ax[0].set_xscale("log"); ax[0].set_xlim(1e-4, 1); ax[0].axvline(0.01, color="#666666", ls=":", lw=1.5)
    ax[0].text(0.0115, 0.03, "1% FPR limit", fontsize=13, color="#444444", rotation=90, va="bottom")
    ax[0].set_xlabel("Benign false-positive rate (log scale)"); ax[0].set_ylabel("Attack recall"); ax[0].set_ylim(0, 1.01)
    ax[1].set_xlabel("Attack recall"); ax[1].set_ylabel("Precision"); ax[1].set_xlim(0, 1.0); ax[1].set_ylim(RES["prevalence_test"] - 0.02, 1.005)
    ax[0].legend(loc="lower right", bbox_to_anchor=(1.0, 0.02)); style(ax[0], "both"); style(ax[1], "both"); panel(ax[0], "(a)"); panel(ax[1], "(b)")
    save(fig, "Figure_02_roc_pr")

# ------------------------------------------------------------------ Fig 3: per-class recall heat map
if want("3"):
    order = [c for f in FAMILIES for c in CLASSES if FAMILY_OF[c] == f]
    Z = np.array([[RES["per_class_recall"][m, c][0] for m in MAIN6] for c in order])
    fig, ax = plt.subplots(figsize=(11.5, 16))
    im = heat(ax, Z, [NAME[m].replace(" (", "\n(") for m in MAIN6], [short(c) for c in order], fs=12)
    b = 0
    for f in FAMILIES[:-1]:
        b += sum(FAMILY_OF[c] == f for c in order); ax.axhline(b - 0.5, color=INK, lw=1.6)
    ax.set_xlabel("Model"); ax.set_ylabel("Attack class (grouped by family)")
    style(ax, None); cbar(fig, im, ax, "Recall at the 1% FPR operating threshold"); save(fig, "Figure_03_per_class_recall")

# ------------------------------------------------------------------ Fig 4: reliability diagrams
if want("4"):
    fig, ax = plt.subplots(1, 2, figsize=(14.5, 6.8), gridspec_kw={"wspace": 0.25})
    for j, kindsel in enumerate(["none", "chosen"]):
        ax[j].plot([0, 1], [0, 1], color="#666666", ls=":", lw=1.5, label="Perfect calibration")
        for m in MAIN6:
            keys = [k for k in RES["reliability"] if k[0] == m]; k = (m, "none") if kindsel == "none" else [q for q in keys if q[1] != "none"][0]
            d = np.array(RES["reliability"][k]); ax[j].plot(d[:, 0], d[:, 1], color=COL[m], ls=LS[m], marker=MK[m], ms=8, lw=2, mec="white", mew=1, label=NAME[m])
        ax[j].set_xlabel("Predicted attack probability"); ax[j].set_ylabel("Observed attack fraction"); ax[j].set_xlim(-0.02, 1.02); ax[j].set_ylim(-0.02, 1.02)
        style(ax[j], "both"); panel(ax[j], "(a)" if j == 0 else "(b)")
    ax[0].legend(loc="upper left", fontsize=12); save(fig, "Figure_04_reliability")

# ------------------------------------------------------------------ Fig 5: attack success versus perturbation budget
A = RES["A_"]
if want("5"):
    fig, ax = plt.subplots(1, 3, figsize=(19, 6.6), sharey=True, gridspec_kw={"wspace": 0.08})
    kc = dict(zip(K_BUDGETS, ["#9ECAE1", "#4292C6", "#2171B5", "#08306B"])); x = np.arange(len(EPSILONS))
    for j, m in enumerate(MLPS):
        for meth, c, mk, lab in [("FGSM", "#E69F00", "s", "FGSM (unconstrained)"), ("PGD", "#D55E00", "o", "PGD (unconstrained)")]:
            mu = np.array([A[m, meth, e][0] for e in EPSILONS]) * 100; sd = np.array([A[m, meth, e][1] for e in EPSILONS]) * 100
            ax[j].errorbar(x, mu, yerr=sd, color=c, marker=mk, ms=9, lw=2.4, capsize=4, mec="white", mew=1, label=lab)
        for k in K_BUDGETS:
            mu = np.array([A[m, "PSCA", e, k][0] for e in EPSILONS]) * 100; sd = np.array([A[m, "PSCA", e, k][1] for e in EPSILONS]) * 100
            ax[j].errorbar(x, mu, yerr=sd, color=kc[k], marker="^", ms=9, lw=2.4, ls="--", capsize=4, mec="white", mew=1, label=f"PSCA, k = {k}")
        ax[j].set_xticks(x); ax[j].set_xticklabels([f"{e:.2f}" for e in EPSILONS]); ax[j].set_xlabel("Perturbation limit, ε (L∞)")
        ax[j].set_ylim(-3, 103); style(ax[j]); ax[j].text(0.03, 0.95, f"({'abc'[j]}) {NAME[m]}", transform=ax[j].transAxes, fontsize=16, fontweight="bold", va="top")
    ax[0].set_ylabel("Attack success rate (%)"); ax[2].legend(loc="center left", bbox_to_anchor=(1.01, 0.5))
    save(fig, "Figure_05_asr_vs_budget")

# ------------------------------------------------------------------ Fig 6: PSCA budget grid and family-specific success
if want("6"):
    fig, ax = plt.subplots(1, 2, figsize=(19.5, 6.6), gridspec_kw={"width_ratios": [1, 1.75], "wspace": 0.25})
    Z = np.array([[A["MLP", "PSCA", e, k][0] * 100 for e in EPSILONS] for k in K_BUDGETS[::-1]])
    im = heat(ax[0], Z, [f"{e:.2f}" for e in EPSILONS], [str(k) for k in K_BUDGETS[::-1]], fmt="{:.1f}", vmin=0, vmax=max(10, np.ceil(Z.max() / 10) * 10), fs=15)
    ax[0].set_xlabel("Perturbation limit, ε (L∞)"); ax[0].set_ylabel("Feature-change budget, k"); style(ax[0], None)
    cbar(fig, im, ax[0], "PSCA success rate (%)"); panel(ax[0], "(a)", x=-0.08)
    wbar = 0.26; x = np.arange(len(FAMILIES))
    for i, m in enumerate(MLPS):
        mu = [100 * A[m, "PSCA_fam", 0.10, 8, f][0] for f in FAMILIES]; sd = [100 * A[m, "PSCA_fam", 0.10, 8, f][1] for f in FAMILIES]
        ax[1].bar(x + (i - 1) * wbar, mu, wbar * 0.92, yerr=sd, color=COL[m], label=NAME[m], zorder=3, error_kw=dict(lw=1.2, capsize=3))
    ax[1].set_xticks(x); ax[1].set_xticklabels([FAMILY_LABEL[f].replace("Reconnaissance", "Recon.").replace("Web-based", "Web") for f in FAMILIES])
    ax[1].set_xlabel("Attack family"); ax[1].set_ylabel("PSCA success rate (%)"); ax[1].set_ylim(0, 105); ax[1].legend(loc="upper left")
    style(ax[1]); panel(ax[1], "(b)", x=-0.06); save(fig, "Figure_06_psca_grid_family")

# ------------------------------------------------------------------ Fig 7: transfer and direct constrained attacks on non-differentiable models
if want("7"):
    fig, ax = plt.subplots(1, 3, figsize=(18, 6.4), sharey=True, gridspec_kw={"wspace": 0.08}); x = np.arange(len(EPSILONS))
    for j, m in enumerate(["LR", "DT", "RF"]):
        for key, c, mk, ls, lab in [(("PGD_transfer",), "#D55E00", "o", "-", "Transfer of unconstrained PGD"),
                                    (("PSCA_transfer", 8), "#56B4E9", "^", "--", "Transfer of PSCA (k = 8)"),
                                    (("PSCA", 8), "#08306B", "D", "-", "Query-based PSCA (k = 8)"),
                                    (("PSCA_union", 8), "#009E73", "s", ":", "Best of transfer and query PSCA")]:
            mu = np.array([A[(m, key[0], e) + key[1:]][0] for e in EPSILONS]) * 100; sd = np.array([A[(m, key[0], e) + key[1:]][1] for e in EPSILONS]) * 100
            ax[j].errorbar(x, mu, yerr=sd, color=c, marker=mk, ms=9, lw=2.4, ls=ls, capsize=4, mec="white", mew=1, label=lab)
        ax[j].set_xticks(x); ax[j].set_xticklabels([f"{e:.2f}" for e in EPSILONS]); ax[j].set_xlabel("Perturbation limit, ε (L∞)"); ax[j].set_ylim(-3, 103)
        style(ax[j]); ax[j].text(0.03, 0.95, f"({'abc'[j]}) {NAME[m]}", transform=ax[j].transAxes, fontsize=16, fontweight="bold", va="top")
    ax[0].set_ylabel("Attack success rate (%)"); ax[1].legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=4, columnspacing=1.2)
    save(fig, "Figure_07_transfer_direct")

# ------------------------------------------------------------------ Fig 8: leave-one-family-out
if want("8"):
    fig, ax = plt.subplots(1, 2, figsize=(21, 6.6), gridspec_kw={"wspace": 0.42})
    xl = ["DDoS", "DoS", "Mirai", "Recon.", "Spoof.", "Web", "Brute\nforce", "Macro\nmean"]
    for j, key in enumerate(["held_recall", "defer_held"]):
        Z = np.array([[RES["lofo_fam"][m, f][key][0] for f in FAMILIES] + [RES["lofo_macro"][m][key][0]] for m in MAIN6])
        im = heat(ax[j], Z, xl, [NAME[m].replace(" (", "\n(") for m in MAIN6], fs=14); ax[j].axvline(6.5, color=INK, lw=1.6)
        ax[j].set_xlabel("Withheld attack family"); ax[j].set_ylabel("Model" if j == 0 else ""); style(ax[j], None)
        for l in ax[j].get_xticklabels(): l.set_fontsize(13.5)
        cbar(fig, im, ax[j], "Withheld-family recall" if j == 0 else "Withheld-family deferral rate"); panel(ax[j], "(a)" if j == 0 else "(b)", x=-0.1)
    save(fig, "Figure_08_lofo")

# ------------------------------------------------------------------ Fig 9: risk-coverage curves
if want("9"):
    fig, ax = plt.subplots(1, 3, figsize=(19, 6.4), gridspec_kw={"wspace": 0.27})
    for j, (cn, lab) in enumerate([("clean", "Clean test data"), ("PSCA_conf", "Constrained attack (PSCA)"), ("LOFO", "Withheld attack family")]):
        for m in MAIN6:
            cur = [RES["sel"][s, m, cn, "rc"] for s in SEEDS]; g = cur[0][0]; r = np.mean([c[1] for c in cur], 0) * 100
            ax[j].plot(g * 100, r, color=COL[m], ls=LS[m], lw=2.4, label=NAME[m])
        ax[j].axvline(90, color="#666666", ls=":", lw=1.5); ax[j].set_xlabel("Coverage (%)"); ax[j].set_xlim(0, 100)
        ax[j].set_ylabel("FN risk among accepted records (%)" if j == 0 else ""); ax[j].set_ylim(bottom=0); style(ax[j], "both")
        ax[j].text(0.03, 0.97, f"({'abc'[j]}) {lab}", transform=ax[j].transAxes, fontsize=15, fontweight="bold", va="top")
    ax[1].legend(loc="upper center", bbox_to_anchor=(0.5, -0.19), ncol=6, columnspacing=1.2); save(fig, "Figure_09_risk_coverage")

# ------------------------------------------------------------------ Fig 10: effect of abstention at 90% coverage
if want("10"):
    fig, ax = plt.subplots(2, 2, figsize=(16, 11.5), sharey=True, gridspec_kw={"wspace": 0.06, "hspace": 0.42}); ax = ax.ravel(); x = np.arange(6)
    conds = [("clean", "Clean test data"), ("PSCA_conf", "Constrained attack (PSCA)"), ("LOFO", "Withheld attack family"), ("LOFO+PSCA", "Withheld family + PSCA")]
    for j, (cn, lab) in enumerate(conds):
        d = [RES["sel_seed"][m, cn, 0.90] for m in MAIN6]
        ax[j].bar(x - 0.2, [100 * q["fn_noabst"][0] for q in d], 0.38, yerr=[100 * q["fn_noabst"][1] for q in d], color="#9E9E9E", label="No abstention (forced decision)", zorder=3, error_kw=dict(lw=1.2, capsize=3))
        ax[j].bar(x + 0.2, [100 * q["fn_risk"][0] for q in d], 0.38, yerr=[100 * q["fn_risk"][1] for q in d], color="#08306B", label="Accepted records, 90% coverage target", zorder=3, error_kw=dict(lw=1.2, capsize=3))
        for i, q in enumerate(d):
            ax[j].text(i, -0.19, f"{100 * q['coverage'][0]:.0f}%", transform=ax[j].get_xaxis_transform(), ha="center", va="top", fontsize=12.5, color="#444444", fontweight="bold")
        ax[j].set_xticks(x); ax[j].set_xticklabels(["LR", "DT", "RF", "MLP", "MLP\nFGSM-AT", "MLP\nPSCA-AT"]); style(ax[j])
        for l in ax[j].get_xticklabels(): l.set_fontsize(13.5)
        ax[j].text(0.02, 0.97, f"({'abcd'[j]}) {lab}", transform=ax[j].transAxes, fontsize=15, fontweight="bold", va="top")
        if j % 2 == 0: ax[j].set_ylabel("False-negative risk (%)")
        ax[j].set_xlabel("Model  (achieved coverage shown beneath)", labelpad=34)
    ax[0].set_ylim(0, 110); ax[0].set_yticks(range(0, 101, 20))
    hh, ll = ax[0].get_legend_handles_labels(); fig.legend(hh, ll, loc="lower center", ncol=2, fontsize=14, bbox_to_anchor=(0.5, -0.075))
    save(fig, "Figure_10_abstention_effect")
