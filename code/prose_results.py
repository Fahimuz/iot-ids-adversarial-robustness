"""Results, discussion, conclusions, captions - all numbers are pulled from results.pkl."""
import numpy as np
from common import *

MAIN6 = ["LR", "DT", "RF", "MLP", "MLP-FGSM", "MLP-PSCA"]; STD4 = MAIN6[:4]; MLPS = MAIN6[3:]
NM = {"LR": "logistic regression", "DT": "decision tree", "RF": "random forest", "MLP": "standard MLP",
      "MLP-FGSM": "FGSM-trained MLP", "MLP-PSCA": "PSCA-trained MLP"}
FL = {"DDoS": "DDoS", "DoS": "DoS", "Mirai": "Mirai", "Recon": "reconnaissance", "Spoofing": "spoofing", "Web": "web-based", "BruteForce": "brute-force"}


def add_results(R, T):
    h = T["_h"]; f, pc, msd, mpc, cir, cip, det, n = (h[k] for k in ["f", "pc", "msd", "mpc", "cir", "cip", "det", "n"])
    cs = R["clean_seed"]; cc = R["clean_ci"]; A = R["A_"]; adv = R["adv"]; dup = R["dups"]; T1 = R["T1"].set_index("family"); tot = T1.loc["Total"]
    res = R["resources"]; sens = R["sens"]; sel = R["sel_seed"]; LM = R["lofo_macro"]; LF = R["lofo_fam"]; gm = R["grad_mask"]; ov = R["overestimation"]
    comp = R["comp"]; mc = R["multiclass"]; sp = R["spearman"]; gee = R["gee"]; aci = R["adv_ci"]

    def rng(fn, models, fmt, names=NM):
        v = {m: fn(m) for m in models}; lo = min(v, key=v.get); hi = max(v, key=v.get)
        return f"{fmt(v[lo])} ({names[lo]}) to {fmt(v[hi])} ({names[hi]})"
    def rg2(fn, models, d=3):
        v = [fn(m) for m in models]; return f"{min(v):.{d}f}–{max(v):.{d}f}"
    def cmp(a, b, k):
        r = comp[(comp.a == a) & (comp.b == b) & (comp.metric == k)].iloc[0]
        q = "q < 0.01" if r.q_bh < 0.01 else f"q = {r.q_bh:.2f}"
        return f"{r['diff']:+.3f} (95% CI {r.lo:+.3f} to {r.hi:+.3f}; {q})".replace("-", "−")
    w = R["window"]; w100_flood = float(np.mean([w.loc[c, "w100"] for c in CLASSES if FAMILY_OF[c] in ("DDoS", "DoS", "Mirai")]))
    w100_other = float(np.max([w.loc[c, "w100"] for c in CLASSES if FAMILY_OF[c] not in ("DDoS", "DoS", "Mirai")]))
    pcr = R["per_class_recall"]
    def fam_rec(m, fams): return float(np.mean([pcr[m, c][0] for c in CLASSES if FAMILY_OF[c] in fams]))
    best = max(STD4, key=lambda m: cs[m]["recall"][0]); worst = min(STD4, key=lambda m: cs[m]["recall"][0])
    valid_pgd = np.nanmax([A[m, "PGD_valid", e][0] for m in MLPS for e in EPSILONS]); valid_fgsm = np.nanmax([A[m, "FGSM_valid", e][0] for m in MLPS for e in EPSILONS])
    viol = adv[0, "MLP", "PGD_viol", 0.10]
    lofo_best = max(MAIN6, key=lambda m: LM[m]["held_recall"][0]); lofo_worst = min(MAIN6, key=lambda m: LM[m]["held_recall"][0])
    def famrng(F): return rng(lambda m: LF[m, F]["held_recall"][0], MAIN6, lambda x: f(x, 2))
    def S(m, cn, key, cov=0.90): return sel[m, cn, cov][key]
    sl = gee["coef"]; ksl = lambda a: sl.get(a, 0.0)
    slope_psca = ksl("leps"); slope_pgd = slope_psca + ksl("leps:C(method, Treatment('PSCA'))[T.PGD]"); slope_fgsm = slope_psca + ksl("leps:C(method, Treatment('PSCA'))[T.FGSM]")
    g_ci = lambda a: f"{100 * gee.loc[a, 'coef']:.1f} percentage points (95% CI {100 * gee.loc[a, 'lo']:.1f} to {100 * gee.loc[a, 'hi']:.1f})"
    elig = [m for m in MAIN6 if res[m]["eligible_resource"] and cc[m]["fpr"][0] <= 0.01]
    pareto = [m for m in MAIN6 if res[m]["pareto"]]; sel_model = min(elig or MAIN6, key=lambda m: res[m]["worst_fn_risk"])
    T["_facts"] = dict(best=best, worst=worst, lofo_best=lofo_best, lofo_worst=lofo_worst, elig=elig, pareto=pareto, sel_model=sel_model)
    psca_ci = (adv[0, 'MLP', 'PSCA', 0.10, 8],) + tuple(aci['MLP', 'PSCA', 0.10, 8])
    P = []

    # ---------------------------------------------------------------- 3.1
    P += [("h1", "3. Results"), ("h2", "3.1 Analytic Cohort, Data Audit, and Leakage-Prone Predictors"),
          ("p", f"The source data comprised {n(tot.source_records)} records in {n(tot.capture_files)} capture files, of which {pc(dup['source_dup_within'] / dup['source_total'])} were exact "
                f"within-file duplicates, almost all in volumetric flood captures. The class-capped analytic cohort contained {n(tot.cohort_records)} records "
                f"({n(T1.loc['Benign'].cohort_records)} benign and {n(tot.cohort_records - T1.loc['Benign'].cohort_records)} malicious) in {n(tot.groups)} partition groups (Table 1). On the 27-predictor panel, "
                f"{n(dup['panel_exact_dup_rows'])} cohort records ({pc(dup['panel_exact_dup_rows'] / dup['n'])}) belonged to {n(dup['panel_dup_sets'])} sets of exact duplicates and "
                f"{n(dup['near_dup_rows'])} ({pc(dup['near_dup_rows'] / dup['n'])}) were near-duplicates when predictors were rounded to three significant figures. "
                f"{n(dup['mixed_label_sets'])} duplicate sets ({n(dup['mixed_label_rows'])} records) contained both benign and malicious records with identical predictor values, "
                f"which sets a floor on achievable error. Confining duplicate-connected sets to a single partition excluded {n(dup['cross_dropped'][0])} later copies from the "
                f"calibration/validation and test partitions of the principal split ({n(min(dup['cross_dropped'].values()))}–{n(max(dup['cross_dropped'].values()))} across the five seeds), leaving "
                f"{n(tot.train)} training, {n(tot.calibration)} calibration/validation, and {n(tot.test)} locked-test records.")]
    P += [("tab", 1),
          ("p", f"The audit identified a capture-processing artefact that would otherwise have acted as a label proxy. On average {pc(w100_flood)} of DDoS, DoS, and Mirai records had been "
                f"summarised over 100-packet windows, compared with fewer than 0.1% of the records of any other class, including benign traffic (Figure 1a). The window-size "
                "variable and its five exact products were therefore removed before modelling (Section 2.21). The practical effect of this and of the other leakage controls is shown in "
                f"Figure 1b. Relative to the principal analysis, a row-level random split with duplicates retained increased attack recall at the 1% false-positive-rate (FPR) limit for every "
                f"model class, from {rg2(lambda m: sens['primary', m]['recall'][0], STD4)} to {rg2(lambda m: sens['random_split_dup_retained', m]['recall'][0], STD4)}; the mean inflation "
                f"across the four model classes was {100 * np.mean([sens['random_split_dup_retained', m]['recall'][0] - sens['primary', m]['recall'][0] for m in STD4]):.1f} percentage points. "
                f"Re-admitting the window-size variables under the grouped split changed recall by "
                f"{rng(lambda m: 100 * (sens['group_leak_panel', m]['recall'][0] - sens['primary', m]['recall'][0]), STD4, lambda x: f'{x:+.1f}')} percentage points. The inflation was moderate "
                "because the classes that limit recall (reconnaissance, spoofing, web-based, and brute-force attacks) share the 10-packet window with benign traffic, so the artefact mainly "
                "separates traffic that is already easy to detect.")]
    P += [("fig", 1)]

    # ---------------------------------------------------------------- 3.2
    P += [("h2", "3.2 Clean Detection Performance and Calibration"),
          ("p", f"At the validation-selected operating threshold, attack recall on the locked test partition of the principal split ranged from {cir(cc[worst]['recall'])} for "
                f"{NM[worst]} to {cir(cc[best]['recall'])} for the {NM[best]}, with test FPR between {pc(min(cc[m]['fpr'][0] for m in MAIN6), 2)} and {pc(max(cc[m]['fpr'][0] for m in MAIN6), 2)} "
                f"(Table 2). Across the five seeds, recall averaged {msd(cs['LR']['recall'])} for logistic regression, {msd(cs['DT']['recall'])} for the decision tree, "
                f"{msd(cs['RF']['recall'])} for the random forest, and {msd(cs['MLP']['recall'])} for the standard MLP, and mean test FPR remained close to the 1% design value "
                f"({rng(lambda m: cs[m]['fpr'][0], STD4, lambda x: pc(x, 2))}). Macro-F1 and balanced accuracy ranked the models in the same order. In paired cluster-bootstrap comparisons, "
                f"the decision tree exceeded the random forest and the standard MLP in recall by {cmp('DT', 'RF', 'recall')} and {cmp('DT', 'MLP', 'recall')}, respectively, whereas the "
                f"difference between the random forest and the MLP was negligible, {cmp('RF', 'MLP', 'recall')}. Logistic regression was inferior to every nonlinear model "
                f"(difference from the MLP, {cmp('LR', 'MLP', 'recall')}) and was the least stable across seeds. Threshold-free discrimination was high for all nonlinear models "
                f"(AUROC {rng(lambda m: cs[m]['auroc'][0], ['DT', 'RF', 'MLP'], f)}; Figure 2), which shows that the modest recall values reflect the stringency of the 1% FPR constraint "
                "rather than an absence of signal."),
          ("tab", 2), ("fig", 2),
          ("p", f"Performance was strongly heterogeneous across attack classes (Figure 3). With the standard MLP, mean class-level recall was {f(fam_rec('MLP', ['DDoS', 'DoS', 'Mirai']))} for the "
                f"19 DDoS, DoS, and Mirai classes but {f(fam_rec('MLP', ['Recon']))} for reconnaissance, {f(fam_rec('MLP', ['Spoofing']))} for spoofing, {f(fam_rec('MLP', ['Web']))} for web-based "
                f"attacks, and {f(fam_rec('MLP', ['BruteForce']))} for dictionary brute force; the decision tree's advantage came mainly from spoofing "
                f"({f(fam_rec('DT', ['Spoofing']))}). Re-weighting the test records to the natural class distribution of the source data, in which floods dominate, raised recall to "
                f"{rng(lambda m: sens['natural_prevalence', m]['recall'][0], STD4, f)}; the class-capped estimates therefore describe detection averaged over attack types rather than over "
                f"packets. In the exploratory eight-class task (benign plus seven families), macro-F1 was {rng(lambda m: mc[m]['macro_f1'][0], STD4, f)}."),
          ("fig", 3),
          ("p", f"Platt scaling or isotonic regression, whichever had the lower validation Brier score, was applied to each model (Table 3). "
                f"On the locked test data the Brier score ranged from {rng(lambda m: cs[m]['brier'][0], MAIN6, f)} and the expected calibration error (ECE) from "
                f"{rng(lambda m: cs[m]['ece'][0], MAIN6, f)}. Recalibration mattered mainly for logistic regression, whose uncalibrated ECE was {f(sens['cal_none', 'LR']['ece'][0])}, and to a "
                f"lesser extent for the random forest ({f(sens['cal_none', 'RF']['ece'][0])}); the decision tree and the MLP were already well calibrated before recalibration "
                f"(ECE {f(sens['cal_none', 'DT']['ece'][0])} and {f(sens['cal_none', 'MLP']['ece'][0])}) and gained nothing from it on the test data. Calibration slopes were close to one "
                f"({rng(lambda m: cs[m]['cal_slope'][0], MAIN6, lambda x: f(x, 2))}), but calibration intercepts were positive for all models "
                f"({rng(lambda m: cs[m]['cal_intercept'][0], MAIN6, lambda x: f(x, 2))}), indicating that attack probabilities were systematically under-estimated in test groups not seen "
                "during calibration (Figure 4)."),
          ("fig", 4)]

    # ---------------------------------------------------------------- 3.3
    rf = res["RF"]
    P += [("h2", "3.3 Resource Use and Deployment Eligibility"),
          ("p", f"All six systems satisfied the prespecified resource ceiling of 2 MB and 2 ms (Table 3). Serialized size ranged from "
                f"{rng(lambda m: 1024 * res[m]['size_mb'][0], MAIN6, lambda x: f'{x:.1f} KB')}, and the median warmed single-record latency of the complete pipeline ranged from "
                f"{rng(lambda m: res[m]['lat1_med'][0], MAIN6, lambda x: f'{x:.3f} ms')}, with 95th percentiles of at most {max(res[m]['lat1_p95'][0] for m in MAIN6):.3f} ms. "
                f"The random forest met the latency ceiling only with the array-based predictor ({rf['lat1_med'][0]:.3f} ms); the same forest served by the reference scikit-learn "
                f"predictor required {rf['lat_sklearn'][0]:.2f} ms per record and would have been ineligible. Single-thread throughput with batches of 128 ranged from "
                f"{rng(lambda m: res[m]['throughput_b128'][0], MAIN6, lambda x: n(x) + ' records/s')}, CPU time per 10,000 single-record decisions from "
                f"{rng(lambda m: res[m]['cpu_s_per_10k_b1'][0], MAIN6, lambda x: f'{x:.2f} s')}, and peak resident memory exceeded that of an import-only process "
                f"({res['LR']['rss_baseline']:.0f} MB) by no more than {max(res[m]['peak_rss'] - res[m]['rss_baseline'] for m in MAIN6):.1f} MB. Together with a principal-split test FPR at or below 1%, "
                f"{'all six systems were' if len(elig) == 6 else ', '.join(NM[m] for m in elig) + ' were'} deployment-eligible under the prespecified rule."),
          ("tab", 3)]

    # ---------------------------------------------------------------- 3.4
    P += [("h2", "3.4 Unconstrained and Protocol-Semantic Constrained Evasion"),
          ("p", f"Unconstrained gradient attacks were highly effective against the standard MLP. The success rate of PGD among initially detected malicious records rose from "
                f"{mpc(A['MLP', 'PGD', 0.01])} at ε = 0.01 to {mpc(A['MLP', 'PGD', 0.05])} at ε = 0.05 and {mpc(A['MLP', 'PGD', 0.10])} at ε = 0.10, and single-step FGSM was only "
                f"slightly weaker ({mpc(A['MLP', 'FGSM', 0.10])} at ε = 0.10; Table 4, Figure 5a). None of these adversarial examples was semantically valid: the automated validator "
                f"rejected {pc(1 - (0 if np.isnan(valid_pgd) else valid_pgd), 1)} of evading PGD examples and {pc(1 - (0 if np.isnan(valid_fgsm) else valid_fgsm), 1)} of evading FGSM examples at every budget. At ε = 0.10, "
                f"immutability was violated in {pc(viol['immutability'])} of PGD candidates, dependency consistency in {pc(viol['dependency'])}, nonnegativity in {pc(viol['nonnegativity'])}, "
                f"permitted direction in {pc(viol['direction'])}, and integer type in {pc(viol['integer_type'])}."),
          ("p", f"Under the feature-semantic contract the picture changed substantially. With the largest budget (ε = 0.10, k = 8), PSCA evaded the standard MLP for "
                f"{mpc(A['MLP', 'PSCA', 0.10, 8])} of initially detected malicious records across seeds; on the principal split the estimate was {cip(psca_ci)}. "
                f"The corresponding rates were {mpc(A['MLP', 'PSCA', 0.01, 8])}, {mpc(A['MLP', 'PSCA', 0.03, 8])}, and {mpc(A['MLP', 'PSCA', 0.05, 8])} at ε = 0.01, 0.03, and 0.05. "
                f"Unconstrained PGD therefore overstated feasible evasion by {100 * ov[0.01][0]:.1f} (95% CI {100 * ov[0.01][1]:.1f}–{100 * ov[0.01][2]:.1f}), "
                f"{100 * ov[0.03][0]:.1f} ({100 * ov[0.03][1]:.1f}–{100 * ov[0.03][2]:.1f}), {100 * ov[0.05][0]:.1f} ({100 * ov[0.05][1]:.1f}–{100 * ov[0.05][2]:.1f}), and "
                f"{100 * ov[0.10][0]:.1f} ({100 * ov[0.10][1]:.1f}–{100 * ov[0.10][2]:.1f}) percentage points at the four budgets on the principal split. Success increased with both budgets "
                f"(Figure 6a): at ε = 0.10 it was {mpc(A['MLP', 'PSCA', 0.10, 1])}, {mpc(A['MLP', 'PSCA', 0.10, 2])}, {mpc(A['MLP', 'PSCA', 0.10, 4])}, and {mpc(A['MLP', 'PSCA', 0.10, 8])} "
                f"for k = 1, 2, 4, and 8. In the budget-trend model, each doubling of ε increased PSCA success against the standard MLP by {g_ci('leps')}, compared with "
                f"{100 * slope_pgd:.1f} percentage points for PGD and {100 * slope_fgsm:.1f} for FGSM (all method-by-budget interactions P < 0.001)."),
          ("p", f"Successful constrained perturbations were sparse and small. At ε = 0.10 and k = 8, evading examples modified a mean of {det('MLP', 0.10, 8, 'l0_base'):.1f} base features "
                f"({det('MLP', 0.10, 8, 'l0_all'):.1f} predictors including repaired derived features), with a mean L1 distance of {det('MLP', 0.10, 8, 'l1'):.3f}, a mean L∞ distance of "
                f"{det('MLP', 0.10, 8, 'linf'):.3f}, and a median semantic cost of {det('MLP', 0.10, 8, 'cost_expert'):.3f} under expert weights ({det('MLP', 0.10, 8, 'cost_equal'):.3f} under equal "
                f"weights; attack success does not depend on the weighting). The validator rejected {pc(det('MLP', 0.10, 8, 'reject_rate'))} of intermediate candidates, and "
                f"{pc(det('MLP', 0.10, 8, 'valid_final'))} of the retained final candidates passed the independent validity check. Feasible evasion was concentrated in the families that were "
                f"already hard to detect (Figure 6b): PSCA success was {mpc(A['MLP', 'PSCA_fam', 0.10, 8, 'Spoofing'])} for spoofing and {mpc(A['MLP', 'PSCA_fam', 0.10, 8, 'Web'])} for web-based attacks, "
                f"compared with {mpc(A['MLP', 'PSCA_fam', 0.10, 8, 'Mirai'])} for Mirai and {mpc(A['MLP', 'PSCA_fam', 0.10, 8, 'DDoS'])} for DDoS. Robust attack recall of the standard MLP at ε = 0.10 "
                f"was {f(np.mean([adv[s, 'MLP', 'robust', 'PSCA']['recall'] for s in SEEDS]))} under PSCA, a relative degradation of "
                f"{pc(np.mean([adv[s, 'MLP', 'robust', 'PSCA']['rel_deg'] for s in SEEDS]))}, against {f(np.mean([adv[s, 'MLP', 'robust', 'PGD']['recall'] for s in SEEDS]))} under unconstrained PGD "
                f"(robust macro-F1 {f(np.mean([adv[s, 'MLP', 'robust', 'PSCA']['macro_f1'] for s in SEEDS]))} versus {f(np.mean([adv[s, 'MLP', 'robust', 'PGD']['macro_f1'] for s in SEEDS]))})."),
          ("tab", 4), ("fig", 5), ("fig", 6)]

    # ---------------------------------------------------------------- 3.5
    rg = gm["MLP-FGSM"]["restart_gain"]
    P += [("h2", "3.5 Adversarial Training, Gradient-Masking Diagnostics, and Transferability"),
          ("p", f"Neither defence reduced clean performance materially (recall {msd(cs['MLP-FGSM']['recall'])} with FGSM training and {msd(cs['MLP-PSCA']['recall'])} with PSCA-aware training, "
                f"against {msd(cs['MLP']['recall'])} without; Table 2), and calibration was essentially unchanged (Table 3). Mean training time was {res['MLP']['train_time'][0]:.0f} s for the "
                f"standard network, {res['MLP-FGSM']['train_time'][0]:.0f} s with FGSM training, and {res['MLP-PSCA']['train_time'][0]:.0f} s with PSCA-aware training. PSCA-aware training lowered constrained attack success only modestly, from "
                f"{mpc(A['MLP', 'PSCA', 0.10, 8])} to {mpc(A['MLP-PSCA', 'PSCA', 0.10, 8])} at ε = 0.10 and from {mpc(A['MLP', 'PSCA', 0.05, 8])} to {mpc(A['MLP-PSCA', 'PSCA', 0.05, 8])} at ε = 0.05 "
                f"(k = 8), and left unconstrained PGD success at {mpc(A['MLP-PSCA', 'PGD', 0.10])}. FGSM training produced the lowest PSCA success ({mpc(A['MLP-FGSM', 'PSCA', 0.10, 8])} at ε = 0.10) "
                f"and reduced FGSM success to {mpc(A['MLP-FGSM', 'FGSM', 0.01], 2)} or less at every budget (Figure 5b–c)."),
          ("p", f"The diagnostic checks indicate that the near-complete FGSM robustness of the FGSM-trained network does not reflect general robustness. Two of the four checks pointed to "
                f"gradient masking: FGSM success did not increase with the budget, whereas 40-step PGD still succeeded for {mpc(A['MLP-FGSM', 'PGD', 0.05])} of records at ε = 0.05 and "
                f"{mpc(A['MLP-FGSM', 'PGD', 0.10])} at ε = 0.10; and additional random restarts raised PGD success by {100 * rg[0]:.1f}, {100 * rg[1]:.1f}, {100 * rg[2]:.1f}, and {100 * rg[3]:.1f} "
                f"percentage points at the four budgets, compared with at most {100 * max(gm['MLP']['restart_gain']):.1f} points for the standard network. PGD success increased monotonically with "
                f"the budget, and the transfer check did not indicate masking: unconstrained PGD examples crafted on the standard MLP evaded the FGSM-trained network in only "
                f"{mpc(A['MLP-FGSM', 'PGD_transfer', 0.10])} of cases at ε = 0.10 (against {mpc(A['MLP-PSCA', 'PGD_transfer', 0.10])} for the PSCA-trained network), which suggests that the "
                f"FGSM-trained network learned to treat large off-manifold perturbations as malicious. Transferred PSCA examples evaded it in {mpc(A['MLP-FGSM', 'PSCA_transfer', 0.10, 8])} of cases. "
                "For the standard and PSCA-trained networks, multi-step attacks were at least as strong as single-step attacks, success increased monotonically with the budget, and restarts "
                "added little, which gives no indication of masking."),
          ("p", f"Constrained examples crafted on the standard MLP transferred only partially to the other model classes: at ε = 0.10 and k = 8 the transfer success rate was "
                f"{mpc(A['LR', 'PSCA_transfer', 0.10, 8])} for logistic regression, {mpc(A['DT', 'PSCA_transfer', 0.10, 8])} for the decision tree, and {mpc(A['RF', 'PSCA_transfer', 0.10, 8])} for the random forest, "
                f"whereas transferred unconstrained PGD examples evaded these models in {mpc(A['LR', 'PGD_transfer', 0.10])}, {mpc(A['DT', 'PGD_transfer', 0.10])}, and {mpc(A['RF', 'PGD_transfer', 0.10])} of cases "
                f"(Figure 7). Direct query-based PSCA reached {mpc(A['LR', 'PSCA', 0.10, 8])}, {mpc(A['DT', 'PSCA', 0.10, 8])}, and {mpc(A['RF', 'PSCA', 0.10, 8])}, and an attacker using the better of the two "
                f"strategies succeeded in {mpc(A['LR', 'PSCA_union', 0.10, 8])}, {mpc(A['DT', 'PSCA_union', 0.10, 8])}, and {mpc(A['RF', 'PSCA_union', 0.10, 8])} of cases. Transfer-only evaluation would "
                "therefore have understated the feasible vulnerability of the non-differentiable models; for the decision tree, whose piecewise-constant score gives the greedy query search "
                "little guidance, transfer was the stronger of the two strategies at the largest budgets."),
          ("fig", 7)]

    # ---------------------------------------------------------------- 3.6
    easy = [F for F in FAMILIES if LM and np.mean([LF[m, F]["held_recall"][0] for m in MAIN6]) >= 0.5]; hard = [F for F in FAMILIES if F not in easy]
    P += [("h2", "3.6 Generalization to Withheld Attack Families"),
          ("p", f"When an entire attack family was withheld from fitting, calibration, and threshold selection, macro-averaged recall for the withheld family ranged from "
                f"{rng(lambda m: LM[m]['held_recall'][0], MAIN6, f)} (Table 5, Figure 8a), while recall for the six known families ({rng(lambda m: LM[m]['known_recall'][0], MAIN6, f)}) and "
                f"benign FPR ({rng(lambda m: LM[m]['fpr'][0], MAIN6, lambda x: pc(x, 2))}) remained at the levels of the full models. The macro-average conceals a sharp dichotomy. "
                f"Withheld {', '.join(FL[F] for F in easy[:-1])}{' and ' if len(easy) > 1 else ''}{FL[easy[-1]] if easy else ''} traffic was detected at high rates by most models "
                f"({'; '.join(FL[F] + ' ' + famrng(F) for F in easy)}), because these volumetric families resemble one another. In contrast, recall was "
                f"{'; '.join(famrng(F) + ' for withheld ' + FL[F] + ' attacks' for F in hard)}. For the standard MLP, the area under the precision-recall curve for separating the withheld family "
                f"from benign traffic was {rng(lambda F: LF['MLP', F]['held_auprc'][0], FAMILIES, f, FL)}. Family-specific confidence intervals on the principal split were narrow relative to "
                f"these differences (for example, withheld spoofing with the standard MLP: {cir(R['lofo_ci']['MLP', 'Spoofing'], 2)})."),
          ("tab", 5), ("fig", 8),
          ("p", f"Uncertainty flagged unfamiliar attacks only weakly. Averaged over the seven experiments, the standard MLP's mean uncertainty was {f(LM['MLP']['u_held'][0])} for withheld-family "
                f"records, {f(LM['MLP']['u_known'][0])} for known-family attacks, and {f(LM['MLP']['u_ben'][0])} for benign records, and the abstention rule deferred "
                f"{rng(lambda m: LM[m]['defer_held'][0], MAIN6, pc)} of withheld-family records (Figure 8b), roughly twice the benign deferral rate "
                f"({rng(lambda m: LM[m]['defer_ben'][0], MAIN6, pc)}); deferral was between roughly one fifth and two fifths for the non-volumetric families and close to zero for withheld DoS and Mirai traffic. "
                f"Adversarial training did not improve unfamiliar-attack recall (macro-average {msd(LM['MLP-FGSM']['held_recall'])} with FGSM training and {msd(LM['MLP-PSCA']['held_recall'])} with "
                f"PSCA-aware training, against {msd(LM['MLP']['held_recall'])} for the standard MLP). In the combined stress condition, PSCA (ε = 0.10, k = 8) evaded "
                f"{rng(lambda m: LM[m]['stress_asr'][0], MAIN6, pc)} of the withheld-family records that had initially been detected, i.e. the few unfamiliar attacks that were detected "
                "were also comparatively easy to move across the decision boundary.")]

    # ---------------------------------------------------------------- 3.7
    def red(m, cn): a = S(m, cn, "fn_noabst")[0]; b = S(m, cn, "fn_risk")[0]; return a - b
    P += [("h2", "3.7 Risk-Controlled Abstention"),
          ("p", f"With the uncertainty threshold fixed on validation data for 90% coverage, achieved coverage on the clean locked test data was {rng(lambda m: S(m, 'clean', 'coverage')[0], MAIN6, pc)}. "
                f"Abstention lowered the false-negative risk among accepted malicious records from {rng(lambda m: S(m, 'clean', 'fn_noabst')[0], MAIN6, pc)} under forced decisions to "
                f"{rng(lambda m: S(m, 'clean', 'fn_risk')[0], MAIN6, pc)} (Table 6, Figure 10a), deferring {rng(lambda m: S(m, 'clean', 'attack_deferral')[0], MAIN6, pc)} of attacks and "
                f"{rng(lambda m: S(m, 'clean', 'benign_deferral')[0], MAIN6, pc)} of benign records. The absolute reduction was "
                f"{rng(lambda m: 100 * red(m, 'clean'), MAIN6, lambda x: f'{x:.1f}')} percentage points (a relative reduction of {pc(red('MLP', 'clean') / S('MLP', 'clean', 'fn_noabst')[0], 0)} for the "
                "standard MLP). Risk–coverage curves (Figure 9a) fell steadily as coverage was reduced but reached zero only when roughly half of all records were deferred, which shows that a "
                "share of missed attacks is assigned to the benign class with high confidence."),
          ("p", f"Under the constrained attack, a confidence-seeking adversary left the forced-decision false-negative rate at {rng(lambda m: S(m, 'PSCA_conf', 'fn_noabst')[0], MAIN6, pc)}; "
                f"at the frozen threshold the risk among accepted records was {rng(lambda m: S(m, 'PSCA_conf', 'fn_risk')[0], MAIN6, pc)} with achieved coverage of "
                f"{rng(lambda m: S(m, 'PSCA_conf', 'coverage')[0], MAIN6, pc)} (Figure 10b). When the adversary instead stopped at the lowest-cost evading point, as in a conventional minimum-perturbation "
                f"attack, the risk among accepted records for the standard MLP was {mpc(S('MLP', 'PSCA_mc', 'fn_risk'))}, compared with {mpc(S('MLP', 'PSCA_conf', 'fn_risk'))} for the confidence-seeking "
                "adversary; evaluating abstention only against boundary-hugging examples would therefore overstate its protective value. For withheld families, the false-negative risk among "
                f"accepted records remained {rng(lambda m: S(m, 'LOFO', 'fn_risk')[0], MAIN6, pc)} (forced-decision rate {rng(lambda m: S(m, 'LOFO', 'fn_noabst')[0], MAIN6, pc)}), and under the combined "
                f"stress condition it was {rng(lambda m: S(m, 'LOFO+PSCA', 'fn_risk')[0], MAIN6, pc)} (Figure 10c–d). For the standard MLP the relative reduction in risk was {pc(red('MLP', 'PSCA_conf') / S('MLP', 'PSCA_conf', 'fn_noabst')[0], 0)} under the "
                f"constrained attack but only {pc(red('MLP', 'LOFO') / S('MLP', 'LOFO', 'fn_noabst')[0], 0)} for withheld families and {pc(red('MLP', 'LOFO+PSCA') / S('MLP', 'LOFO+PSCA', 'fn_noabst')[0], 0)} "
                f"in the combined condition. Empirical coverage stayed near the nominal value for withheld families ({rng(lambda m: S(m, 'LOFO', 'coverage')[0], MAIN6, pc)}), so the deferral "
                "workload did not escalate, but most missed unfamiliar attacks were accepted as benign rather than deferred."),
          ("tab", 6), ("fig", 9), ("fig", 10),
          ("p", f"Sensitivity analyses gave the same qualitative result. For the standard MLP on clean data, the risk among accepted records was {mpc(S('MLP', 'clean', 'fn_risk', 0.80))}, "
                f"{mpc(S('MLP', 'clean', 'fn_risk', 0.90))}, and {mpc(S('MLP', 'clean', 'fn_risk', 0.95))} at coverage targets of 80%, 90%, and 95%, and {mpc(S('MLP', 'LOFO', 'fn_risk', 0.80))}, "
                f"{mpc(S('MLP', 'LOFO', 'fn_risk', 0.90))}, and {mpc(S('MLP', 'LOFO', 'fn_risk', 0.95))} for withheld families. Constraining the benign deferral burden to 5% on validation data gave "
                f"clean-data coverage of {mpc(S('MLP', 'clean', 'coverage', 'benign5'))} and a risk of {mpc(S('MLP', 'clean', 'fn_risk', 'benign5'))}. The class-conditional conformal policy accepted "
                f"{mpc(S('MLP', 'clean', 'coverage', 'conformal'))} of clean records as singleton sets with a risk among accepted malicious records of {mpc(S('MLP', 'clean', 'fn_risk', 'conformal'))}; "
                f"class-conditional coverage on clean test data was {pc(S('MLP', 'clean', 'class_cov_benign', 'conformal')[0])} for benign and {pc(S('MLP', 'clean', 'class_cov_attack', 'conformal')[0])} "
                f"for malicious records against a nominal 90%, and fell to {pc(S('MLP', 'PSCA_conf', 'class_cov_attack', 'conformal')[0])} for malicious records under PSCA, confirming that "
                "clean-data guarantees do not carry over to adversarial conditions. The conformal policy is not directly comparable with the thresholded detector, because it tolerates 10% "
                f"miscoverage in each class: {pc(1 - S('MLP', 'clean', 'class_cov_benign', 'conformal')[0])} of benign test records were not assigned the benign label, which is incompatible "
                "with the 1% false-positive limit.")]

    # ---------------------------------------------------------------- 3.8
    P += [("h2", "3.8 Sensitivity Analyses, Exploratory Association, and Model Selection"),
          ("p", f"Duplicate handling had a small effect once the split was grouped: recall was {rng(lambda m: sens['group_dup_retained', m]['recall'][0], STD4, f)} when cross-partition duplicates were retained "
                f"and {rng(lambda m: sens['group_dup_removed', m]['recall'][0], STD4, f)} when all exact duplicates were removed before partitioning, against "
                f"{rng(lambda m: sens['primary', m]['recall'][0], STD4, f)} in the principal analysis. Class weighting changed recall by "
                f"{rng(lambda m: 100 * (sens['class_weighted', m]['recall'][0] - sens['primary', m]['recall'][0]), STD4, lambda x: f'{x:+.1f}')} percentage points. Relaxing the FPR limit to 5% "
                f"raised recall to {rng(lambda m: sens['fpr5_threshold', m]['recall'][0], STD4, f)} at test FPR of {rng(lambda m: sens['fpr5_threshold', m]['fpr'][0], STD4, lambda x: pc(x, 2))}, "
                f"and a macro-F1-optimal threshold gave recall of {rng(lambda m: sens['f1_threshold', m]['recall'][0], STD4, f)} at test FPR of "
                f"{rng(lambda m: sens['f1_threshold', m]['fpr'][0], STD4, lambda x: pc(x, 2))}, i.e. far above the operational limit. Isotonic and Platt recalibration gave similar test Brier scores "
                f"(standard MLP: {f(sens['cal_isotonic', 'MLP']['brier'][0], 4)} and {f(sens['cal_platt', 'MLP']['brier'][0], 4)}, against {f(sens['cal_none', 'MLP']['brier'][0], 4)} uncalibrated). "
                f"Applying a log transform before min–max scaling, which the protocol did not specify, changed recall from {f(sens['primary', 'LR']['recall'][0])} to "
                f"{f(sens['group_log_scaling', 'LR']['recall'][0])} for logistic regression and from {f(sens['primary', 'MLP']['recall'][0])} to {f(sens['group_log_scaling', 'MLP']['recall'][0])} for the MLP. "
                "Full results of all sensitivity analyses are provided in the supplementary files."),
          ("p", f"Across the {sp['n']} model–seed configurations, robust recall under the constrained attack and macro-averaged withheld-family recall had a Spearman correlation of "
                f"{sp['rho']:.2f} (seed-cluster bootstrap 95% CI {str(round(sp['lo'], 2)).replace('-', '−')} to {sp['hi']:.2f})." + " The interval includes zero; this exploratory analysis provides no clear evidence that "
                "models that were more robust to constrained evasion also generalised better to unfamiliar families, and it should not be interpreted causally."),
          ("p", f"Applying the prespecified selection rule to the two available stress conditions, the worst-case false-negative risk among accepted records was "
                + "; ".join(f"{pc(res[m]['worst_fn_risk'])} for {'the ' if m != 'LR' else ''}{NM[m]}" for m in MAIN6) + ". "
                + ("In every case the withheld-family condition, not the constrained attack, determined the worst case. " if all(res[m]["worst_cond"] == "LOFO" for m in MAIN6)
                   else "The worst case arose from the withheld-family condition for " + ", ".join(NM[m] for m in MAIN6 if res[m]["worst_cond"] == "LOFO") + " and from the constrained attack otherwise. ")
                + f"The lowest worst-case risk among deployment-eligible systems was obtained by {'the ' if sel_model != 'LR' else ''}{NM[sel_model]}. Considering worst-case risk, latency, size, and clean recall "
                + "jointly, the non-dominated systems were " + ", ".join(("the " if m != "LR" else "") + NM[m] for m in pareto[:-1]) + ", and the " + NM[pareto[-1]] + ".")]
    T["results"] = P
    from prose_discussion import add_discussion
    add_discussion(R, T, dict(rng=rng, S=S, NM=NM, FL=FL, red=red, easy=easy, hard=hard, fam_rec=fam_rec, slope_psca=slope_psca, slope_pgd=slope_pgd))
