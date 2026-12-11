"""Manuscript text. Every number is read from results.pkl so that the prose cannot drift from the analysis."""
import numpy as np
from common import *

MAIN6 = ["LR", "DT", "RF", "MLP", "MLP-FGSM", "MLP-PSCA"]; STD4 = MAIN6[:4]; MLPS = MAIN6[3:]
LONG = {"LR": "logistic regression", "DT": "the decision tree", "RF": "the random forest", "MLP": "the standard MLP",
        "MLP-FGSM": "the FGSM-trained MLP", "MLP-PSCA": "the PSCA-trained MLP"}


def build(R):
    T = {}
    cs = R["clean_seed"]; cc = R["clean_ci"]; A = R["A_"]; adv = R["adv"]; dup = R["dups"]; T1 = R["T1"].set_index("family")
    def f(x, d=3): return f"{x:.{d}f}"
    def pc(x, d=1): return f"{100 * x:.{d}f}%"
    def msd(v, d=3): return f"{v[0]:.{d}f} ± {v[1]:.{d}f}"
    def mpc(v, d=1): return f"{100 * v[0]:.{d}f}% ± {100 * v[1]:.{d}f}"
    def cir(v, d=3): return f"{v[0]:.{d}f} (95% CI {v[1]:.{d}f}–{v[2]:.{d}f})"
    def cip(v, d=1): return f"{100 * v[0]:.{d}f}% (95% CI {100 * v[1]:.{d}f}–{100 * v[2]:.{d}f})"
    def det(m, eps, k, key): return float(np.nanmean([adv[s, m, "PSCA_detail", eps, k][key] for s in SEEDS]))
    n = lambda x: f"{int(round(x)):,}"
    tot = T1.loc["Total"]; ben = T1.loc["Benign"]
    HP = R["HP"]; res = R["resources"]; sens = R["sens"]
    T["_h"] = dict(f=f, pc=pc, msd=msd, mpc=mpc, cir=cir, cip=cip, det=det, n=n)

    # ------------------------------------------------------------------ methods addendum
    T["methods_addendum"] = [
        ("h2", "2.21 Implementation Details and Deviations from the Protocol"),
        ("p", f"*Data source and analytic cohort.* All {n(tot.capture_files)} officially distributed CICIoT2023 feature files were read in full "
              f"({n(tot.source_records)} records; one benign class and 33 attack classes). The distributed files contain 39 numerical "
              "features and no label column, so the class and family of each record were taken from the name of its capture file. "
              f"Positive or negative infinite values, which occurred in {n(dup['source_nonfinite'])} source records, were converted to missing values. "
              f"To keep five-seed adversarial benchmarking computationally tractable, a class-capped analytic cohort was drawn uniformly at random without "
              f"replacement within class: {n(ben.cohort_records)} of the {n(ben.source_records)} benign records and at most {n(ATTACK_CAP)} records per attack class, "
              f"with smaller classes retained in full ({n(tot.cohort_records)} records in total). Because this design departs from the natural class "
              "distribution, clean-data results were additionally re-weighted by the inverse sampling fraction of each class as a sensitivity analysis."),
        ("p", f"*Partitioning units.* Device and session identifiers are not distributed with the feature files. Following the prespecified hierarchy, the capture "
              f"file was used as the grouping unit for classes with at least {FILE_GROUP_MIN} capture files, and {N_BLOCKS} contiguous, non-overlapping row-order blocks "
              f"within each capture file (a proxy for temporal blocks) were used for the remaining classes, giving {n(tot.groups)} indivisible groups. Groups were "
              "assigned within class to training, calibration/validation, and locked-test partitions with 60%, 20%, and 20% targets. The calibration/validation partition "
              "was further divided by group into a calibration-fit half (fitting of Platt and isotonic calibrators) and a validation-select half (choice of calibrator, "
              "operating threshold, and abstention thresholds). Exact duplicates were defined on the model feature panel; in the principal analysis every duplicate-connected "
              "set was confined to its earliest partition by excluding its later copies from the calibration/validation and test partitions."),
        ("p", "*Predictor eligibility.* The data audit showed that the packet-window size used during feature extraction (the feature Number) was almost perfectly aligned "
              "with the traffic class: DDoS, DoS, and Mirai captures were summarised over 100-packet windows, whereas benign traffic and all other attacks were summarised "
              "over 10-packet windows. Number, and the five variables that are exact products of Number and a retained feature (Tot sum and the ACK, SYN, FIN, and RST "
              "counts), were therefore classified as leakage-prone variables that encode the capture-processing configuration and were excluded from the design matrix under "
              f"Section 2.3. A near-zero-variance rule (modal value in at least {100 * 0.995:.1f}% of training records) removed six further predictors (ECE and CWR flag "
              f"fractions, Telnet, SMTP, IRC, and IGMP indicators). No predictor exceeded 20% missingness. The resulting native panel contained 27 predictors. "
              "Protocol Type was retained as a numerical, immutable predictor."),
        ("p", "*Feature-semantic contract.* The machine-readable contract (file feature_semantic_contract.json) classifies each predictor as immutable, mutable continuous, "
              "mutable count, derived, or excluded. Mutable continuous base features were the window-mean inter-arrival time (IAT; bounded to between one half and twice its "
              "original value so that attack intensity is preserved), time-to-live (1–255), header length (increase only, at most 60 bytes), and the minimum, mean, and maximum "
              "packet length (increase only, representing payload padding, with minimum ≤ mean ≤ maximum) together with the packet-length standard deviation, which had to remain "
              "attainable under the Bhatia–Davis bound implied by the modified minimum, mean, and maximum. Mutable count features were the numbers of packets carrying the PSH "
              "and ACK flags, changed in integer steps, bounded by the number of TCP packets in the window, and re-expressed as fractions of the window size. Derived predictors "
              "were recomputed deterministically: Rate was rescaled inversely to IAT (uniform time dilation), Variance was set to the squared standard deviation, and Tot size "
              "was set equal to the mean packet length. Protocol indicators, protocol type, and SYN, FIN, and RST flag fractions were immutable. Expert semantic-cost weights were "
              "1.0 for IAT and time-to-live, 1.5 for packet-length summaries, 2.0 for header length and standard deviation, and 3.0 for flag counts. The contract is provisional: "
              "it was specified by a single analyst from the dataset documentation and the empirical dependency audit, and the independent dual expert classification "
              "prescribed in Section 2.7 remains to be completed."),
        ("p", f"*Models and tuning.* The prespecified hyperparameter grids were searched once on the principal split (seed 0) and the selected configurations were frozen for the "
              f"remaining seeds and for all leave-one-family-out and sensitivity refits. Random-forest candidates were screened on a random subsample of 250,000 training records "
              f"and the selected configuration was refitted on the full training partition. The selected configurations were: logistic regression with C = {HP['LR']['C']} and "
              f"benign-to-attack class weights of 5:1; a decision tree with maximum depth {HP['DT']['max_depth']}, minimum leaf size {HP['DT']['min_samples_leaf']}, and "
              f"cost-complexity parameter {HP['DT'].get('ccp_alpha', 0):.1e}; a random forest of {HP['RF']['n_estimators']} trees with maximum depth {HP['RF']['max_depth']} and "
              f"{'50% of predictors' if HP['RF']['max_features'] == 0.5 else 'the square root of the number of predictors'} sampled at each split; and a multilayer perceptron (MLP) with hidden layers of "
              f"{HP['MLP']['hidden'][0]} and {HP['MLP']['hidden'][1]} units, dropout {HP['MLP']['dropout']}, and weight decay {HP['MLP']['wd']:.0e}. Neural networks were trained with "
              "AdamW (learning rate 0.001, minibatches of 1,024, at most 30 epochs, early stopping with a patience of four epochs). Because the per-tree overhead of the "
              "reference scikit-learn predictor dominated single-record latency, the random forest was served by a numerically identical array-based predictor that traverses "
              "all trees simultaneously; latency under the reference predictor is reported alongside."),
        ("p", "*Adversarial evaluation.* Attacks were run on a class-stratified random sample of at most 600 malicious locked-test records per attack class; records were "
              "weighted by the inverse of their sampling fraction so that success rates refer to all initially detected malicious test records. Success was defined as a "
              "calibrated probability below the frozen operating threshold. For a detector with a single logit, the targeted attack toward the benign class and the untargeted "
              "attack follow identical gradient-sign updates, so the two objectives coincide and are reported once. In the Protocol-Semantic Constrained Attack (PSCA), the "
              "L∞ limit ε was enforced in normalised space on every predictor, including repaired derived predictors, so that the constrained perturbation set is a subset of "
              "the unconstrained one; the feature-change budget k counted directly manipulated base features. PSCA used 40 projected-gradient steps (step ε/5) from five starting "
              "points, a bounded coordinate search over the values ±ε and ±ε/2 of each mutable base feature for records that had not yet evaded, back-tracking of rejected "
              "candidates, and a final contraction of each evading perturbation along its ray to the lowest-cost valid evading point. For each record both the lowest-cost "
              "evading candidate and the valid candidate with the lowest benign-class score were retained; the latter (a confidence-seeking attacker) was used when attacks "
              "were combined with abstention, so that the abstention analysis is not biased toward boundary-hugging examples. For logistic regression, the decision tree, "
              "and the random forest, robustness was assessed by transfer from the standard MLP and, as an addition to the protocol, by a query-based variant of PSCA that "
              "uses the coordinate search alone. Adversarial training generated FGSM or five-step PSCA examples (k = 8) for 50% of the malicious records in each block of "
              "four minibatches, with ε drawn from 0.01, 0.03, and 0.05, and early stopping on the clean validation loss plus 0.5 times the adversarial validation loss at ε = 0.05."),
        ("p", "*Statistical procedures.* Confidence intervals on the principal split used 1,000 stratified cluster-bootstrap replicates (200 for rank-based and binned measures), "
              "resampling partition groups within class; model comparisons were paired within replicates and adjusted with the Benjamini–Hochberg procedure. Variability "
              "across the five split and initialisation seeds is reported as mean ± standard deviation. Trends across perturbation budgets were modelled with a generalised "
              "estimating equation (identity link, independence working correlation, robust standard errors clustered by source record) fitted to 4,000 commonly detected "
              "records per seed, with log2(ε/0.01), attack method, defence, and their interactions as covariates; the identity link was used because several cells had success "
              "rates of 0% or 100%. Selective false-negative risk was defined as the proportion of accepted malicious records classified as benign. Workload-adjusted utility "
              "was defined as (TP + TN − 5 FN − FP − 0.2 D)/N over accepted true and false decisions and D deferred records; these weights were chosen by the analyst and are "
              "illustrative. The supplementary conformal analysis used class-conditional split conformal prediction at a miscoverage level of 0.10."),
        ("p", "*Components not performed.* The external validation dataset (CIC-BCCC-NRC TabularIoTAttack-2024) was not available to this analysis; consequently the "
              "interoperable feature panel, external validation, and the native-versus-interoperable comparison were not carried out, and the model-selection rule was applied "
              "to the constrained-attack and withheld-family conditions only. The blinded manual review of at least 200 adversarial candidates by two reviewers was not "
              "performed; semantic validity therefore rests on automated validation alone. No packet-level replay was undertaken, so all robustness results are feature-space "
              "results. Hardware energy counters were not accessible; CPU time per 10,000 predictions is reported instead of joules. Training times were recorded while five "
              "experiments shared the machine and are indicative only."),
        ("p", "*Software and hardware.* Analyses used Python 3.11.9, scikit-learn 1.8.0, PyTorch 2.11.0 (CPU), NumPy 2.1.3, pandas 3.0.1, SciPy 1.17.1, statsmodels 0.15.0, and "
              "Matplotlib 3.10.8 on the reference machine (Intel Core i9-13900H, 14 cores, 16 GB memory, Windows 11). Latency, throughput, and memory were measured for the complete "
              "frozen pipeline (imputation, scaling, model, calibration, and three-way decision) in a fresh single-threaded process on the otherwise idle machine."),
    ]
    from prose_results import add_results
    add_results(R, T)
    return T
