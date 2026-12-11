"""Abstract, discussion, conclusions, declarations, and captions."""
import numpy as np
from common import *

MAIN6 = ["LR", "DT", "RF", "MLP", "MLP-FGSM", "MLP-PSCA"]; STD4 = MAIN6[:4]; MLPS = MAIN6[3:]


def add_discussion(R, T, X):
    h = T["_h"]; f, pc, msd, mpc, cir, cip, det, n = (h[k] for k in ["f", "pc", "msd", "mpc", "cir", "cip", "det", "n"])
    rng, S, NM, FL, red, easy, hard = (X[k] for k in ["rng", "S", "NM", "FL", "red", "easy", "hard"])
    cs = R["clean_seed"]; A = R["A_"]; adv = R["adv"]; LM = R["lofo_macro"]; LF = R["lofo_fam"]; res = R["resources"]; sens = R["sens"]; tot = R["T1"].set_index("family").loc["Total"]
    F_ = T["_facts"]; ov = R["overestimation"]
    hard_rec = float(np.mean([LF[m, F]["held_recall"][0] for m in MAIN6 for F in hard])); easy_rec = float(np.mean([LF[m, F]["held_recall"][0] for m in MAIN6 for F in easy]))
    infl = 100 * np.mean([sens['random_split_dup_retained', m]['recall'][0] - sens['primary', m]['recall'][0] for m in STD4])
    T["_d"] = dict(hard_rec=hard_rec, easy_rec=easy_rec, infl=infl)
    def rg3(fn): v = [fn(m) for m in MAIN6]; return f"{min(v):.2f}–{max(v):.2f}"

    T["abstract"] = [
        "**Background:** Lightweight intrusion detectors for Internet of Things (IoT) gateways are usually judged by accuracy on randomly split data, which says little about their "
        "behaviour under feasible evasion, unfamiliar attacks, or uncertainty. **Methods:** Using all 46.8 million records of CICIoT2023, we drew a class-capped cohort of "
        f"{n(tot.cohort_records)} records and partitioned it by capture file or temporal block with duplicate confinement. Logistic regression, a pruned decision tree, a bounded random "
        "forest, and a compact multilayer perceptron (MLP; standard, FGSM-trained, and constraint-aware adversarially trained) were tuned under a 2 MB/2 ms ceiling and a 1% benign "
        "false-positive-rate limit, calibrated, and evaluated over five seeds on clean data, under unconstrained FGSM and PGD attacks, under a Protocol-Semantic Constrained Attack (PSCA) "
        "governed by a machine-readable feature-semantic contract, in seven leave-one-attack-family-out experiments, and with uncertainty-based abstention at a 90% coverage target. "
        f"**Results:** A packet-window-size artefact that separated flood attacks from all other traffic was identified and removed; a row-level random split inflated recall by "
        f"{infl:.1f} percentage points on average. Clean attack recall at 1% false-positive rate ranged from {f(cs[F_['worst']]['recall'][0])} ({NM[F_['worst']]}) to "
        f"{f(cs[F_['best']]['recall'][0])} ({NM[F_['best']]}), driven by near-complete detection of DDoS, DoS, and Mirai traffic and poor detection of reconnaissance, spoofing, web-based, and brute-force attacks. "
        f"At ε = 0.10, PGD evaded the standard MLP for {pc(A['MLP', 'PGD', 0.10][0])} of detected attacks, but no PGD example satisfied the contract, whereas PSCA succeeded for "
        f"{pc(A['MLP', 'PSCA', 0.10, 8][0])}. FGSM training showed signs of gradient masking. Macro-averaged recall for withheld families was {rg3(lambda m: LM[m]['held_recall'][0])}, "
        f"averaging {f(easy_rec, 2)} for volumetric families but {f(hard_rec, 2)} for the others. For the standard MLP, abstention reduced the false-negative risk among accepted records from "
        f"{pc(S('MLP', 'clean', 'fn_noabst')[0])} to {pc(S('MLP', 'clean', 'fn_risk')[0])} on clean data and from {pc(S('MLP', 'PSCA_conf', 'fn_noabst')[0])} to {pc(S('MLP', 'PSCA_conf', 'fn_risk')[0])} "
        f"under PSCA, but only from {pc(S('MLP', 'LOFO', 'fn_noabst')[0])} to {pc(S('MLP', 'LOFO', 'fn_risk')[0])} for withheld families. "
        "**Conclusions:** Unconstrained perturbations greatly overstate feasible evasion of flow-based IoT detectors, whereas unfamiliar attack families, rather than constrained adversaries, "
        "dominate worst-case risk; confidence-based abstention offers limited protection against them."]
    T["keywords"] = ("Internet of Things; intrusion detection; adversarial robustness; constrained evasion; leave-one-attack-family-out; selective classification; "
                     "probability calibration; data leakage; CICIoT2023; edge computing")

    T["tabcap"] = {
        1: "Composition of the CICIoT2023 source files, the class-capped analytic cohort, and the principal leakage-resistant partition (seed 0).",
        2: "Clean detection performance on the locked test partition at the operating threshold selected on validation data for a 1% benign false-positive rate.",
        3: "Probability calibration on the locked test partition, resource use of the frozen deployment pipeline, and deployment eligibility.",
        4: "Attack success rate (%) among initially detected malicious test records under unconstrained and protocol-semantic constrained attacks (mean ± SD over five seeds).",
        5: "Leave-one-attack-family-out evaluation: recall for the withheld family at the frozen operating threshold (mean ± SD over five seeds).",
        6: "Selective classification with the uncertainty threshold fixed for 90% validation coverage under clean, adversarial, unfamiliar-attack, and combined stress conditions (mean ± SD over five seeds)."}
    T["tabfont"] = {1: 7.5, 2: 7.5, 3: 7, 4: 8, 5: 7.5, 6: 7.5}
    T["tabnote"] = {
        1: "Partition groups are capture files for classes with at least 10 capture files and contiguous row-order blocks within a capture file otherwise. Duplicates excluded: later copies of "
           "exact duplicates (27-predictor panel) that spanned partitions and were removed from the calibration/validation and test partitions. Exact duplicates in cohort: percentage of cohort "
           "records sharing all 39 distributed feature values with at least one other record.",
        2: "Principal split: point estimate with 95% stratified cluster-bootstrap confidence interval (groups resampled within class; 1,000 replicates, 200 for AUROC and AUPRC). "
           "AT, adversarial training; AUPRC, area under the precision-recall curve; AUROC, area under the receiver-operating-characteristic curve; FGSM, Fast Gradient Sign Method; "
           "FPR, false-positive rate; MCC, Matthews correlation coefficient; MLP, multilayer perceptron; PSCA, Protocol-Semantic Constrained Attack.",
        3: "Calibration measures are mean ± SD over five seeds. Model size is the serialized estimator (pickle or PyTorch state dictionary). Latency, throughput, and memory refer to the complete "
           "pipeline of the principal split in a single-threaded process on the reference machine (median of three processes; latency over 5,000 warmed single-record calls). The random forest "
           f"used the array-based predictor; with the reference scikit-learn predictor its median latency was {res['RF']['lat_sklearn'][0]:.2f} ms. Training time was recorded with four threads "
           "under concurrent load. Deployment-eligible: size ≤ 2 MB, median batch-1 latency ≤ 2 ms, and principal-split test FPR ≤ 1%. ECE, expected calibration error; P95, 95th percentile.",
        4: "ε, L∞ perturbation limit in min–max-normalised feature space; k, maximum number of directly manipulated base features. Success rates are weighted to all initially detected malicious "
           "test records. Unconstrained attacks are mathematical upper bounds: no evading FGSM or PGD example satisfied the feature-semantic contract. Robust attack recall is clean recall multiplied "
           "by one minus the success rate at ε = 0.10 (for PSCA, k = 8; for the three non-neural models, the better of transfer and query-based PSCA). PGD, Projected Gradient Descent.",
        5: "In each experiment the named family was excluded from model fitting, calibration, and threshold selection and appeared only in the locked test partition. Known-family recall and benign "
           "FPR are macro-averages over the seven experiments. Recon., reconnaissance.",
        6: "FN rate, forced decision: proportion of malicious records classified as benign when every record must be labelled. FN risk among accepted: proportion of accepted malicious records "
           "classified as benign. PSCA condition: confidence-seeking constrained adversary (ε = 0.10, k = 8) applied to initially detected malicious records; for the non-neural models the "
           "stronger of the transferred and query-based candidates. Withheld family: macro-average over the seven leave-one-family-out experiments, computed on withheld-family and benign test "
           "records. Workload-adjusted utility = (TP + TN − 5 FN − FP − 0.2 D)/N with D deferred records."}
    T["figcap"] = {
        1: "Capture-processing artefact and leakage-related inflation. (a) Percentage of records in each traffic class summarised over a 100-packet window in the distributed feature files. "
           "(b) Attack recall at the 1% benign false-positive-rate limit in the principal analysis and when individual leakage controls were removed (mean ± SD over five seeds).",
        2: "Discrimination on the locked test partition of the principal split. (a) Receiver-operating-characteristic curves with a logarithmic false-positive-rate axis; the dotted line marks "
           "the 1% operating limit. (b) Precision-recall curves.",
        3: "Recall for each of the 33 attack classes at the frozen operating threshold (mean over five seeds). Horizontal lines separate attack families (from top: DDoS, DoS, Mirai, "
           "reconnaissance, spoofing, web-based, brute force).",
        4: "Reliability diagrams on the locked test partition of the principal split (ten equal-width probability bins). (a) Uncalibrated model outputs. (b) Outputs after the selected "
           "recalibration method.",
        5: "Attack success rate among initially detected malicious test records as a function of the perturbation limit for unconstrained FGSM and PGD and for the Protocol-Semantic Constrained "
           "Attack (PSCA) with feature-change budgets k = 1, 2, 4, and 8. (a) Standard MLP. (b) FGSM-trained MLP. (c) PSCA-trained MLP. Points are means and bars standard deviations over five seeds.",
        6: "Protocol-Semantic Constrained Attack (PSCA). (a) Success rate against the standard MLP for each combination of perturbation limit and feature-change budget (mean over five seeds). "
           "(b) Success rate by attack family at ε = 0.10 and k = 8 for the three neural networks (mean ± SD over five seeds).",
        7: "Attack success rate against the non-differentiable and linear models: unconstrained PGD and PSCA examples transferred from the standard MLP, query-based PSCA applied directly to each "
           "model, and the better of the transferred and query-based PSCA candidates. (a) Logistic regression. (b) Decision tree. (c) Random forest. Mean ± SD over five seeds.",
        8: "Leave-one-attack-family-out evaluation (mean over five seeds). (a) Recall for the withheld family at the frozen operating threshold. (b) Proportion of withheld-family records deferred "
           "by the abstention rule fixed for 90% validation coverage.",
        9: "Risk–coverage curves: false-negative risk among accepted malicious records as the acceptance threshold on uncertainty is varied (mean over five seeds). (a) Clean locked test data. "
           "(b) Confidence-seeking constrained attack (ε = 0.10, k = 8). (c) Withheld attack families (average of seven experiments). The dotted line marks 90% coverage.",
        10: "False-negative rate under forced decisions and false-negative risk among accepted records with the abstention threshold fixed for 90% validation coverage (mean ± SD over five "
            "seeds). (a) Clean test data. (b) Constrained attack. (c) Withheld attack family. (d) Withheld family combined with the constrained attack. Percentages beneath the bars give the "
            "achieved coverage."}
    from prose_final import add_final
    add_final(R, T, X)
