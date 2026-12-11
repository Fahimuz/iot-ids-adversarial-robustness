"""Discussion, conclusions, and declarations."""
import numpy as np
from common import *

MAIN6 = ["LR", "DT", "RF", "MLP", "MLP-FGSM", "MLP-PSCA"]; STD4 = MAIN6[:4]; MLPS = MAIN6[3:]


def add_final(R, T, X):
    h = T["_h"]; f, pc, msd, mpc, cir, cip, det, n = (h[k] for k in ["f", "pc", "msd", "mpc", "cir", "cip", "det", "n"])
    rng, S, NM, FL, red, easy, hard = (X[k] for k in ["rng", "S", "NM", "FL", "red", "easy", "hard"])
    cs = R["clean_seed"]; A = R["A_"]; adv = R["adv"]; LM = R["lofo_macro"]; LF = R["lofo_fam"]; res = R["resources"]; sens = R["sens"]; F_ = T["_facts"]; D_ = T["_d"]
    union = {m: A[m, "PSCA_union", 0.10, 8][0] for m in ["LR", "DT", "RF"]}
    psca_all = dict(union, **{m: A[m, "PSCA", 0.10, 8][0] for m in MLPS})
    T["discussion"] = [
        ("h1", "4. Discussion"),
        ("h2", "4.1 Principal Findings"),
        ("p", "This study evaluated four classes of lightweight intrusion detectors for IoT traffic under a single protocol that separates three sources of failure that are usually conflated: "
              "ordinary classification error under a strict false-positive budget, feasible adversarial evasion, and attacks from a family that the model has never seen. Four findings stand out. "
              f"First, once leakage-prone predictors and cross-partition duplicates were controlled and the benign false-positive rate was limited to 1%, attack recall was between {f(cs[F_['worst']]['recall'][0], 2)} and "
              f"{f(cs[F_['best']]['recall'][0], 2)} rather than the near-perfect values commonly reported for this dataset; detection was almost complete for volumetric DDoS, DoS, and Mirai traffic "
              "and poor for reconnaissance, spoofing, web-based, and brute-force attacks. Second, unconstrained gradient attacks evaded the neural detector almost at will, but none of the resulting "
              f"records was a possible network-flow record; under the feature-semantic contract the success rate at the largest budget fell to {pc(A['MLP', 'PSCA', 0.10, 8][0])}, and feasible evasion "
              "was concentrated in the attack families that were already poorly detected. Third, withholding an attack family reduced recall for that family to "
              f"{f(D_['hard_rec'], 2)} on average for the non-volumetric families, whereas withheld volumetric families were still detected ({f(D_['easy_rec'], 2)} on average). Fourth, "
              f"uncertainty-based abstention lowered the risk of missed attacks among accepted records by about {pc(red('MLP', 'clean') / S('MLP', 'clean', 'fn_noabst')[0], 0)} on clean data and "
              f"{pc(red('MLP', 'PSCA_conf') / S('MLP', 'PSCA_conf', 'fn_noabst')[0], 0)} under the constrained attack for the standard MLP, the latter at the cost of coverage falling to about "
              f"{pc(S('MLP', 'PSCA_conf', 'coverage')[0], 0)}, but by only {pc(red('MLP', 'LOFO') / S('MLP', 'LOFO', 'fn_noabst')[0], 0)} for unfamiliar families, because most missed unfamiliar "
              "attacks were assigned to the benign class with high confidence."),
        ("h2", "4.2 Interpretation in the Context of Existing Evidence"),
        ("p", "CICIoT2023 was released as a large benchmark covering 33 attacks executed against 105 devices (Neto et al., 2023), and reviews of the field note that ensemble and deep models "
              "frequently approach perfect accuracy on such benchmarks (Paul & Amrita, 2024). Our audit suggests that part of this apparent ease is structural. In the distributed feature files, "
              "flood attacks were summarised over 100-packet windows and all other traffic, including benign traffic, over 10-packet windows, so that the window-size variable and the count and "
              "sum variables that scale with it encode the capture-processing configuration. In addition, more than a third of the source records are exact within-file duplicates. A row-level "
              f"random split with duplicates retained raised recall at the same false-positive limit by {D_['infl']:.1f} percentage points on average in our data, which is consistent with earlier "
              "warnings that leakage can inflate reported performance on this dataset (Mallampati & Hari, 2024). The residual difficulty lies in attacks that are low-rate and "
              "protocol-conformant; at the level of window-aggregated flow statistics these are close to benign traffic, and "
              f"{n(R['dups']['mixed_label_sets'])} sets of identical predictor vectors carried both labels."),
        ("p", "The contrast between unconstrained and constrained attacks supports the argument that norm-bounded perturbations are an unsuitable measure of operational risk for tabular "
              "network data (Chernikova & Oprea, 2022). Reports that FGSM and PGD severely degrade neural intrusion detectors (Gaddam, 2026) are reproduced here in the unconstrained setting, but "
              "every evading example changed immutable protocol context, broke deterministic relations between features, or produced negative or non-integer counts. When perturbations were "
              "restricted to attacker-controllable base features, with derived features recomputed, feasible success was several-fold lower at every budget. The remaining vulnerability is "
              "nevertheless not negligible: timing dilation, payload padding, and time-to-live manipulation, each of which is inexpensive for an attacker, were sufficient to evade detection for a "
              "substantial minority of records, and almost always for spoofing and web-based attacks that already lay close to the decision boundary."),
        ("p", "Adversarial training gave limited returns. Constraint-aware training lowered constrained attack success by a few percentage points without loss of clean recall, which is a "
              f"modest benefit for a roughly {res['MLP-PSCA']['train_time'][0] / res['MLP']['train_time'][0]:.0f}-fold increase in training time. FGSM training gave the lowest constrained "
              "attack success and almost eliminated single-step attacks, but two of the four masking diagnostics were abnormal: single-step success did not increase with the budget while "
              "multi-step attacks remained effective, and random restarts added substantially to attack success. Its near-perfect FGSM robustness should therefore not be taken at "
              "face value, and its moderate advantage under the constrained attack needs confirmation with stronger adaptive attacks. Query access was at least as dangerous as transfer for logistic regression and the random forest: "
              f"at the largest budget the stronger of the two strategies evaded {rng(lambda m: union[m], ['LR', 'DT', 'RF'], pc)}. Tree-based models are thus not robust "
              "merely because gradients are unavailable, and the conventional practice of assessing them by transfer alone is optimistic."),
        ("p", "The leave-one-family-out experiments show that open-set failure, rather than adversarial manipulation, dominated worst-case risk in this benchmark. This agrees with the emphasis "
              "of recent work on open-set evaluation with disjoint partitions (Chikezie et al., 2026). The dichotomy between volumetric and non-volumetric families indicates that a binary detector "
              "generalises to an unseen family only when that family shares the gross traffic signature of families it has already seen. Classification with a reject option has been proposed as a "
              "route to more reliable network intrusion detection (de Oliveira et al., 2024). Our results support that expectation for known attack types and for constrained evasion, and qualify it for novelty: a reject option based on the calibrated "
              "probability of the predicted class addresses records near the decision boundary, but unfamiliar attacks were mostly placed deep inside the benign region and were accepted as benign. Calibration "
              "intercepts were positive on unseen test groups and conformal class-conditional coverage for malicious records fell under attack, which illustrates the same limitation from the "
              "perspective of exchangeability."),
        ("h2", "4.3 Implications for Deployment"),
        ("p", f"All candidate models met the 2 MB and 2 ms ceiling on a laptop-class processor, with sizes from {1024 * min(res[m]['size_mb'][0] for m in MAIN6):.1f} KB to "
              f"{1024 * max(res[m]['size_mb'][0] for m in MAIN6):.0f} KB, so computational cost did not discriminate between them; implementation did, because the random forest was eligible only with an "
              "array-based predictor. The pruned decision tree offered the highest clean recall at very low cost, but it was not the most robust model once an attacker could combine transfer and query "
              "access. The prespecified rule, which minimises worst-case false-negative risk among accepted records at no less than 90% coverage, selected "
              f"{'the ' if F_['sel_model'] != 'LR' else ''}{NM[F_['sel_model']]}, although the differences between models in worst-case risk were small relative to the absolute level of that risk. "
              "For practice, the results argue for three measures: reporting recall at an explicit false-positive budget by attack class under grouped partitions; evaluating robustness with attacks "
              "that respect feature semantics and include query access; and complementing a supervised detector with mechanisms aimed specifically at novelty, since neither adversarial training "
              "nor confidence-based deferral supplied it here."),
        ("h2", "4.4 Appraisal of the Study Hypotheses"),
        ("p", "The hypothesis that unconstrained perturbations overestimate feasible attack success was supported at every budget. The hypothesis that models with similar conventional performance "
              f"differ substantially in resilience was partly supported: feasible attack success at the largest budget ranged from {rng(lambda m: psca_all[m], MAIN6, pc)}, and macro-averaged "
              f"withheld-family recall from {rng(lambda m: LM[m]['held_recall'][0], MAIN6, f)}, among models whose clean recall differed far less. The hypothesis that validation-calibrated "
              "abstention reduces false-benign decisions under adversarial and unfamiliar-attack conditions at a manageable loss of coverage was supported for the constrained attack, where "
              "risk among accepted records fell by about one third while coverage declined to roughly 80%, but only weakly for unfamiliar families, where coverage stayed at its target and "
              "the reduction in risk was small."),
        ("h2", "4.5 Limitations"),
        ("p", "Several limitations qualify these conclusions. First, external validation on an independent dataset was not performed because the planned dataset was not available, so "
              "transportability across capture environments remains untested and the interoperable feature panel was not constructed. Second, the feature-semantic contract was drafted by one "
              "analyst and has not undergone the planned independent dual review, and the blinded manual review of adversarial candidates was not carried out; other reasonable choices of mutable "
              "features and bounds, in particular the factor-of-two limit on inter-arrival time, would change absolute success rates. Third, all attacks were performed in feature space; validity "
              "under the contract does not prove that a packet sequence realising the perturbed record exists, and no replay was attempted. Fourth, device and session identifiers were not "
              "available, so partitioning relied on capture files and contiguous blocks; adjacent blocks of single-file classes may still share context, and exclusion of the window-size variables "
              "cannot remove every trace of the 10- versus 100-packet summarisation from the remaining statistics. Fifth, a class-capped cohort of 1.18 million records was analysed rather than all "
              "46.8 million; class-specific and class-averaged results are unaffected in expectation, but prevalence-dependent measures refer to the cohort unless stated otherwise. Sixth, "
              "min–max scaling of heavy-tailed predictors, as prespecified, compresses most of their mass and makes a given L∞ limit correspond to very different physical changes across features. "
              "Seventh, hyperparameters were tuned on one split and reused, attacks were evaluated on a stratified sample of test records, only seven families were available for family-level "
              "inference, and energy use was not measured. Finally, the workload-adjusted utility weights were illustrative."),
    ]
    T["conclusions"] = [
        ("h1", "5. Conclusions"),
        ("p", "Under leakage-resistant partitioning and a 1% false-positive budget, lightweight detectors that fit comfortably within edge resource limits detected volumetric IoT attacks almost "
              "completely but missed most reconnaissance, spoofing, web-based, and brute-force activity. Unconstrained FGSM and PGD perturbations greatly overstated the vulnerability of a compact "
              "neural detector: no such example was a semantically valid flow record, and attacks restricted by a protocol-semantic contract succeeded several-fold less often, mainly against "
              "families that were already poorly detected. Attack families absent from training were the dominant source of worst-case risk, and neither adversarial training nor "
              "confidence-based abstention mitigated it materially. Evaluations of IoT intrusion detectors should therefore report class-specific recall at a fixed false-positive budget under "
              "grouped partitions, use semantically constrained attacks with both transfer and query access, and test unfamiliar-family generalisation explicitly. Priorities for further work are "
              "external validation, independent expert review and packet-level verification of the feature-semantic contract, and detection mechanisms designed for novelty rather than for "
              "boundary uncertainty."),
    ]
    T["declarations"] = [
        ("h2", "Data Availability"),
        ("p", "CICIoT2023 is publicly available from the Canadian Institute for Cybersecurity (Neto et al., 2023). Raw data are not redistributed. The capture-file audit, partition rules, random "
              "seeds, versioned feature-semantic contract, hyperparameter search results, and manuscript tables are provided as supplementary files."),
        ("h2", "Code Availability"),
        ("p", "The analysis scripts that reproduce every table and figure from the public data are provided with the supplementary files [repository and persistent identifier to be added by the authors]."),
        ("h2", "Ethics Statement"),
        ("p", "The study used a public dataset of laboratory-generated network traffic and involved no human participants or identifiable private information. All adversarial procedures were "
              "transformations of stored feature records for defensive evaluation; no live system was attacked."),
        ("h2", "Author Contributions, Funding, and Competing Interests"),
        ("p", "[To be completed by the authors.]"),
    ]
