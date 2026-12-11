# Protocol-Constrained Adversarial Robustness, Unseen-Attack Generalization, and Risk-Controlled Abstention for Lightweight IoT Intrusion Detection

- **Authors:** Fahimuzzaman (Minnesota State University, Mankato) · FNU Nahiduzzaman (University of Minnesota, Twin Cities)
- **Status:** Manuscript in preparation (not yet peer reviewed)
- **Dataset:** [CICIoT2023](https://www.unb.ca/cic/datasets/iotdataset-2023.html) (Canadian Institute for Cybersecurity)

📄 **Read the paper:** [paper/manuscript.pdf](paper/manuscript.pdf)

---

## In plain words

Small, cheap machine-learning models are used to spot cyberattacks on Internet of Things (IoT) devices such as cameras, sensors and smart appliances. Most studies report near-perfect accuracy, but they usually test on data that looks a lot like the training data.

This project asks three harder questions:

1. **Can an attacker disguise malicious traffic** so the detector misses it, while keeping the traffic realistic (packet counts stay whole numbers, protocol fields stay valid, and so on)?
2. **Can the detector catch an attack type it has never seen before?**
3. **If the model is allowed to say "I'm not sure"** and pass uncertain traffic on for a closer look, does that reduce missed attacks?

All models had to fit real edge-device limits: **under 2 MB in size, under 2 ms per prediction, and at most a 1% false-alarm rate on normal traffic.**

## Key findings

| Question | Result |
|---|---|
| Best clean detection | A **decision tree** caught **81.6%** of attacks (95% CI 80.8–82.4%), beating the random forest and neural network (MLP) |
| Unrealistic (unconstrained) attacks | Evaded **100%** of detections against the MLP, but **none** of the disguised records were valid network traffic |
| Realistic, protocol-constrained attacks (PSCA) | Still evaded **28.3%** of detections when up to 8 features could be changed |
| Never-seen attack families | Average recall fell to **45.7–55.6%**: about **94%** for flooding-type attacks but only about **22%** for the others |
| Adversarial training | Barely helped on unseen attacks (**54.0–54.1%** vs **53.9%**) |
| "I'm not sure" option (abstention) | Cut missed attacks from **44.0% to 27.9%** while still deciding on **82.4%** of traffic, but helped much less for unseen families (46.1% → 39.1%) |

**Takeaway:** attacks the model has never seen are the biggest weakness of lightweight IoT intrusion detectors. Testing should include realistic (protocol-valid) adversarial attacks and unseen-attack tests, not just accuracy.

## Selected figures

| Detection on unseen attack families | Risk vs. coverage with abstention |
|---|---|
| ![LOFO](results/figures/Figure_08_lofo.png) | ![Risk-coverage](results/figures/Figure_09_risk_coverage.png) |
| **Attack success vs. perturbation budget** | **Effect of abstention** |
| ![ASR](results/figures/Figure_05_asr_vs_budget.png) | ![Abstention](results/figures/Figure_10_abstention_effect.png) |

All 10 figures are in [`results/figures/`](results/figures/).

## What's in this repository

```
paper/
  manuscript.pdf               Full manuscript (37 pages)
code/                          Python pipeline that produces every table and figure
  01_build_cohort.py           Read and audit CICIoT2023, build the class-capped cohort
  02_main.py                   Main benchmark: 6 models, calibration, attacks, abstention (one seed)
  03_lofo.py                   Leave-one-attack-family-out experiments
  04_sens.py                   Sensitivity and ablation analyses
  05_resources.py              Model size, latency and memory profiling
  06_analysis.py               Statistics: bootstrap CIs, paired tests, GEE trend model
  07_figures.py                Figures
  08_docx.py                   Writes results into the manuscript
  attacks.py                   PGD/FGSM and the Protocol-Semantic Constrained Attack (PSCA)
  common.py, lib.py, ...       Shared configuration and helpers
  run_all.sh                   Runs steps 2–5 for all five seeds
results/
  tables/                      Main and supplementary tables (CSV)
  figures/                     Figures 1–10 (PNG)
  logs/                        Run logs from the original experiments
  feature_semantic_contract.json   Rules defining which traffic features an attacker may change, and how
```

## Methods at a glance

- **Data:** 1,182,371 CICIoT2023 records, split by capture file or time block with duplicate control, so near-identical records cannot leak between training and testing.
- **Models:** logistic regression, decision tree, random forest, standard MLP, and two adversarially trained MLPs (FGSM-AT and PSCA-AT), each run with 5 random seeds.
- **Attacks:** unconstrained FGSM/PGD, plus a new **Protocol-Semantic Constrained Attack (PSCA)** that keeps perturbed records valid as network traffic.
- **Unseen attacks:** 7 leave-one-attack-family-out experiments (DDoS, DoS, Mirai, Recon, Web, Brute-force, Spoofing).
- **Abstention:** confidence-based rejection tuned to 90% validation coverage, judged with risk-coverage curves.
- **Statistics:** stratified cluster-bootstrap confidence intervals and Benjamini-Hochberg-adjusted paired comparisons.

## Reproducing the results

**Requirements:** Python 3.11 and the packages in `requirements.txt`. The original runs used an Intel Core i9-13900H CPU with 16 GB RAM (no GPU needed).

1. Download CICIoT2023 (CSV version) from the [Canadian Institute for Cybersecurity](https://www.unb.ca/cic/datasets/iotdataset-2023.html). The raw data is not included here. Place it so each class has its own folder of CSV files.
2. Install the packages and point the code at the data:
   ```bash
   pip install -r requirements.txt
   export IDS_DATA_DIR=/path/to/CICIoT2023/CSV     # on Windows: set IDS_DATA_DIR=C:\path\to\CSV
   ```
3. Run the pipeline:
   ```bash
   cd code
   python 01_build_cohort.py
   IDS_HPONLY=1 python 02_main.py 0        # hyperparameter search
   bash run_all.sh                         # main, LOFO and sensitivity runs for seeds 0–4, then resource profiling
   python 06_analysis.py
   python 07_figures.py
   ```
   Outputs go to `results/` (change with `IDS_OUT_DIR`); intermediate files go to `cache/` (change with `IDS_CACHE`).

The full run is CPU-heavy and may take many hours.

## Citation

If you use this work, please cite it (see also [`CITATION.cff`](CITATION.cff)):

```
Fahimuzzaman, & Nahiduzzaman, F. (2026). Protocol-Constrained Adversarial Robustness, Unseen-Attack
Generalization, and Risk-Controlled Abstention for Lightweight IoT Intrusion Detection [Manuscript in preparation].
https://github.com/Fahimuz/iot-ids-adversarial-robustness
```

## Ethics

This study used a public dataset of lab-generated network traffic. All adversarial work was done on stored feature records for defensive evaluation; no live system was attacked.

## License

Code is released under the MIT License (see [`LICENSE`](LICENSE)). The manuscript, figures and tables are © the authors; please cite rather than reuse them without permission. CICIoT2023 is subject to its own terms from the Canadian Institute for Cybersecurity.

## Contact

Fahimuzzaman · [github.com/Fahimuz](https://github.com/Fahimuz)
