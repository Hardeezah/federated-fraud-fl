# Low-Latency Privacy-Preserving Federated Learning for Real-Time Financial Fraud Detection

Reproducible implementation, unit tests, and five-seed JSON experimental logs accompanying the manuscript:

**Hadiza Mohammed** (Department of Computer Science, Ahmadu Bello University, Zaria, Nigeria; ORCID: `0009-0002-6983-3636`) and **Dr. Rejwan Bin Sulaiman** (Department of Computer Science and Engineering, Northumbria University, London, U.K.; ORCID: `0000-0002-3037-7808`).

## Repository Structure

- `fraud_fl_paper/data_pipeline.py`: Global chronological 70/15/15 splits, Dirichlet (`Dir(beta)`) and natural-attribute (`ProductCD`) bank partitioning, strict local client preprocessing, and privacy-preserving shared DP-noised arcsinh + CRC32 hashing preprocessing.
- `fraud_fl_paper/models.py`: 4-layer `FraudMLP` (with configurable BatchNorm and dropout) and Laplace-smoothed `SmoothedFocalLoss` (standard, normalized-alpha, and transaction-amount-weighted variants).
- `fraud_fl_paper/federated.py`: Centralized MLP, Isolated Single-Client MLP, FedAvg, FedProx, FedBN (local BatchNorm), SCAFFOLD, Ditto, and exact per-sample DP-FedProx with analytical per-client Renyi DP (RDP) accounting (`delta = 1e-5`).
- `fraud_fl_paper/trees.py`: Centralized LightGBM and Federated Tree Ensemble baselines.
- `fraud_fl_paper/metrics_and_privacy.py`: PR-AUC, local-threshold F1/FDR/Recall, Recall@1% and 0.1% FPR, example-dependent monetary cost savings, ECE, local temperature and isotonic calibration, calibrated offline LiRA, one-round server gradient-inversion audit, and paired Wilcoxon / omnibus Friedman significance tests.
- `fraud_fl_paper/quantization_and_latency.py`: Locally calibrated ONNX Runtime static INT8 quantization, native ONNX `TreeEnsembleRegressor` LightGBM export, single-transaction (`batch = 1`) and high-throughput (`batch = 64, 256`) CPU latency profiling, end-to-end preprocessing timing, and local SHAP auditing.
- `fraud_fl_paper/run_experiments.py`: Primary 5-seed benchmark suite (Experiments 1-6).
- `fraud_fl_paper/run_round2_experiments.py`: Controlled ablations (unconfounded BN/FedBN/clipping controls, calibrated LiRA + gradient inversion + per-client DP accounting, per-client PR-AUC + shared DP preprocessing + SCAFFOLD tuning, compiled ONNX-LightGBM latency + local calibration, and 5-seed drift refresh).
- `tests/test_fraud_fl_pipeline.py`: Automated end-to-end unit test suite.
- `results/ulb/` and `results/ieee_cis/`: Verified 5-seed JSON logs (`all_results.json`, `round2_supplement.json`) and summary CSV tables.
- `figures/`: Publication figures generated directly from the JSON logs.

## Installation

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Datasets and Licensing

Raw transaction CSV files are not redistributed in this repository. Download them directly from their original providers and place them inside `fraud_fl_paper/data/`:

1. **ULB European Cardholder Dataset** (Database Contents License, DbCL v1.0): place `creditcard.csv` at `fraud_fl_paper/data/creditcard.csv`.
2. **IEEE-CIS Fraud Detection Dataset** (Kaggle competition rules, non-commercial academic research): place `train_transaction.csv` and `train_identity.csv` at `fraud_fl_paper/data/`.

## Verification and Reproduction

Run the full unit test suite (requires no external datasets):

```bash
python3 -m unittest discover -s tests -p "test_*.py"
```

Run the primary 5-seed experiments:

```bash
python3 -m fraud_fl_paper.run_experiments --dataset ulb --seeds 42 43 44 45 46 --output-dir results/ulb
python3 -m fraud_fl_paper.run_experiments --dataset ieee_cis --seeds 42 43 44 45 46 --output-dir results/ieee_cis
```

Run the Round-2 controlled ablations and privacy/latency audits:

```bash
python3 -m fraud_fl_paper.run_round2_experiments --dataset ulb --data-dir fraud_fl_paper/data --output-dir results/ulb --num-seeds 5 --latency-runs 5000
python3 -m fraud_fl_paper.run_round2_experiments --dataset ieee_cis --data-dir fraud_fl_paper/data --output-dir results/ieee_cis --num-seeds 5 --latency-runs 5000
```
