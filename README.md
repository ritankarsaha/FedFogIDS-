# FedFogIDS

**Privacy-Preserving Federated Intrusion Detection System for Healthcare IoT**

FedFogIDS is a single-process simulation of a federated IDS that combines:
- **Federated Learning** with FedAvg (XGBoost leaf-weight aggregation)
- **(ε, δ)-Differential Privacy** via Moments Accountant + Gaussian mechanism
- **AFSO hyperparameter optimisation** per fog node
- **SMOTE** class balancing for imbalanced IoT traffic data
- **Blockchain provenance ledger** for tamper-evident model tracking

## Quick start

```bash
# Install
pip install -e .

# Place dataset CSVs in data/raw/ (see .env.example for URLs)

# Single run
python -m fedfogids.main --dataset bot_iot --nodes 5 --rounds 30 --epsilon 1.0

# Privacy sweep (reproduces Table III from paper)
python -m fedfogids.main --dataset bot_iot --sweep

# Ablation study (reproduces Table V from paper)
python -m fedfogids.main --dataset bot_iot --ablation

# Full run with all analyses
python -m fedfogids.main --dataset bot_iot --sweep --ablation --output-dir results/

# Tests
pytest tests/ -v
```

## Datasets

| Dataset     | Samples   | Label col | Download |
|-------------|-----------|-----------|----------|
| BoT-IoT     | 1,000,000 | `label`   | [Kaggle](https://www.kaggle.com/datasets/azaharulhaq/botiot) |
| ToN-IoT     | 50,000    | `label`   | [Kaggle](https://www.kaggle.com/datasets/azaharulhaq/toniot) |
| CIC-IDS-2018| 500,000   | `Label`   | [Kaggle](https://www.kaggle.com/datasets/solarmainframe/ids-intrusion-csv) |

Place CSVs in `data/raw/<dataset_name>/` or directly in `data/raw/`.

## Expected performance (BoT-IoT)

| ε    | F1-macro |
|------|----------|
| 0.1  | ~93.2%   |
| 0.5  | ~96.3%   |
| 1.0  | ~97.8%   |
| 2.0  | ~98.2%   |
| ∞    | ~98.7%   |

## Project structure

```
fedfogids/
├── fedfogids/
│   ├── data/          # Loader, preprocessor, partitioner, SMOTE balancer
│   ├── fog/           # FogNode, XGBoostAdapter, AFSO optimizer
│   ├── privacy/       # DPMechanism, MomentsAccountant, sigma calculator
│   ├── server/        # FederatedServer, FedAvg aggregator, EarlyStopper
│   ├── blockchain/    # ProvenanceLedger, RoundBlock, crypto, tampering sim
│   └── eval/          # Metrics, Plotter, privacy sweep, ablation, HTML report
└── tests/             # pytest test suite
```

## CLI arguments

| Argument       | Default       | Description |
|----------------|---------------|-------------|
| `--dataset`    | `bot_iot`     | Dataset name |
| `--data-dir`   | `data/raw/`   | Path to raw CSVs |
| `--nodes`      | 5             | Number of fog nodes |
| `--rounds`     | 30            | Max federated rounds |
| `--epsilon`    | 1.0           | Target privacy budget ε |
| `--delta`      | 1e-5          | Target DP delta |
| `--alpha`      | 0.5           | Dirichlet non-IID alpha |
| `--seed`       | 42            | Global random seed |
| `--output-dir` | `results/`    | Output directory |
| `--sweep`      | False         | Run privacy sweep |
| `--ablation`   | False         | Run ablation study |
| `--config`     | `configs/default.yaml` | Config file |
