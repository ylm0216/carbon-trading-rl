# Carbon Trading Green Finance RL

Source code for the paper **"Reinforcement Learning for Dynamic Green Financing Decisions under Carbon Emission Trading Schemes"**.

## Structure

```
├── train_carbon.py
├── evaluate_carbon.py
├── requirements.txt
├── README.md
└── finrl/
    ├── config.py
    ├── agents/stablebaselines3/
    │   ├── risk_adjusted_ppo.py
    │   ├── risk_callback.py
    │   └── callbacks.py
    └── meta/env_carbon_trading/
        ├── env_carbon_trading.py
        ├── data_loader.py
        ├── shared_feature_extractor.py
        ├── carbon_policy.py
        └── __init__.py
```

## Requirements

- Python >= 3.10
- See `requirements.txt` for package dependencies.

```bash
pip install -r requirements.txt
```

## Usage

### Training

```bash
python train_carbon.py --data ./eex_daily.csv

python train_carbon.py --data ./eex_daily.csv \
    --enterprise-data ./csmar_firms.csv \
    --walk-forward
```

### Evaluation

```bash
python evaluate_carbon.py --data ./eex_daily.csv --model-dir ./results_carbon

python evaluate_carbon.py --data ./eex_daily.csv \
    --model-dir ./results_carbon \
    --compare ppo sac td3 \
    --robustness
```

## License

This project is provided for research and reproducibility purposes.