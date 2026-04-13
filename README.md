# Natural Gas Storage Contract Valuation

Forecasts Henry Hub natural gas prices using Meta's Prophet and values a buy-and-store contract based on the predicted price spread between injection and withdrawal dates.

## How it works

1. Trains a Prophet model on monthly Henry Hub prices
2. Validates the model with an out-of-sample backtest (last 6 months held out)
3. Forecasts 12 months ahead
4. Values a storage contract: revenue from the price spread minus storage, handling, and transport costs

## Usage

```bash
pip install -r requirements.txt
python gas_pricing_model.py
```

The CSV should have two columns: `Dates` and `Prices`. To change the contract dates or volume, edit the bottom of `gas_pricing_model.py`:

```python
net_pnl = value_contract(forecast, "2024-06-01", "2025-01-01", volume_mmbtu=1.0)
```

## Cost assumptions

| Cost | Value |
|---|---|
| Storage facility (per month) | $100,000 |
| Injection/withdrawal (per 1MM MMBtu) | $10,000 |
| Transportation (per trip) | $50,000 |

These can be changed at the top of the file.

## Results

On the sample dataset (Oct 2020 – Sep 2024, 47 monthly observations):

- Backtest MAE: **$0.27** (~2.4% of average price)
- Backtest RMSE: **$0.35**
- Example contract (Jun 2024 → Jan 2025, 1MM MMBtu): **+$717k net P&L**
