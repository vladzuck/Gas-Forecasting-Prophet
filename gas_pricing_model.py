import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from prophet import Prophet
from sklearn.metrics import mean_absolute_error, mean_squared_error

# Contract cost assumptions
STORAGE_COST_PER_MONTH   = 100_000   # monthly facility fee
INJECTION_COST_PER_MMBTU = 10_000    # per 1MM MMBtu, charged on inject and withdraw
TRANSPORTATION_FEE       = 50_000    # flat fee per trip (x2)


def load_data(path):
    df = pd.read_csv(path)
    df["ds"] = pd.to_datetime(df["Dates"], format="mixed")
    df["y"]  = pd.to_numeric(df["Prices"])
    return df[["ds", "y"]].sort_values("ds").reset_index(drop=True)


def fit_model(df, forecast_periods=12):
    m = Prophet(yearly_seasonality=True, weekly_seasonality=False,
                daily_seasonality=False, seasonality_mode="additive")
    m.fit(df)
    future   = m.make_future_dataframe(periods=forecast_periods, freq="ME")
    forecast = m.predict(future)
    return m, forecast


def backtest(df, test_size=6):
    """Hold out last `test_size` months and check forecast accuracy."""
    train, test = df.iloc[:-test_size], df.iloc[-test_size:]

    _, fc = fit_model(train, forecast_periods=test_size)
    preds   = fc.set_index("ds")["yhat"].reindex(test["ds"].values).values
    actuals = test["y"].values

    mae  = mean_absolute_error(actuals, preds)
    rmse = np.sqrt(mean_squared_error(actuals, preds))
    print(f"Backtest ({test['ds'].iloc[0].date()} to {test['ds'].iloc[-1].date()})")
    print(f"  MAE:  ${mae:.4f}")
    print(f"  RMSE: ${rmse:.4f}\n")
    return test, fc, mae, rmse


def get_price(forecast, date):
    date = pd.to_datetime(date)
    idx  = (forecast["ds"] - date).abs().argmin()
    return forecast.iloc[idx]["yhat"]


def value_contract(forecast, inject_date, withdraw_date, volume_mmbtu=1.0):
    d1, d2 = pd.to_datetime(inject_date), pd.to_datetime(withdraw_date)
    months_stored = (d2.year - d1.year) * 12 + (d2.month - d1.month)

    buy_price  = get_price(forecast, inject_date)
    sell_price = get_price(forecast, withdraw_date)

    gross_revenue  = (sell_price - buy_price) * volume_mmbtu * 1_000_000
    storage_cost   = STORAGE_COST_PER_MONTH   * months_stored
    handling_cost  = INJECTION_COST_PER_MMBTU * volume_mmbtu * 2
    transport_cost = TRANSPORTATION_FEE * 2
    total_cost     = storage_cost + handling_cost + transport_cost
    net_pnl        = gross_revenue - total_cost

    print(f"Contract: inject {inject_date} @ ${buy_price:.4f}, withdraw {withdraw_date} @ ${sell_price:.4f}")
    print(f"  Gross revenue : ${gross_revenue:>12,.2f}")
    print(f"  Storage       : ${storage_cost:>12,.2f}  ({months_stored} months)")
    print(f"  Handling      : ${handling_cost:>12,.2f}")
    print(f"  Transport     : ${transport_cost:>12,.2f}")
    print(f"  Net P&L       : ${net_pnl:>12,.2f}\n")
    return net_pnl


def plot_results(df, forecast, test, bt_forecast, inject_date, withdraw_date):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle("Natural Gas Price Model")
    cutoff = df["ds"].max()

    # Forecast plot
    ax = axes[0]
    ax.plot(df["ds"], df["y"], label="Historical")
    fut = forecast[forecast["ds"] > cutoff]
    ax.plot(fut["ds"], fut["yhat"], "--", label="Forecast")
    ax.fill_between(fut["ds"], fut["yhat_lower"], fut["yhat_upper"], alpha=0.2)
    for date, label in [(inject_date, "Inject"), (withdraw_date, "Withdraw")]:
        p = get_price(forecast, date)
        ax.axvline(pd.to_datetime(date), linestyle=":", linewidth=1)
        ax.annotate(f"{label}\n${p:.2f}", xy=(pd.to_datetime(date), p),
                    xytext=(6, 6), textcoords="offset points", fontsize=8)
    ax.set_title("Forecast")
    ax.set_ylabel("Price ($/MMBtu)")
    ax.legend()

    # Backtest plot
    ax = axes[1]
    preds = bt_forecast.set_index("ds")["yhat"].reindex(test["ds"].values).values
    ax.plot(test["ds"], test["y"].values, label="Actual", marker="o")
    ax.plot(test["ds"], preds, "--", label="Predicted", marker="s")
    ax.fill_between(
        test["ds"],
        bt_forecast.set_index("ds")["yhat_lower"].reindex(test["ds"].values).values,
        bt_forecast.set_index("ds")["yhat_upper"].reindex(test["ds"].values).values,
        alpha=0.2
    )
    ax.set_title("Out-of-Sample Backtest (last 6 months)")
    ax.legend()

    plt.tight_layout()
    plt.savefig("gas_pricing_output.png", dpi=150, bbox_inches="tight")
    plt.show()


if __name__ == "__main__":
    df = load_data("Nat_Gas.csv")

    # Out-of-sample backtest to validate the model before trusting the forecast
    test, bt_forecast, mae, rmse = backtest(df, test_size=6)

    # Fit on full data and forecast 12 months ahead
    model, forecast = fit_model(df, forecast_periods=12)

    # Value the storage contract
    net_pnl = value_contract(forecast, "2024-06-01", "2025-01-01", volume_mmbtu=1.0)

    plot_results(df, forecast, test, bt_forecast, "2024-06-01", "2025-01-01")