"""
Risk-metrics module.
Computes portfolio-level risk statistics from historical OHLCV close prices:
  - Annualized Sharpe Ratio
  - Maximum Drawdown (negative float)
  - Annualized Volatility
  - Win Rate
"""

import numpy as np
import pandas as pd

RISK_FREE_RATE = 0.02  # 2 % annual

MARKET_PERIODS_PER_YEAR = {
    "1m": 390 * 252,
    "2m": 195 * 252,
    "5m": 78 * 252,
    "15m": 26 * 252,
    "30m": 13 * 252,
    "60m": 7 * 252,
    "1h": 7 * 252,
    "90m": 5 * 252,
    "1d": 252,
    "1wk": 52,
    "1mo": 12,
}

CONTINUOUS_PERIODS_PER_YEAR = {
    "1m": 60 * 24 * 365,
    "2m": 30 * 24 * 365,
    "5m": 12 * 24 * 365,
    "15m": 4 * 24 * 365,
    "30m": 2 * 24 * 365,
    "60m": 24 * 365,
    "1h": 24 * 365,
    "90m": 16 * 365,
    "1d": 365,
    "1wk": 52,
    "1mo": 12,
}


def _periods_per_year(interval: str, ticker: str | None = None) -> int:
    """Choose an annualization factor based on bar interval and asset calendar."""
    is_continuous = bool(ticker and ticker.upper().endswith("-USD"))
    periods = CONTINUOUS_PERIODS_PER_YEAR if is_continuous else MARKET_PERIODS_PER_YEAR
    return periods.get(interval, periods["1d"])


def compute_risk_metrics(
    df: pd.DataFrame,
    interval: str = "1d",
    ticker: str | None = None,
) -> dict[str, float]:
    """Derive risk metrics from a DataFrame that contains a ``Close`` column.

    Parameters
    ----------
    df : DataFrame
        Must have a ``Close`` column with at least two rows.

    Returns
    -------
    dict with keys ``sharpe``, ``max_drawdown``, ``annualized_volatility``,
    ``win_rate``.  ``max_drawdown`` is always a negative float (e.g. -0.31
    means a 31 % peak-to-trough drop).
    """
    period_returns = df["Close"].pct_change().dropna()
    periods_per_year = _periods_per_year(interval, ticker)

    mean_ret = period_returns.mean()
    std_ret = period_returns.std()

    # Annualized Sharpe Ratio
    period_rf = RISK_FREE_RATE / periods_per_year
    sharpe = (
        (mean_ret - period_rf) / std_ret * np.sqrt(periods_per_year)
        if std_ret != 0
        else 0.0
    )

    # Maximum Drawdown (returned as a negative float)
    cumulative = (1 + period_returns).cumprod()
    rolling_max = cumulative.cummax()
    drawdown = (cumulative - rolling_max) / rolling_max
    max_drawdown = float(drawdown.min())  # worst trough, already negative

    # Annualized Volatility
    ann_vol = std_ret * np.sqrt(periods_per_year)

    # Win Rate (% of periods with a positive return)
    win_rate = float((period_returns > 0).sum() / len(period_returns) * 100)

    return {
        "sharpe": round(float(sharpe), 4),
        "max_drawdown": round(max_drawdown, 4),
        "annualized_volatility": round(float(ann_vol), 4),
        "win_rate": round(win_rate, 2),
    }


# ── smoke test ───────────────────────────────────────────────────────────────
if __name__ == "__main__":
    np.random.seed(42)

    # Simulate 200 trading days of a random-walk price series starting at $100
    returns = np.random.normal(loc=0.0005, scale=0.015, size=200)
    prices = 100 * np.cumprod(1 + returns)
    prices = np.insert(prices, 0, 100.0)  # day-0 anchor

    df = pd.DataFrame({"Close": prices})
    metrics = compute_risk_metrics(df)

    print("=== Risk Metrics (synthetic data, 200 trading days) ===")
    print(f"  Sharpe Ratio:          {metrics['sharpe']}")
    print(f"  Max Drawdown:          {metrics['max_drawdown']}")
    print(f"  Annualized Volatility: {metrics['annualized_volatility']}")
    print(f"  Win Rate:              {metrics['win_rate']}%")

    assert metrics["max_drawdown"] < 0, (
        f"max_drawdown must be negative, got {metrics['max_drawdown']}"
    )
    print("\n  ✓ max_drawdown is negative as expected")
    print("\nRisk smoke test passed.")
