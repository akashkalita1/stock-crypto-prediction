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

TRADING_DAYS = 252
RISK_FREE_RATE = 0.02  # 2 % annual


def compute_risk_metrics(df: pd.DataFrame) -> dict[str, float]:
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
    daily_returns = df["Close"].pct_change().dropna()

    mean_ret = daily_returns.mean()
    std_ret = daily_returns.std()

    # Annualized Sharpe Ratio
    daily_rf = RISK_FREE_RATE / TRADING_DAYS
    sharpe = (mean_ret - daily_rf) / std_ret * np.sqrt(TRADING_DAYS) if std_ret != 0 else 0.0

    # Maximum Drawdown (returned as a negative float)
    cumulative = (1 + daily_returns).cumprod()
    rolling_max = cumulative.cummax()
    drawdown = (cumulative - rolling_max) / rolling_max
    max_drawdown = float(drawdown.min())  # worst trough, already negative

    # Annualized Volatility
    ann_vol = std_ret * np.sqrt(TRADING_DAYS)

    # Win Rate (% of days with a positive return)
    win_rate = float((daily_returns > 0).sum() / len(daily_returns) * 100)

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
