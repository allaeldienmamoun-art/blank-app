import numpy as np
import pandas as pd


def compute_rsi(close: pd.Series, period: int = 14) -> pd.Series:
    """RSI بطريقة Wilder's smoothing القياسية."""
    delta = close.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)

    avg_gain = gain.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()

    rs = avg_gain / avg_loss.replace(0, np.nan)
    rsi = 100 - (100 / (1 + rs))
    rsi = rsi.where(avg_loss != 0, 100.0)
    return rsi


def body_ratio(df: pd.DataFrame) -> pd.Series:
    rng = (df["high"] - df["low"]).replace(0, np.nan)
    return ((df["close"] - df["open"]).abs() / rng).fillna(0.0)


def is_bullish(df: pd.DataFrame) -> pd.Series:
    return df["close"] > df["open"]


def is_bearish(df: pd.DataFrame) -> pd.Series:
    return df["close"] < df["open"]


def leg_is_strong(
    df: pd.DataFrame,
    start_idx: int,
    end_idx: int,
    body_ratio_series: pd.Series,
    direction: str,
    body_ratio_threshold: float,
    min_fraction: float,
) -> bool:
    """يفحص إن كانت أغلب شموع الساق (من start_idx إلى end_idx) قوية في اتجاه الحركة."""
    if end_idx <= start_idx:
        return False
    segment = df.iloc[start_idx + 1 : end_idx + 1]
    seg_body_ratio = body_ratio_series.iloc[start_idx + 1 : end_idx + 1]
    if direction == "up":
        directional = is_bullish(segment)
    else:
        directional = is_bearish(segment)
    strong = directional & (seg_body_ratio >= body_ratio_threshold)
    if len(segment) == 0:
        return False
    return (strong.sum() / len(segment)) >= min_fraction
