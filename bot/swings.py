from dataclasses import dataclass

import pandas as pd


@dataclass
class Swing:
    idx: int
    price: float
    rsi: float
    kind: str  # "high" or "low"


def find_swings(df: pd.DataFrame, rsi: pd.Series, lookback: int) -> list[Swing]:
    """اكتشاف القمم والقيعان بطريقة Fractal: الشمعة تكون قمة/قاع إذا كانت
    الأعلى/الأدنى ضمن نافذة (lookback) شمعة قبلها وبعدها."""
    swings: list[Swing] = []
    n = len(df)
    highs = df["high"].values
    lows = df["low"].values

    for i in range(lookback, n - lookback):
        window_high = highs[i - lookback : i + lookback + 1]
        window_low = lows[i - lookback : i + lookback + 1]

        if highs[i] == window_high.max() and (window_high == window_high.max()).sum() == 1:
            swings.append(Swing(idx=i, price=highs[i], rsi=rsi.iloc[i], kind="high"))
        elif lows[i] == window_low.min() and (window_low == window_low.min()).sum() == 1:
            swings.append(Swing(idx=i, price=lows[i], rsi=rsi.iloc[i], kind="low"))

    swings.sort(key=lambda s: s.idx)
    return swings
