from dataclasses import dataclass

import pandas as pd

from .config import StrategyConfig
from .patterns import PatternSignal, detect_double_bottom_divergence, detect_double_top_divergence


@dataclass
class TradeResult:
    signal: PatternSignal
    status: str            # "filled_win" | "filled_loss" | "expired" | "invalidated"
    entry_idx: int | None = None
    exit_idx: int | None = None
    r_realized: float = 0.0
    notes: str = ""


def _simulate_short(df: pd.DataFrame, sig: PatternSignal, cfg: StrategyConfig) -> TradeResult:
    start = sig.break_idx + 1
    expiry = min(len(df) - 1, sig.break_idx + cfg.pending_order_expiry_bars)

    # 1) انتظار تفعيل أمر البيع المعلق عند خط الرقبة (والتحقق من عدم إبطال النموذج قبلها)
    entry_idx = None
    for i in range(start, expiry + 1):
        if df["close"].iloc[i] > sig.extreme2.price:
            return TradeResult(sig, "invalidated", notes="إغلاق فوق القمة الثانية قبل الدخول")
        if df["high"].iloc[i] >= sig.entry_price:
            entry_idx = i
            break
    if entry_idx is None:
        return TradeResult(sig, "expired", notes="لم يصل السعر لمستوى الدخول خلال فترة الصلاحية")

    # 2) إدارة الصفقة بعد الدخول
    remaining_after_partial = 1 - cfg.partial_close_pct / 100.0
    partial_done = False
    current_sl = sig.stop_loss

    for i in range(entry_idx, len(df)):
        bar = df.iloc[i]
        # تشاؤمي: نفترض أن وقف الخسارة يُضرب أولاً إذا تحقق الشرطان بنفس الشمعة
        if bar["high"] >= current_sl:
            if not partial_done:
                return TradeResult(sig, "filled_loss", entry_idx, i, -1.0, "ضرب وقف الخسارة الأصلي")
            r_partial = cfg.risk_reward_target * (cfg.partial_close_pct / 100.0)
            r_rest = cfg.trail_lock_r * remaining_after_partial
            return TradeResult(sig, "filled_win", entry_idx, i, r_partial + r_rest, "ضرب الوقف المتحرك بعد تأمين الجزئي")

        if not partial_done and bar["low"] <= sig.target_partial:
            partial_done = True
            current_sl = sig.target_trail

        if partial_done and bar["low"] <= sig.target_final:
            r_partial = cfg.risk_reward_target * (cfg.partial_close_pct / 100.0)
            r_rest = cfg.final_close_r * remaining_after_partial
            return TradeResult(sig, "filled_win", entry_idx, i, r_partial + r_rest, "تحقق الهدف النهائي")

    status = "filled_win" if partial_done else "expired"
    r = cfg.risk_reward_target * (cfg.partial_close_pct / 100.0) if partial_done else 0.0
    return TradeResult(sig, status, entry_idx, len(df) - 1, r, "نهاية البيانات قبل إغلاق الصفقة كاملة")


def _simulate_long(df: pd.DataFrame, sig: PatternSignal, cfg: StrategyConfig) -> TradeResult:
    start = sig.break_idx + 1
    expiry = min(len(df) - 1, sig.break_idx + cfg.pending_order_expiry_bars)

    entry_idx = None
    for i in range(start, expiry + 1):
        if df["close"].iloc[i] < sig.extreme2.price:
            return TradeResult(sig, "invalidated", notes="إغلاق تحت القاع الثاني قبل الدخول")
        if df["low"].iloc[i] <= sig.entry_price:
            entry_idx = i
            break
    if entry_idx is None:
        return TradeResult(sig, "expired", notes="لم يصل السعر لمستوى الدخول خلال فترة الصلاحية")

    remaining_after_partial = 1 - cfg.partial_close_pct / 100.0
    partial_done = False
    current_sl = sig.stop_loss

    for i in range(entry_idx, len(df)):
        bar = df.iloc[i]
        if bar["low"] <= current_sl:
            if not partial_done:
                return TradeResult(sig, "filled_loss", entry_idx, i, -1.0, "ضرب وقف الخسارة الأصلي")
            r_partial = cfg.risk_reward_target * (cfg.partial_close_pct / 100.0)
            r_rest = cfg.trail_lock_r * remaining_after_partial
            return TradeResult(sig, "filled_win", entry_idx, i, r_partial + r_rest, "ضرب الوقف المتحرك بعد تأمين الجزئي")

        if not partial_done and bar["high"] >= sig.target_partial:
            partial_done = True
            current_sl = sig.target_trail

        if partial_done and bar["high"] >= sig.target_final:
            r_partial = cfg.risk_reward_target * (cfg.partial_close_pct / 100.0)
            r_rest = cfg.final_close_r * remaining_after_partial
            return TradeResult(sig, "filled_win", entry_idx, i, r_partial + r_rest, "تحقق الهدف النهائي")

    status = "filled_win" if partial_done else "expired"
    r = cfg.risk_reward_target * (cfg.partial_close_pct / 100.0) if partial_done else 0.0
    return TradeResult(sig, status, entry_idx, len(df) - 1, r, "نهاية البيانات قبل إغلاق الصفقة كاملة")


def run_backtest(df: pd.DataFrame, rsi: pd.Series, cfg: StrategyConfig) -> list[TradeResult]:
    tops = detect_double_top_divergence(df, rsi, cfg)
    bottoms = detect_double_bottom_divergence(df, rsi, cfg)

    results = [_simulate_short(df, s, cfg) for s in tops]
    results += [_simulate_long(df, s, cfg) for s in bottoms]
    results.sort(key=lambda r: r.signal.break_idx)
    return results


def summarize(results: list[TradeResult]) -> dict:
    taken = [r for r in results if r.status in ("filled_win", "filled_loss")]
    wins = [r for r in taken if r.r_realized > 0]
    losses = [r for r in taken if r.r_realized <= 0]
    total_r = sum(r.r_realized for r in taken)
    gross_win = sum(r.r_realized for r in wins)
    gross_loss = -sum(r.r_realized for r in losses)
    return {
        "عدد النماذج المكتشفة": len(results),
        "عدد الصفقات المنفذة": len(taken),
        "صفقات رابحة": len(wins),
        "صفقات خاسرة": len(losses),
        "نسبة الربح %": round(100 * len(wins) / len(taken), 1) if taken else 0.0,
        "إجمالي R": round(total_r, 2),
        "متوسط R للصفقة": round(total_r / len(taken), 2) if taken else 0.0,
        "Profit Factor": round(gross_win / gross_loss, 2) if gross_loss > 0 else float("inf") if gross_win > 0 else 0.0,
    }
