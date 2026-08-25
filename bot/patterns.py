from dataclasses import dataclass, field

import pandas as pd

from .config import StrategyConfig
from .indicators import body_ratio, leg_is_strong
from .swings import Swing, find_swings


@dataclass
class PatternSignal:
    kind: str  # "double_top" (M -> بيع) or "double_bottom" (W -> شراء)
    extreme1: Swing   # القمة الأولى (M) أو القاع الأول (W)
    neckline: Swing   # القاع بين القمتين (M) أو القمة بين القاعين (W)
    extreme2: Swing   # القمة الثانية (M) أو القاع الثاني (W)
    break_idx: int    # الشمعة التي كسرت خط الرقبة
    entry_price: float      # مستوى الأمر المعلق (خط الرقبة)
    stop_loss: float
    risk: float              # R بالنقاط/الوحدات
    target_partial: float    # هدف 2R (افتراضيًا)
    target_trail: float      # مستوى قفل الربح بعد الإغلاق الجزئي (3R)
    target_final: float      # هدف الإغلاق النهائي (4R)


def _context_ok(swings: list[Swing], peak1: Swing, all_idx: int, cfg: StrategyConfig, want: str) -> bool:
    if not cfg.require_context_filter:
        return True
    prior = [
        s for s in swings
        if s.kind == want
        and s.idx < peak1.idx
        and s.idx >= peak1.idx - cfg.context_lookback
        and s.idx != peak1.idx
    ]
    if not prior:
        return False
    prior_extreme = max(prior, key=lambda s: s.idx)  # أقرب قمة/قاع سابقة
    if want == "high":
        return peak1.price > prior_extreme.price
    return peak1.price < prior_extreme.price


def detect_double_top_divergence(df: pd.DataFrame, rsi: pd.Series, cfg: StrategyConfig) -> list[PatternSignal]:
    """نموذج M: قمتان + تباعد هابط في RSI -> إشارة بيع."""
    swings = find_swings(df, rsi, cfg.swing_lookback)
    br = body_ratio(df)
    signals: list[PatternSignal] = []

    highs = [s for s in swings if s.kind == "high"]
    lows = [s for s in swings if s.kind == "low"]

    for peak1 in highs:
        if peak1.rsi < cfg.rsi_overbought:
            continue

        # الساق الصاعدة قبل القمة الأولى يجب أن تكون قوية
        prior_lows = [s for s in lows if s.idx < peak1.idx]
        if not prior_lows:
            continue
        leg_start = max(prior_lows, key=lambda s: s.idx)
        if not leg_is_strong(df, leg_start.idx, peak1.idx, br, "up", cfg.strong_body_ratio, cfg.strong_leg_min_fraction):
            continue

        if not _context_ok(swings, peak1, peak1.idx, cfg, want="high"):
            continue

        # القاع الأول بعد القمة الأولى
        trough1_candidates = [s for s in lows if peak1.idx < s.idx <= peak1.idx + cfg.max_pattern_bars]
        if not trough1_candidates:
            continue
        trough1 = min(trough1_candidates, key=lambda s: s.idx)

        # القمة الثانية بعد القاع الأول
        peak2_candidates = [
            s for s in highs
            if trough1.idx < s.idx <= peak1.idx + cfg.max_pattern_bars
        ]
        for peak2 in peak2_candidates:
            tol = peak1.price * (cfg.peak_tolerance_pct / 100.0)
            if peak2.price < peak1.price - tol:
                continue  # القمة الثانية لازم تكون أعلى أو مساوية (بهامش تسامح)
            if peak2.rsi >= peak1.rsi:
                continue  # يجب تباعد هابط: RSI القمة الثانية أقل من الأولى

            if not leg_is_strong(df, trough1.idx, peak2.idx, br, "up", cfg.strong_body_ratio, cfg.strong_leg_min_fraction):
                continue

            # البحث عن كسر القاع1 بعد القمة الثانية
            break_idx = None
            search_end = min(len(df) - 1, peak2.idx + cfg.max_pattern_bars)
            for i in range(peak2.idx + 1, search_end + 1):
                broke = (df["close"].iloc[i] < trough1.price) if cfg.require_close_break else (df["low"].iloc[i] < trough1.price)
                if broke:
                    break_idx = i
                    break
            if break_idx is None:
                continue

            entry_price = trough1.price * (1 - cfg.entry_buffer_pct / 100.0)
            stop_loss = max(peak1.price, peak2.price)
            risk = stop_loss - entry_price
            if risk <= 0:
                continue

            signals.append(PatternSignal(
                kind="double_top",
                extreme1=peak1, neckline=trough1, extreme2=peak2, break_idx=break_idx,
                entry_price=entry_price,
                stop_loss=stop_loss,
                risk=risk,
                target_partial=entry_price - risk * cfg.risk_reward_target,
                target_trail=entry_price - risk * cfg.trail_lock_r,
                target_final=entry_price - risk * cfg.final_close_r,
            ))
            break  # أول قمة ثانية صالحة تكفي لهذا النموذج

    return signals


def detect_double_bottom_divergence(df: pd.DataFrame, rsi: pd.Series, cfg: StrategyConfig) -> list[PatternSignal]:
    """نموذج W (مرآة نموذج M): قاعان + تباعد صاعد في RSI -> إشارة شراء."""
    swings = find_swings(df, rsi, cfg.swing_lookback)
    br = body_ratio(df)
    signals: list[PatternSignal] = []

    highs = [s for s in swings if s.kind == "high"]
    lows = [s for s in swings if s.kind == "low"]

    for trough1 in lows:
        if trough1.rsi > cfg.rsi_oversold:
            continue

        prior_highs = [s for s in highs if s.idx < trough1.idx]
        if not prior_highs:
            continue
        leg_start = max(prior_highs, key=lambda s: s.idx)
        if not leg_is_strong(df, leg_start.idx, trough1.idx, br, "down", cfg.strong_body_ratio, cfg.strong_leg_min_fraction):
            continue

        if not _context_ok(swings, trough1, trough1.idx, cfg, want="low"):
            continue

        peak1_candidates = [s for s in highs if trough1.idx < s.idx <= trough1.idx + cfg.max_pattern_bars]
        if not peak1_candidates:
            continue
        peak_between = min(peak1_candidates, key=lambda s: s.idx)

        trough2_candidates = [
            s for s in lows
            if peak_between.idx < s.idx <= trough1.idx + cfg.max_pattern_bars
        ]
        for trough2 in trough2_candidates:
            tol = trough1.price * (cfg.peak_tolerance_pct / 100.0)
            if trough2.price > trough1.price + tol:
                continue  # القاع الثاني لازم يكون أدنى أو مساوٍ (بهامش تسامح)
            if trough2.rsi <= trough1.rsi:
                continue  # تباعد صاعد: RSI القاع الثاني أعلى من الأول

            if not leg_is_strong(df, peak_between.idx, trough2.idx, br, "down", cfg.strong_body_ratio, cfg.strong_leg_min_fraction):
                continue

            break_idx = None
            search_end = min(len(df) - 1, trough2.idx + cfg.max_pattern_bars)
            for i in range(trough2.idx + 1, search_end + 1):
                broke = (df["close"].iloc[i] > peak_between.price) if cfg.require_close_break else (df["high"].iloc[i] > peak_between.price)
                if broke:
                    break_idx = i
                    break
            if break_idx is None:
                continue

            entry_price = peak_between.price * (1 + cfg.entry_buffer_pct / 100.0)
            stop_loss = min(trough1.price, trough2.price)
            risk = entry_price - stop_loss
            if risk <= 0:
                continue

            signals.append(PatternSignal(
                kind="double_bottom",
                extreme1=trough1, neckline=peak_between, extreme2=trough2, break_idx=break_idx,
                entry_price=entry_price,
                stop_loss=stop_loss,
                risk=risk,
                target_partial=entry_price + risk * cfg.risk_reward_target,
                target_trail=entry_price + risk * cfg.trail_lock_r,
                target_final=entry_price + risk * cfg.final_close_r,
            ))
            break

    return signals
