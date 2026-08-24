from dataclasses import dataclass


@dataclass
class StrategyConfig:
    """كل بارامترات النموذج قابلة للتعديل من واجهة المستخدم."""

    # RSI
    rsi_period: int = 14
    rsi_overbought: float = 68.0   # عتبة القمة الأولى في نموذج M
    rsi_oversold: float = 32.0     # عتبة القاع الأول في نموذج W (مرآة 100-68)

    # اكتشاف القمم/القيعان (Fractal Swing)
    swing_lookback: int = 5        # عدد الشموع يمين/يسار لتأكيد القمة أو القاع

    # قوة الشموع المكوّنة للحركة نحو القمة/القاع
    strong_body_ratio: float = 0.6         # جسم الشمعة / المدى الكلي >= هذه النسبة يعتبر قوي
    strong_leg_min_fraction: float = 0.5   # نسبة الشموع القوية المطلوبة في الساق الصاعدة/الهابطة

    # تطابق القمة الثانية مع الأولى (أو العكس للقيعان)
    peak_tolerance_pct: float = 0.15  # هامش تسامح % لاعتبار القمتين "متساويتين"

    # شرط السياق: القمة الأولى يجب أن تكون أعلى من القمة التي سبقتها (والعكس للقيعان)
    require_context_filter: bool = True
    context_lookback: int = 30

    # حدود زمنية للنموذج
    max_pattern_bars: int = 60          # أقصى عدد شموع بين القمة الأولى والثانية
    pending_order_expiry_bars: int = 20  # صلاحية أمر الدخول المعلق بعد كسر القاع/القمة

    # الدخول
    require_close_break: bool = True   # الكسر يعتمد على إغلاق الشمعة وليس الفتيل فقط
    entry_buffer_pct: float = 0.0      # هامش إضافي على مستوى الدخول (سبريد/انزلاق)

    # إدارة الصفقة (بوحدة R = المسافة بين الدخول ووقف الخسارة)
    risk_reward_target: float = 2.0    # هدف الإغلاق الجزئي الأول (2R)
    partial_close_pct: float = 50.0    # نسبة الإغلاق الجزئي عند الهدف الأول
    trail_lock_r: float = 3.0          # بعد الإغلاق الجزئي، ينقل الوقف ليؤمن هذا القدر من الربح
    final_close_r: float = 4.0         # إغلاق نهائي للجزء المتبقي عند هذا الهدف
