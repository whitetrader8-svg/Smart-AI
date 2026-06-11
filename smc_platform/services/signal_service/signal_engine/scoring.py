"""Steps 5 + 7 — rule-based score and final score combination.

Component formulas (all clipped to ``[0, 1]``):

- ``impulse``      = clip(impulse_atr_ratio / 3.0)         # 3·ATR impulse → 1.0
- ``freshness``    = clip(1 - age_bars / freshness_decay_bars)  # config decay window
- ``rr``           = clip((rr - min_rr) / 2.0)             # min_rr → 0, min_rr+2 → 1
- ``htf_align``    = 1.0 if features.htf_trend_alignment else 0.0
- ``confluence``   = (fvg_present + sweep_recently) / 2.0

``rule_based_score = Σ w_i · component_i``
``final_score      = weight_rule · rule + weight_ml · ml_prob``
"""

from decimal import Decimal

from .config import SignalEngineConfig
from .dto import SignalFeatures

_ZERO = Decimal("0")
_ONE = Decimal("1")
_TWO = Decimal("2")
_THREE = Decimal("3")


def _clip01(value: Decimal) -> Decimal:
    if value < _ZERO:
        return _ZERO
    if value > _ONE:
        return _ONE
    return value


def rule_based_score(
    features: SignalFeatures,
    rr: Decimal,
    config: SignalEngineConfig,
) -> Decimal:
    """Weighted sum of feature components in ``[0, 1]``."""
    impulse_c = _clip01(features.impulse_atr_ratio / _THREE)
    freshness_c = _clip01(
        _ONE - Decimal(features.structure_age_bars) / Decimal(config.freshness_decay_bars)
    )
    rr_c = _clip01((rr - config.min_rr) / _TWO)
    htf_c = _ONE if features.htf_trend_alignment else _ZERO
    fvg_part = _ONE if features.fvg_present_in_zone else _ZERO
    sweep_part = _ONE if features.sweep_recently else _ZERO
    confluence_c = (fvg_part + sweep_part) / _TWO

    return (
        config.w_impulse * impulse_c
        + config.w_freshness * freshness_c
        + config.w_rr * rr_c
        + config.w_htf_align * htf_c
        + config.w_confluence * confluence_c
    )


def final_score(
    rule_score: Decimal,
    ml_prob: Decimal | None,
    config: SignalEngineConfig,
) -> Decimal:
    """``b · rule + a · ml`` with weights enforced to sum to 1.0 in config."""
    ml_component = ml_prob if ml_prob is not None else _ZERO
    return config.weight_rule * rule_score + config.weight_ml * ml_component
