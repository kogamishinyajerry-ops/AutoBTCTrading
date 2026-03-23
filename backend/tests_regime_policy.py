try:
    from backend.execution.regime_policy import RegimeSwitchController, infer_execution_regime
except ImportError:
    from execution.regime_policy import RegimeSwitchController, infer_execution_regime


def test_infer_execution_regime_defaults_to_baseline_with_short_history():
    assert infer_execution_regime([50000.0, 50001.0, 50002.0]) == "baseline"


def test_infer_execution_regime_detects_trending_breakout():
    closes = [50000.0, 50030.0, 50060.0, 50095.0, 50130.0, 50170.0, 50210.0, 50260.0, 50310.0]
    assert infer_execution_regime(closes) == "trending_breakout"


def test_infer_execution_regime_detects_range_reversion():
    closes = [50000.0, 50005.0, 49998.0, 50002.0, 50001.0, 49999.0, 50003.0, 50000.0, 50002.0]
    assert infer_execution_regime(closes) == "range_reversion"


def test_infer_execution_regime_detects_choppy_reversal():
    closes = [50000.0, 50060.0, 49970.0, 50080.0, 49960.0, 50085.0, 49955.0, 50070.0, 49950.0]
    assert infer_execution_regime(closes) == "choppy_reversal"


def test_regime_switch_controller_requires_confirm_hits_before_switching():
    controller = RegimeSwitchController(initial_regime="baseline", cooldown_sec=30.0, confirm_ticks=3)

    first = controller.update("choppy_reversal", now_ts=100.0)
    second = controller.update("choppy_reversal", now_ts=101.0)
    third = controller.update("choppy_reversal", now_ts=102.0)

    assert first.active_regime == "baseline"
    assert first.changed is False
    assert second.active_regime == "baseline"
    assert second.changed is False
    assert third.active_regime == "choppy_reversal"
    assert third.changed is True


def test_regime_switch_controller_blocks_switches_during_cooldown():
    controller = RegimeSwitchController(initial_regime="baseline", cooldown_sec=30.0, confirm_ticks=2)

    controller.update("trending_breakout", now_ts=100.0)
    first_switch = controller.update("trending_breakout", now_ts=101.0)
    blocked = controller.update("baseline", now_ts=110.0)
    still_blocked = controller.update("baseline", now_ts=111.0)
    switched = controller.update("baseline", now_ts=132.0)

    assert first_switch.active_regime == "trending_breakout"
    assert first_switch.changed is True
    assert blocked.active_regime == "trending_breakout"
    assert blocked.changed is False
    assert still_blocked.active_regime == "trending_breakout"
    assert still_blocked.changed is False
    assert switched.active_regime == "baseline"
    assert switched.changed is True


def test_regime_switch_controller_resets_pending_when_regime_reverts_to_active():
    controller = RegimeSwitchController(initial_regime="baseline", cooldown_sec=0.0, confirm_ticks=3)

    controller.update("choppy_reversal", now_ts=100.0)
    reverted = controller.update("baseline", now_ts=101.0)
    next_attempt = controller.update("choppy_reversal", now_ts=102.0)

    assert reverted.active_regime == "baseline"
    assert reverted.pending_regime is None
    assert next_attempt.pending_regime == "choppy_reversal"
    assert next_attempt.pending_hits == 1
