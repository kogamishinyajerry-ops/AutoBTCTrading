try:
    from backend.execution.replay_grid_report import build_regime_recommendations
except ImportError:
    from execution.replay_grid_report import build_regime_recommendations


def test_build_regime_recommendations_picks_best_row_per_regime():
    rows = [
        {
            "regime": "baseline",
            "fill_ratio_per_tick": 0.2,
            "order_timeout_sec": 0.01,
            "max_reprice_attempts": 1,
            "return_usd": 1.0,
            "fill_rate": 0.3,
            "cancel_rate": 0.6,
            "reprice_events": 1,
        },
        {
            "regime": "baseline",
            "fill_ratio_per_tick": 0.3,
            "order_timeout_sec": 0.05,
            "max_reprice_attempts": 1,
            "return_usd": 1.2,
            "fill_rate": 0.5,
            "cancel_rate": 0.0,
            "reprice_events": 0,
        },
        {
            "regime": "range_reversion",
            "fill_ratio_per_tick": 0.3,
            "order_timeout_sec": 0.01,
            "max_reprice_attempts": 1,
            "return_usd": 0.7,
            "fill_rate": 0.4,
            "cancel_rate": 0.2,
            "reprice_events": 1,
        },
    ]

    recommendations = build_regime_recommendations(rows)

    assert set(recommendations.keys()) == {"aggressive", "conservative"}

    aggressive_baseline = next(item for item in recommendations["aggressive"] if item["regime"] == "baseline")
    conservative_baseline = next(item for item in recommendations["conservative"] if item["regime"] == "baseline")

    assert aggressive_baseline["recommended_parameters"]["order_timeout_sec"] == 0.05
    assert aggressive_baseline["expected_metrics"]["return_usd"] == 1.2
    assert conservative_baseline["recommended_parameters"]["order_timeout_sec"] == 0.05


def test_conservative_recommendations_penalize_dirty_execution_more_heavily():
    rows = [
        {
            "regime": "baseline",
            "fill_ratio_per_tick": 0.5,
            "order_timeout_sec": 0.01,
            "max_reprice_attempts": 1,
            "return_usd": 2.0,
            "fill_rate": 0.33,
            "cancel_rate": 0.67,
            "reprice_events": 1,
        },
        {
            "regime": "baseline",
            "fill_ratio_per_tick": 0.3,
            "order_timeout_sec": 0.05,
            "max_reprice_attempts": 1,
            "return_usd": 1.5,
            "fill_rate": 0.5,
            "cancel_rate": 0.0,
            "reprice_events": 0,
        },
    ]

    recommendations = build_regime_recommendations(rows)

    aggressive = next(item for item in recommendations["aggressive"] if item["regime"] == "baseline")
    conservative = next(item for item in recommendations["conservative"] if item["regime"] == "baseline")

    assert aggressive["recommended_parameters"]["fill_ratio_per_tick"] == 0.5
    assert conservative["recommended_parameters"]["fill_ratio_per_tick"] == 0.3


def test_baseline_conservative_recommendations_prefer_no_reprice_path():
    rows = [
        {
            "regime": "baseline",
            "fill_ratio_per_tick": 0.3,
            "order_timeout_sec": 0.05,
            "max_reprice_attempts": 1,
            "return_usd": 1.2,
            "fill_rate": 0.4,
            "cancel_rate": 0.25,
            "reprice_events": 1,
        },
        {
            "regime": "baseline",
            "fill_ratio_per_tick": 0.3,
            "order_timeout_sec": 0.08,
            "max_reprice_attempts": 0,
            "return_usd": 1.0,
            "fill_rate": 0.35,
            "cancel_rate": 0.2,
            "reprice_events": 0,
        },
    ]

    recommendations = build_regime_recommendations(rows)
    conservative = next(item for item in recommendations["conservative"] if item["regime"] == "baseline")

    assert conservative["recommended_parameters"]["order_timeout_sec"] == 0.08
    assert conservative["recommended_parameters"]["max_reprice_attempts"] == 0
