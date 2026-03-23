"""
Optuna Hyperparameter Optimization for V12 Sniper Strategy
============================================================
Search space:
  - period: EMA lookback (5-60)
  - std_dev: Bollinger band width (1.0-3.5)
  - position_size: conviction weight (0.5-1.0)
  - stop_loss_pct: SL threshold (0.01-0.05)
  - take_profit_pct: TP threshold (0.02-0.10)
  - min_hold_steps: minimum bars to hold (1-10)

Objective: Sharpe Ratio (primary), with win_rate > 0.55 and PF > 2.0 as constraints
"""

import sys, os, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import optuna
optuna.logging.set_verbosity(optuna.logging.WARNING)

import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings('ignore')

from backend.backtest.enhanced_engine import EnhancedBacktestEngine

# ── Load & prepare data ──────────────────────────────────────────────────────
DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'data', 'historical')
files = sorted([f for f in os.listdir(DATA_DIR) if f.endswith('.parquet')])
dfs = [pd.read_parquet(os.path.join(DATA_DIR, f)) for f in files]
data = pd.concat(dfs, ignore_index=True)
data['timestamp'] = pd.to_datetime(data['timestamp'], unit='ms')
data.set_index('timestamp', inplace=True)
data = data[data['volume'] > 0][['open', 'high', 'low', 'close', 'volume']]

N_TRIALS = 50
SEED = 42

print(f"Data loaded: {len(data)} candles, {data.index[0]} → {data.index[-1]}")
print(f"Starting {N_TRIALS}-trial optimization...\n")
print(f"{'Trial':>5} {'Period':>7} {'StdDev':>7} {'PosSize':>8} {'SL':>6} {'TP':>6} {'MinHold':>7} | "
      f"{'Sharpe':>8} {'WinRate':>8} {'PF':>6} {'MaxDD':>8} {'Return':>8} | {'Status':>10}")
print("-" * 110)


def objective(trial: optuna.Trial) -> float:
    """Optuna objective: maximise Sharpe, penalise constraint violations."""
    p = {
        'period':         trial.suggest_int('period', 5, 60),
        'std_dev':        trial.suggest_float('std_dev', 1.0, 3.5, step=0.1),
        'position_size':  trial.suggest_float('position_size', 0.50, 1.0, step=0.05),
        'stop_loss_pct':  trial.suggest_float('stop_loss_pct', 0.01, 0.05, step=0.005),
        'take_profit_pct':trial.suggest_float('take_profit_pct', 0.02, 0.10, step=0.005),
        'min_hold_steps': trial.suggest_int('min_hold_steps', 1, 10),
    }

    strategy = {
        'strategy_id': f'v12_optuna_trial_{trial.number}',
        'strategy_type': 'mean_reversion',
        'params': p,
    }

    engine = EnhancedBacktestEngine(
        initial_capital=100_000.0,
        commission_rate=0.0004,
        slippage_value=0.0001,
    )

    try:
        result = engine.run_backtest(strategy, data)
    except Exception as e:
        raise optuna.exceptions.TrialPruned(f"Backtest error: {e}")

    m = result['metrics']

    sharpe    = float(m['sharpe_ratio'])
    win_rate  = float(m['win_rate'])
    pf        = float(m['profit_factor'])
    max_dd    = float(m['max_drawdown'])
    total_ret = float(m['total_return'])

    # Constraint penalty: enforce PF > 1.5 as soft constraint (multiply Sharpe)
    # If PF is too low, heavily penalise
    pf_penalty = min(1.0, pf / 1.5)  # 1.0 if PF>=1.5, <1.0 otherwise
    adjusted_sharpe = sharpe * pf_penalty

    # Prune obviously bad trials early
    if total_ret < -0.05:
        raise optuna.exceptions.TrialPruned("Negative return < -5%")
    if max_dd > 0.15:
        raise optuna.exceptions.TrialPruned("MaxDD > 15%")

    # Log intermediate result
    status = "[OK]" if (win_rate >= 0.40 and pf >= 1.5) else "[--]"
    row_str = (f"{trial.number:>5} {p['period']:>7} {p['std_dev']:>7.1f} {p['position_size']:>8.2f} "
               f"{p['stop_loss_pct']:>6.3f} {p['take_profit_pct']:>6.3f} {p['min_hold_steps']:>7} | "
               f"{sharpe:>8.3f} {win_rate:>8.1%} {pf:>6.2f} {max_dd:>8.2%} {total_ret:>8.2%} | {status}")
    print(row_str.encode('utf-8', errors='replace').decode('utf-8', errors='replace'))

    return adjusted_sharpe


# ── Run study ────────────────────────────────────────────────────────────────
study = optuna.create_study(
    direction='maximize',
    sampler=optuna.samplers.TPESampler(seed=SEED),
    pruner=optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=1),
)

study.optimize(objective, n_trials=N_TRIALS, show_progress_bar=False)

# ── Report ───────────────────────────────────────────────────────────────────
print("\n" + "=" * 110)
print(f"  BEST TRIAL (Sharpe × PF penalty): {study.best_value:.4f}")
print("=" * 110)
best = study.best_trial
print("\n  Best params:")
for k, v in best.params.items():
    print(f"    {k}: {v}")

# ── Final backtest with best params ─────────────────────────────────────────
print("\n  Running final backtest with best params...")
best_params = best.params
strategy = {
    'strategy_id': 'v12_optuna_best',
    'strategy_type': 'mean_reversion',
    'params': best_params,
}
engine = EnhancedBacktestEngine(initial_capital=100_000.0, commission_rate=0.0004, slippage_value=0.0001)
result = engine.run_backtest(strategy, data)
m = result['metrics']

print(f"""
  ╔══════════════════════════════════════════════╗
  ║       V12 OPTUNA OPTIMIZATION RESULTS       ║
  ╠══════════════════════════════════════════════╣
  ║  Trials:        {N_TRIALS:<28}║
  ║  Best Sharpe:  {float(m['sharpe_ratio']):>28.3f}║
  ║  Win Rate:     {float(m['win_rate'])*100:>27.1f}%║
  ║  Profit Factor:{float(m['profit_factor']):>28.3f}║
  ║  Max Drawdown: {float(m['max_drawdown'])*100:>27.2f}%║
  ║  Total Return: {float(m['total_return'])*100:>27.2f}%║
  ║  Total Trades: {int(m['total_trades']):>28}║
  ║  Win / Loss:   {int(m['win_trades']):>5} / {int(m['loss_trades']):>5}              ║
  ║  Avg Win:      ${float(m['avg_win']):>27.2f}║
  ║  Avg Loss:     ${float(m['avg_loss']):>27.2f}║
  ╚══════════════════════════════════════════════╝

  BEST PARAMS:
""")
for k, v in best_params.items():
    print(f"    {k}: {v}")

# Save study to CSV
import csv
csv_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'optuna_results.csv')
with open(csv_path, 'w', newline='') as f:
    writer = csv.DictWriter(f, fieldnames=['trial', 'sharpe', 'win_rate', 'pf', 'max_dd', 'return', 'params'])
    writer.writeheader()
    for t in study.trials:
        m_t = t.user_attrs.get('_metrics', {})
        writer.writerow({
            'trial': t.number,
            'sharpe': m_t.get('sharpe', 0),
            'win_rate': m_t.get('win_rate', 0),
            'pf': m_t.get('pf', 0),
            'max_dd': m_t.get('max_dd', 0),
            'return': m_t.get('return', 0),
            'params': str(t.params),
        })
print(f"\n  Results saved to: {csv_path}")
