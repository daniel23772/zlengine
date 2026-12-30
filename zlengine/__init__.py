"""Zero Lag ML engine.

A staged trading research system built around the AlgoAlpha
"Zero Lag Trend Signals (MTF)" indicator:

  collect  -> store Deriv candles (Biquote fallback) + indicator states
  train    -> LightGBM (or sklearn fallback) early-transition / exhaustion models
  backtest -> Zero Lag baseline vs ML-assisted signals on out-of-sample data
  forward  -> live observer that records predictions and resolves their outcomes
  serve    -> phone-friendly web app for monitoring, configuration and evaluation
"""

__version__ = "0.1.1"
