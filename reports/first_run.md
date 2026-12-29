# First run report

Generated 2026-12-29 09:04 UTC from `/workspace/chats/6ef2c3830aa9103c805f95de/data/zlengine.db`.

## Data stored

| Symbol | TF | Bars | First | Last |
| --- | --- | ---: | --- | --- |
| BTCUSD | 1m | 8,041 | 2026-12-23 18:50 UTC | 2026-12-29 09:01 UTC |
| BTCUSD | 15m | 24,002 | 2026-04-23 07:45 UTC | 2026-12-29 08:45 UTC |
| BTCUSD | 1H | 8,000 | 2026-01-30 01:00 UTC | 2026-12-29 08:00 UTC |
| BTCUSD | 4H | 2,190 | 2025-12-29 12:00 UTC | 2026-12-29 08:00 UTC |
| BTCUSD | 1D | 500 | 2025-08-17 00:00 UTC | 2026-12-29 00:00 UTC |
| EURUSD | 1m | 1,972 | 2026-12-28 00:00 UTC | 2026-12-29 09:01 UTC |
| EURUSD | 15m | 16,587 | 2026-04-23 05:30 UTC | 2026-12-29 08:45 UTC |
| EURUSD | 1H | 5,535 | 2026-01-29 22:00 UTC | 2026-12-29 08:00 UTC |
| EURUSD | 4H | 1,559 | 2025-12-29 12:00 UTC | 2026-12-29 08:00 UTC |
| EURUSD | 1D | 503 | 2025-05-21 00:00 UTC | 2026-12-29 00:00 UTC |
| XAUUSD | 1m | 1,912 | 2026-12-28 00:00 UTC | 2026-12-29 09:01 UTC |
| XAUUSD | 15m | 15,913 | 2026-04-23 05:30 UTC | 2026-12-29 08:45 UTC |
| XAUUSD | 1H | 5,290 | 2026-01-29 23:00 UTC | 2026-12-29 08:00 UTC |
| XAUUSD | 4H | 1,545 | 2025-12-29 12:00 UTC | 2026-12-29 08:00 UTC |
| XAUUSD | 1D | 503 | 2025-05-20 00:00 UTC | 2026-12-29 00:00 UTC |

Indicator states stored: 73,610 rows (execution timeframes).

## Models (holdout test slice: last 15% of labeled bars)

### scalp — backend `lightgbm`, 10,947 labeled rows, 2026-12-29 08:23 UTC

| Target | Test rows | Base rate | AUC | Avg precision | Brier | Precision @thr | Recall @thr |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Early up (before BUY) | 865 | 37.8% | 0.627 | 0.471 | 0.236 | 51.2% | 31.5% |
| Early down (before SELL) | 777 | 38.5% | 0.715 | 0.666 | 0.214 | 100.0% | 1.7% |
| Up-trend exhaustion | 777 | 38.5% | 0.744 | 0.680 | 0.205 | 95.0% | 6.4% |
| Down-trend exhaustion | 865 | 37.8% | 0.622 | 0.461 | 0.240 | 54.7% | 30.0% |

### intermediate — backend `lightgbm`, 55,679 labeled rows, 2026-12-29 08:24 UTC

| Target | Test rows | Base rate | AUC | Avg precision | Brier | Precision @thr | Recall @thr |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Early up (before BUY) | 4457 | 25.4% | 0.739 | 0.506 | 0.166 | 59.5% | 23.6% |
| Early down (before SELL) | 3893 | 28.3% | 0.786 | 0.586 | 0.160 | 68.1% | 29.4% |
| Up-trend exhaustion | 3893 | 28.3% | 0.784 | 0.589 | 0.160 | 70.3% | 24.1% |
| Down-trend exhaustion | 4457 | 25.4% | 0.733 | 0.512 | 0.167 | 66.2% | 18.4% |

### long — backend `lightgbm`, 4,447 labeled rows, 2026-12-29 08:24 UTC

| Target | Test rows | Base rate | AUC | Avg precision | Brier | Precision @thr | Recall @thr |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Early up (before BUY) | 323 | 22.0% | 0.809 | 0.576 | 0.132 | 80.0% | 16.9% |
| Early down (before SELL) | 344 | 18.6% | 0.729 | 0.479 | 0.136 | - | 0.0% |
| Up-trend exhaustion | 344 | 18.6% | 0.771 | 0.507 | 0.133 | - | 0.0% |
| Down-trend exhaustion | 323 | 22.0% | 0.818 | 0.581 | 0.136 | - | 0.0% |

## Out-of-sample backtest: Zero Lag alone vs ML-assisted

R = profit divided by the initial stop distance. Cost applied per side. Same higher-timeframe filter and trade lifecycle for both arms.

| Config | Symbol | OOS window | Trades ZL | Total R ZL | Win ZL | Trades ML | Total R ML | Win ML | Early entries | Max DD ZL / ML |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| long | EURUSD | 2026-11-11 08:00 → 2026-12-29 04:00 | 5 | -1.42 | 40.0% | 5 | -1.42 | 40.0% | 0 | 3.19 / 3.19 |
| long | BTCUSD | 2026-11-11 08:00 → 2026-12-29 04:00 | 5 | 10.56 | 40.0% | 5 | 10.56 | 40.0% | 0 | 2.12 / 2.12 |
| long | XAUUSD | 2026-11-11 08:00 → 2026-12-29 04:00 | 1 | -1.01 | 0.0% | 1 | -1.01 | 0.0% | 0 | 1.01 / 1.01 |
| intermediate | EURUSD | 2026-11-20 17:15 → 2026-12-29 08:00 | 41 | -29.35 | 19.5% | 57 | -29.93 | 21.1% | 23 | 29.35 / 33.19 |
| intermediate | BTCUSD | 2026-11-20 17:15 → 2026-12-29 08:00 | 54 | 2.65 | 27.8% | 87 | 5.38 | 27.6% | 28 | 13.75 / 15.94 |
| intermediate | XAUUSD | 2026-11-20 17:15 → 2026-12-29 08:00 | 45 | -4.98 | 26.7% | 62 | -4.93 | 29.0% | 17 | 9.48 / 12.74 |
| scalp | EURUSD | 2026-12-28 22:54 → 2026-12-29 08:18 | 13 | -37.94 | 7.7% | 17 | -46.82 | 5.9% | 7 | 41.64 / 53.44 |
| scalp | BTCUSD | 2026-12-28 22:54 → 2026-12-29 08:18 | 10 | -13.00 | 20.0% | 24 | -38.51 | 12.5% | 20 | 16.39 / 41.44 |
| scalp | XAUUSD | 2026-12-28 22:54 → 2026-12-29 08:18 | 12 | -1.14 | 33.3% | 15 | 2.09 | 33.3% | 9 | 6.82 / 4.22 |

## Early-prediction quality at the configured threshold (out-of-sample)

| Config | Symbol | Dir | Signals | Hit rate | Median lead (bars) | MFE (ATR) | MAE (ATR) | Adverse first | Better entry | Entry gain (ATR) | PnL ML vs ZL (ATR) |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| long | EURUSD | up | 0 | - | - | - | - | - | - | - | - vs - |
| long | EURUSD | down | 0 | - | - | - | - | - | - | - | - vs - |
| long | BTCUSD | up | 15 | 80.0% | 3.5 | 0.81 | 1.34 | 57.1% | 66.7% | 0.25 | -3.78 vs -4.03 |
| long | BTCUSD | down | 0 | - | - | - | - | - | - | - | - vs - |
| long | XAUUSD | up | 0 | - | - | - | - | - | - | - | - vs - |
| long | XAUUSD | down | 0 | - | - | - | - | - | - | - | - vs - |
| intermediate | EURUSD | up | 188 | 63.3% | 5.0 | 1.28 | 1.70 | 56.2% | 88.2% | 0.83 | 0.85 vs 0.02 |
| intermediate | EURUSD | down | 121 | 82.6% | 4.0 | 2.18 | 1.32 | 40.7% | 96.0% | 1.00 | 4.15 vs 3.15 |
| intermediate | BTCUSD | up | 163 | 55.2% | 4.0 | 1.63 | 2.10 | 55.8% | 97.8% | 1.05 | -0.99 vs -2.04 |
| intermediate | BTCUSD | down | 184 | 55.4% | 4.0 | 2.08 | 1.80 | 49.7% | 100.0% | 1.44 | 0.32 vs -1.12 |
| intermediate | XAUUSD | up | 98 | 59.2% | 4.0 | 1.80 | 1.97 | 54.7% | 93.1% | 0.74 | 2.07 vs 1.33 |
| intermediate | XAUUSD | down | 171 | 71.4% | 4.0 | 2.11 | 1.94 | 39.6% | 99.2% | 1.37 | 1.12 vs -0.25 |
| scalp | EURUSD | up | 40 | 65.0% | 5.0 | 2.75 | 2.24 | 37.5% | 96.2% | 1.52 | 2.02 vs 0.50 |
| scalp | EURUSD | down | 0 | - | - | - | - | - | - | - | - vs - |
| scalp | BTCUSD | up | 139 | 43.9% | 6.0 | 1.87 | 3.39 | 64.0% | 98.4% | 1.59 | 0.51 vs -1.08 |
| scalp | BTCUSD | down | 1 | 100.0% | 3.0 | 6.33 | 0.16 | 0.0% | 100.0% | 1.34 | 4.50 vs 3.16 |
| scalp | XAUUSD | up | 22 | 72.7% | 3.0 | 2.40 | 2.04 | 45.5% | 100.0% | 1.46 | 2.81 vs 1.35 |
| scalp | XAUUSD | down | 4 | 100.0% | 4.5 | 2.32 | 1.47 | 25.0% | 100.0% | 1.10 | -2.89 vs -3.99 |

Hit rate: Zero Lag confirmed the flip within the horizon. Median lead: bars between the signal and the confirmation. MAE is measured from the signal close; it can be negative when price never traded against the entry. Adverse first: 1 ATR against before 1 ATR for. Better entry: how often the early entry price beat the Zero Lag confirmation price. PnL: both entries marked to the same exit.

## Forward observer

- Running when this report was made: **no**; started 2026-12-29 08:37 UTC; last update 2026-12-29 09:02 UTC
- Evaluations: 195; resolved predictions: 66; reconnects: 12
- The observer sends no orders.

| Config | Symbol | Bar | Dir | Prob | Signal | Outcome |
| --- | --- | --- | --- | ---: | --- | --- |
| scalp | EURUSD | 2026-12-29 08:46 | up | 0.496 | - | no flip within horizon (MFE 1.2625 ATR, MAE 2.2883 ATR) |
| scalp | EURUSD | 2026-12-29 08:46 | down | 0.649 | - | hit: confirmed after 6 bars, MFE 2.2883 ATR, MAE 1.2625 ATR, entry gain 1.3414 ATR, PnL 0.5523 vs -0.7891 ATR |
| scalp | XAUUSD | 2026-12-29 08:46 | up | 0.358 | - | no flip within horizon (MFE 0.9275 ATR, MAE 4.6595 ATR) |
| scalp | XAUUSD | 2026-12-29 08:46 | down | 0.486 | - | hit: confirmed after 5 bars, MFE 4.6595 ATR, MAE 0.9275 ATR, entry gain 1.1758 ATR, PnL 2.1106 vs 0.9348 ATR |
| scalp | BTCUSD | 2026-12-29 08:46 | up | 0.684 | - | no flip within horizon (MFE 0.7726 ATR, MAE 2.8367 ATR) |
| scalp | BTCUSD | 2026-12-29 08:46 | down | 0.359 | - | hit: confirmed after 10 bars, MFE 2.8367 ATR, MAE 0.7726 ATR, entry gain 2.6649 ATR, PnL 0.8354 vs -1.8296 ATR |
| scalp | EURUSD | 2026-12-29 08:45 | up | 0.480 | - | no flip within horizon (MFE 1.2717 ATR, MAE 2.4639 ATR) |
| scalp | EURUSD | 2026-12-29 08:45 | down | 0.634 | - | hit: confirmed after 7 bars, MFE 2.4639 ATR, MAE 1.2717 ATR, entry gain 1.5102 ATR, PnL 0.0795 vs -1.4307 ATR |
| scalp | BTCUSD | 2026-12-29 08:45 | up | 0.684 | - | no flip within horizon (MFE 0.1425 ATR, MAE 3.5672 ATR) |
| scalp | BTCUSD | 2026-12-29 08:45 | down | 0.350 | - | hit: confirmed after 11 bars, MFE 3.5672 ATR, MAE 0.1425 ATR, entry gain 3.3953 ATR, PnL 2.3033 vs -1.092 ATR |
| scalp | XAUUSD | 2026-12-29 08:45 | up | 0.408 | - | no flip within horizon (MFE 0.691 ATR, MAE 4.8731 ATR) |
| scalp | XAUUSD | 2026-12-29 08:45 | down | 0.472 | - | hit: confirmed after 6 bars, MFE 4.8731 ATR, MAE 0.691 ATR, entry gain 1.4037 ATR, PnL 3.353 vs 1.9492 ATR |
| scalp | BTCUSD | 2026-12-29 08:44 | up | 0.680 | - | no flip within horizon (MFE 0.5347 ATR, MAE 4.3425 ATR) |
| scalp | BTCUSD | 2026-12-29 08:44 | down | 0.325 | - | hit: confirmed after 12 bars, MFE 4.3425 ATR, MAE 0.5347 ATR, entry gain 4.1698 ATR, PnL 2.7918 vs -1.3781 ATR |
| scalp | XAUUSD | 2026-12-29 08:44 | up | 0.479 | - | no flip within horizon (MFE 0.0291 ATR, MAE 5.6765 ATR) |
| scalp | XAUUSD | 2026-12-29 08:44 | down | 0.506 | - | hit: confirmed after 7 bars, MFE 5.6765 ATR, MAE 0.0291 ATR, entry gain 2.2051 ATR, PnL 4.1336 vs 1.9285 ATR |
| scalp | EURUSD | 2026-12-29 08:44 | up | 0.443 | - | no flip within horizon (MFE 1.668 ATR, MAE 2.0651 ATR) |
| scalp | EURUSD | 2026-12-29 08:44 | down | 0.472 | - | hit: confirmed after 8 bars, MFE 2.0651 ATR, MAE 1.668 ATR, entry gain 1.112 ATR, PnL -0.3971 vs -1.5091 ATR |
| scalp | BTCUSD | 2026-12-29 08:43 | up | 0.699 | - | no flip within horizon (MFE 0.0212 ATR, MAE 4.9143 ATR) |
| scalp | BTCUSD | 2026-12-29 08:43 | down | 0.295 | - | hit: confirmed after 13 bars, MFE 4.9143 ATR, MAE 0.0212 ATR, entry gain 4.7415 ATR, PnL 3.9697 vs -0.7718 ATR |
| scalp | XAUUSD | 2026-12-29 08:43 | up | 0.408 | - | no flip within horizon (MFE 0.6432 ATR, MAE 6.3002 ATR) |
| scalp | XAUUSD | 2026-12-29 08:43 | down | 0.384 | - | hit: confirmed after 8 bars, MFE 6.3002 ATR, MAE 0.6432 ATR, entry gain 2.8139 ATR, PnL 5.9201 vs 3.1062 ATR |
| scalp | EURUSD | 2026-12-29 08:43 | up | 0.341 | - | no flip within horizon (MFE 2.0902 ATR, MAE 1.6882 ATR) |
| scalp | EURUSD | 2026-12-29 08:43 | down | 0.392 | - | hit: confirmed after 9 bars, MFE 1.6882 ATR, MAE 2.0902 ATR, entry gain 0.7235 ATR, PnL -0.402 vs -1.1255 ATR |
| scalp | BTCUSD | 2026-12-29 08:42 | up | 0.700 | - | no flip within horizon (MFE 1.4006 ATR, MAE 3.5619 ATR) |
| scalp | BTCUSD | 2026-12-29 08:42 | down | 0.270 | - | hit: confirmed after 14 bars, MFE 3.5619 ATR, MAE 1.4006 ATR, entry gain 3.3881 ATR, PnL 2.6737 vs -0.7145 ATR |
| scalp | XAUUSD | 2026-12-29 08:42 | up | 0.393 | - | no flip within horizon (MFE 0.3214 ATR, MAE 6.2312 ATR) |
| scalp | XAUUSD | 2026-12-29 08:42 | down | 0.357 | - | hit: confirmed after 9 bars, MFE 6.2312 ATR, MAE 0.3214 ATR, entry gain 3.1339 ATR, PnL 5.9975 vs 2.8636 ATR |
| scalp | EURUSD | 2026-12-29 08:42 | up | 0.403 | - | no flip within horizon (MFE 4.2475 ATR, MAE 0.0 ATR) |
| scalp | EURUSD | 2026-12-29 08:42 | down | 0.561 | - | hit: confirmed after 10 bars, MFE 0.0 ATR, MAE 4.2475 ATR, entry gain -1.3886 ATR, PnL -1.2252 vs 0.1634 ATR |
| scalp | BTCUSD | 2026-12-29 08:41 | up | 0.694 | - | no flip within horizon (MFE 3.004 ATR, MAE 2.0439 ATR) |
| scalp | BTCUSD | 2026-12-29 08:41 | down | 0.209 | - | hit: confirmed after 15 bars, MFE 2.0439 ATR, MAE 3.004 ATR, entry gain 1.8672 ATR, PnL 1.8672 vs -0.0 ATR |
| scalp | XAUUSD | 2026-12-29 08:41 | up | 0.393 | - | no flip within horizon (MFE 0.6273 ATR, MAE 4.5954 ATR) |
| scalp | XAUUSD | 2026-12-29 08:41 | down | 0.309 | - | hit: confirmed after 10 bars, MFE 4.5954 ATR, MAE 0.6273 ATR, entry gain 2.8229 ATR, PnL 4.486 vs 1.6631 ATR |
| scalp | EURUSD | 2026-12-29 08:41 | up | 0.378 | - | no flip within horizon (MFE 3.8244 ATR, MAE 0.7323 ATR) |
| scalp | EURUSD | 2026-12-29 08:41 | down | 0.536 | - | hit: confirmed after 11 bars, MFE 0.7323 ATR, MAE 3.8244 ATR, entry gain -0.9764 ATR, PnL -0.0814 vs 0.8951 ATR |
| scalp | BTCUSD | 2026-12-29 08:40 | up | 0.692 | - | no flip within horizon (MFE 3.5087 ATR, MAE 0.5236 ATR) |
| scalp | BTCUSD | 2026-12-29 08:40 | down | 0.211 | - | no flip within horizon (MFE 0.5236 ATR, MAE 3.5087 ATR) |
| scalp | XAUUSD | 2026-12-29 08:40 | up | 0.379 | - | no flip within horizon (MFE -0.3086 ATR, MAE 5.187 ATR) |
| scalp | XAUUSD | 2026-12-29 08:40 | down | 0.267 | - | hit: confirmed after 11 bars, MFE 5.187 ATR, MAE -0.3086 ATR, entry gain 4.1144 ATR, PnL 5.187 vs 1.0727 ATR |

Prediction rows: 120 pending, 66 resolved. Early-signal rows: 0 (0 resolved).

Full forward-testing takes weeks of completed observations. This is the first observer run, not a verdict.
