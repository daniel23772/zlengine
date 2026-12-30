# Zero Lag ML Engine

A staged trading research system built around the AlgoAlpha **Zero Lag Trend Signals (MTF)** indicator (the Pine Script you provided, MPL 2.0).

It runs on a phone through Docker (for example Tinydock) or on any computer. One web app gives you **monitoring**, **configuration** and **evaluation**. The engine only observes and learns; it never sends orders.

| Stage | Command | What it does |
| --- | --- | --- |
| 1. Zero Lag collector | `collect` | Reproduces the indicator in Python, downloads Gold / BTC / EURUSD candles from Deriv (Biquote fallback), stores candles and every indicator state. |
| 2. Historical learning | `train` | Builds causal features and trains four LightGBM models per configuration: early up, early down, up-trend exhaustion, down-trend exhaustion. |
| 3. Evaluation | `backtest` | Compares Zero Lag alone with ML-assisted signals on the out-of-sample slice, and scores early predictions. |
| 4. Forward testing | `forward` | Live Deriv observer: predicts on each closed bar, stores outcomes when the horizon passes. Sends no signals to any broker. |
| 5. ML-assisted signals | not enabled | Only after forward results meet your own criteria. The higher-timeframe filter and trade lifecycle are already in the backtest for both arms. |
| 6. Extra indicators | plugin point | Add features in `zlengine/features.py`; the learning engine stays the same. |

## Quick start (computer)

```bash
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt          # add -r requirements-lightgbm.txt on x86_64 for LightGBM
python -m zlengine run-all               # collect -> train -> backtest
python -m zlengine forward --duration 3600
python -m zlengine serve --host 0.0.0.0 --port 8000
```

Open `http://localhost:8000`. On first start the database and models are created under `data/`.

Without LightGBM (ARM phones), the engine uses `HistGradientBoostingClassifier` from scikit-learn with the same features, targets, reports and fallbacks. The model report shows the backend in use.

## Quick start (phone with Tinydock / Docker)

`Dockerfile` and `docker-compose.yml` are included. The image is multi-arch; on `arm64` the build skips LightGBM and uses the scikit-learn backend automatically.

A prebuilt image is published by GitHub Actions (`.github/workflows/docker-publish.yml`) to `ghcr.io/daniel23772/zlengine:latest` for `linux/amd64` and `linux/arm64`. In the TinyDock app, use **Create stack** and paste this:

```yaml
services:
  zlengine:
    image: ghcr.io/daniel23772/zlengine:latest
    container_name: zlengine
    restart: unless-stopped
    ports:
      - "8000:8000"
    volumes:
      - zlengine_data:/app/data
    environment:
      - ZLENGINE_DATA_DIR=/app/data
volumes:
  zlengine_data:
```

If the image package is private, add a GitHub registry login in TinyDock (user `daniel23772`, a token with `read:packages`), or make the package public on GitHub.

To build on the phone from source instead, run this in the Docker terminal inside this folder:

```bash
# In the Docker terminal of your phone app, inside this folder:
docker compose up -d --build
# or without compose:
docker build -t zlengine .
docker run -d --name zlengine --restart unless-stopped -p 8000:8000 -v "$PWD/data:/app/data" zlengine
```

Then open `http://127.0.0.1:8000` in the phone browser (same device), or `http://<phone-ip>:8000` from your LAN.

From the app you can run **Collect**, **Train**, **Backtest**, **Run all**, start or stop the **observer**, and edit thresholds, costs and model settings. Configuration is saved in SQLite (`data/zlengine.db`), so it survives restarts.

Notes for phone use:
- The web app has no login. Keep it on your local network or put it behind a tunnel/reverse proxy with auth.
- Everything lives in `data/`: SQLite database, model files (`data/models/*.joblib`). Back up this folder.
- The observer keeps a WebSocket subscription per symbol and timeframe. Phone battery savers may pause it; `restart: unless-stopped` plus the reconnect logic in the runner recovers the stream.

## Commands

```
python -m zlengine collect [--configs scalp,long]
python -m zlengine train [--configs ...]
python -m zlengine backtest [--configs ...]
python -m zlengine run-all
python -m zlengine forward [--duration SECONDS] [--configs ...]   # 0 = until stopped
python -m zlengine resolve          # resolve pending predictions from stored candles
python -m zlengine serve [--host 0.0.0.0] [--port 8000]
python -m zlengine verify --csv tv_export.csv [--length 70] [--mult 1.2]
python -m zlengine status
python tools/make_report.py [reports/first_run.md]   # Markdown report of the latest run
```

On a phone (ARM, scikit-learn backend), probability levels are calibrated differently from LightGBM. Check the threshold sweep in the Evaluate tab before you rely on the default thresholds there. `ZLENGINE_FORCE_SKLEARN=1` lets you test that backend on any computer.

## The Zero Lag port

`zlengine/indicators.py` transcribes the Pine Script literally:

- `lag = floor((length - 1) / 2)` (34 for length 70)
- `zlema = ta.ema(src + (src - src[lag]), length)` with Pine EMA: `alpha = 2/(length+1)`, SMA seed of the first `length` valid values, `na` before that
- `volatility = ta.highest(ta.atr(length), length*3) * mult` with Pine ATR (`ta.rma`, `alpha = 1/length`, SMA seed) and a full-window `highest`
- `trend = 1` on `ta.crossover(close, zlema + volatility)`, `trend = -1` on `ta.crossunder(close, zlema - volatility)`, otherwise unchanged (starts at 0)
- major BUY/SELL = `ta.crossover(trend, 0)` / `ta.crossunder(trend, 0)`
- small arrows = `ta.crossover(close, zlema)` with `trend == 1 and trend[1] == 1` (and the bearish mirror)
- higher-timeframe trend is aligned without lookahead: a higher-timeframe bar counts only after it has closed (`open + htf_tf <= exec_open + exec_tf`)

### Verify against TradingView

TradingView was not reachable from the build environment, so the comparison with your chart is a step you do once:

1. Open `tools/zerolag_tv_check.pine` on tradingview.com. It contains the same calculations, with plain plots named `ZL Basis`, `ZL Upper`, `ZL Lower`, `ZL Trend`, `ZL Bull Flip`, `ZL Bear Flip`.
2. Use the same instrument and the same `Length` / `Band Multiplier` as the engine. Make sure the chart timeframe matches the engine timeframe you check (for example 15m for the intermediate execution timeframe).
3. Chart menu → **Export chart data** → CSV.
4. Run `python -m zlengine verify --csv your_export.csv --length 70 --mult 1.2`.

The tool reports compared rows, mismatches and the largest absolute difference for each indicator value and prints `RESULT: MATCH` or `MISMATCH`. The zone before both bands exist (first 278 bars at length 70) is `na` in TradingView and is skipped.

The unit tests compare the vectorised port with an independent, literal transcription of the Pine code on random data, check the Pine seeding rules, flip logic, warmup length, no-lookahead features and the higher-timeframe alignment.

## Configurations

Starting points, editable in the app or in `DEFAULT_CONFIG` (`zlengine/config.py`):

| Config | Symbols | Execution | Higher timeframe | Horizon | Entry / exhaust threshold |
| --- | --- | --- | --- | --- | --- |
| `scalp` | XAUUSD, BTCUSD | 1m | 15m | 15 bars | 0.60 / 0.65 |
| `intermediate` | XAUUSD, BTCUSD, EURUSD, USDCAD | 15m | 1H | 12 bars | 0.60 / 0.65 |
| `long` | XAUUSD, BTCUSD, EURUSD, USDCAD | 4H | 1D | 8 bars | 0.60 / 0.65 |

Deriv symbols: `frxXAUUSD`, `cryBTCUSD`, `frxEURUSD`, `frxUSDCAD`. Cost per side (price units) defaults: gold 0.30, BTC 40, EURUSD 0.00012. Change them in the app.

`history_years` defaults: `scalp` 1, `intermediate` 3, `long` 5. It limits the candles each pair trains on, and it drives the history import.

## Per-pair settings

General strategy settings stay as the default for every pair. On the Config tab, each included pair has a **Customise** button. When a pair is custom, its own values win over the general settings for the fields you set: execution timeframe, higher timeframe, horizon, history years, Zero Lag length, band multiplier, entry threshold and exhaustion threshold. Fields you do not set follow the general settings, also when you change the general value later.

- **Reset to general** removes the pair override. The pair follows the general settings again.
- A pair with a structural override (execution timeframe, higher timeframe, length, multiplier or horizon) trains and uses its own model artifact `config__SYMBOL`. Run Collect (if timeframes changed) and Train to build it.
- A pair with threshold-only or history-years-only overrides uses the general model. Its own history window still applies to its training rows.
- **History (years)** sets how many years of candles feed the training and the backtest of that pair (0 = all stored). Training uses the last N years of the pair and keeps a warm-up slice before the window so the indicators are exact at its start. Raise it, run **Import history**, then Train.
- Removing a structural override and retraining deletes the stale pair model file.

The Config tab shows the effective values and the model each pair uses. The Evaluate tab marks each pair as custom or general and shows the effective settings.

## Data

- **Deriv** (primary) through the public WebSocket market-data endpoint (`wss://api.derivws.com/trading/v1/options/ws/public`), with the legacy endpoint as a second option. No API token is needed. Requests are paced, and rate-limit replies (`RateLimit`) are retried with backoff. Closed candles only; the forming candle is never stored.
- **Dukascopy** (bulk history) through the public candle API (`https://jetta.dukascopy.com/v1/candles`). Years of 1m candles for XAUUSD, BTCUSD and EURUSD, plus 1H and 1D candles. Run **Import history** on the Evaluate tab, or `python -m zlengine import-history`. It reads the History (years) value of every pair, imports each needed (symbol, timeframe) with the longest years, and stores bars with source `dukascopy`. It never overwrites Deriv or Biquote bars. The import is resumable: each day of 1m, month of 1H and year of 1D is marked in `history_fetch` after it is stored, so a rerun continues where it stopped. The API serves only completed months and years for the 1H and 1D endpoints, so the current month and year stay with Deriv and Biquote (they cover recent bars). 1m history is a long download: one request per day per symbol, three at a time by default (`history.workers`, `history.timeout`, `history.retries` in the config).
- **Biquote** (fallback) through `https://biquote.io/api/{symbol}/ohlc`. Its windows are short (300 bars on 1m, about 190 on 15m–1H, 180 on 4H, 500 on 1D), so it fills recent gaps and adds older daily history. Biquote bars never overwrite Deriv bars.
- Collection is resumable: pages already in the database are not fetched again.

Observed history depth on the public Deriv endpoint (December 2026):

| Timeframe | Depth per symbol |
| --- | --- |
| 1m | about 1.3 days (EURUSD) to 4 days (BTCUSD) |
| 15m | up to about 250 days |
| 1H | up to about 220 days |
| 4H | about 330 days |
| 1D | 365 days, plus older daily bars from Biquote |

This is why the first `scalp` run has only about 11k labeled bars across three symbols. The 1m history grows only through the forward observer and repeated collection. For a longer scalp history, raise `collection.max_pages["60"]` and rerun `collect` later, or switch the scalp execution timeframe to 5m.

## Learning targets

Features (33, all computed up to the bar close): Zero Lag trend, higher-timeframe trend and agreement, distance to basis and bands in ATR, basis slopes, ATR ratio, bar range, returns over 1–20 bars in ATR units, close position in the 20-bar range, volatility ratio, trend age, bars since flips and entry arrows, higher-timeframe context, time of day, symbol.

Labels per execution bar (horizon H bars after the bar close):

| Target | Trained on rows where | Event predicted |
| --- | --- | --- |
| `up_early` | trend is not +1 | major BUY (flip to +1) within H bars |
| `down_early` | trend is not -1 | major SELL (flip to -1) within H bars |
| `up_exhaust` | trend is +1 | bearish flip (up-trend exhaustion) within H bars |
| `down_exhaust` | trend is -1 | bullish flip (down-trend exhaustion) within H bars |

Split: chronological 70% train / 15% validation (early stopping) / 15% test. The holdout models are used for the backtest; the final models are refitted on all labeled bars and used by the forward observer. No random shuffling.

## What counts as a successful early prediction

`zlengine/evaluation.py` scores every early signal on the out-of-sample window:

- **Hit rate** – Zero Lag confirmed the flip within the horizon.
- **Lead** – bars from the ML signal to the Zero Lag confirmation bar (how early it was).
- **MFE / MAE (ATR)** – favourable and adverse movement in the direction of the call over the horizon.
- **MAE before peak** – the worst adverse move before the best favourable move.
- **Adverse first** – 1 ATR moved against the trade before 1 ATR moved for it.
- **Heat before confirmation** – adverse move from the early entry until Zero Lag confirms.
- **Better entry / entry gain** – how often (and by how many ATR) the early entry price beat the Zero Lag confirmation price.
- **PnL ML vs Zero Lag** – both entries marked to the same exit (next opposite Zero Lag flip).
- **HTF-filtered** – the same metrics for signals where the higher-timeframe trend agrees.

A threshold sweep from 0.40 to 0.90 is stored with every backtest, so you can pick thresholds from data instead of guessing.

## Backtest rules

Both arms use the same lifecycle (`zlengine/backtest.py`):

- One position per symbol; entries and exits at bar close; fixed initial stop at entry close minus/plus the Zero Lag band width (`volatility`); cost applied per side on entry and exit.
- Entry filter: higher-timeframe trend must agree (bullish for longs, bearish for shorts).
- **Zero Lag arm**: enter on a major flip or a small continuation arrow in the trade direction; exit on the opposite major flip or the stop.
- **ML arm**: the same entries, plus early entries when the direction is not yet confirmed and `up_early` / `down_early` reaches the entry threshold with the higher-timeframe filter agreeing; exits add an exhaustion exit when `up_exhaust` / `down_exhaust` reaches the exhaust threshold.
- Results are in R (PnL divided by the initial stop distance). The equity curve, metrics and trade lists are saved per symbol and shown in the app.
- The out-of-sample window is everything after the validation boundary (`val_end`).

## Forward observer

`python -m zlengine forward` (or the **Start observer** button):

- Subscribes to execution-timeframe and higher-timeframe candles for every configured symbol.
- Evaluates the latest closed bar at start-up, then each new closed bar. Bar close is detected from the candle `open_time`; the last values seen for the bar become its close.
- Stores probabilities for both early directions (plus the higher-timeframe trend, Zero Lag trend and price) in the `predictions` table. A row is flagged `signal=1` when the early probability passes the threshold and the higher-timeframe filter agrees. Exhaustion warnings are written to the log.
- Resolves predictions once the horizon has passed: confirmation, lead bars, MFE/MAE, adverse-first, entry improvement and PnL against Zero Lag, the same fields as the backtest report.
- Reconnects and resubscribes automatically if the stream drops.
- Sends no orders.

## Signal alerts

When the observer finds a signal (an early call that passes the entry threshold with the higher-timeframe filter, or an exhaustion warning), the app tells you in four ways:

- An amber **banner** on every tab with the alert type, pair, probability and price. Press Dismiss to hide it and stop the repeat.
- A **beep**, a **vibration** and a **browser notification**. Press **Enable sound + notifications** once on the Monitor tab and allow notifications. The beep, vibration, notification and banner **repeat until you press Dismiss**. Set **Repeat alert every (minutes)** on the Config tab under **Signal alerts**. Default 5 minutes; 0 turns the repeat off. Press Enable again after a page reload so the sound works. Vibration needs a browser that supports it (for example Chrome on Android). iPhone browsers do not support page vibration; use the phone push there.
- Phone browsers pause page timers in the background. For alerts while the page is closed or the phone is locked, use the phone push below.
- A **Signal alerts** list on the Monitor tab with the last alerts. The observer log also prints an `[alert]` line and `EARLY_UP` / `EARLY_DOWN`.
- An optional **phone push**. On the Config tab, set **Phone push URL**, for example `https://ntfy.sh/your-private-topic`. Install the free ntfy app on the phone and subscribe to the same topic. The engine sends a plain text POST (with ntfy `Title` and `Priority` headers) when a signal fires, so the alert reaches the phone even when the web page is closed. Press **Send test alert** to check it.

Alerts are saved in the database (`runtime_state` key `alerts`, last 50). Alerts are observations only, not orders.

## Pydroid 3 (Android, no Docker)

Pydroid 3 runs Python on the phone. Use the scikit-learn backend (the engine picks it automatically when LightGBM is missing).

1. Install Pydroid 3 from Google Play and open it once. Keep at least 1 GB of free storage.
2. Copy the project folder (with `zlengine/`, `run_pydroid.py`) to the phone, for example `/storage/emulated/0/Documents/zlengine`.
3. In Pydroid: menu → **Pip** → **Install** → tick **Use prebuilt libraries repository** → install `numpy`, `pandas`, `scikit-learn`, `joblib`. Then install `websockets`, `uvicorn`, `fastapi`. If `fastapi` fails on `pydantic-core`, install the pure-Python fallback instead: `pip install "pydantic<2" "fastapi==0.99.1"`.
4. Open `run_pydroid.py` in the Pydroid editor and press **Run**. It starts the web app on `http://127.0.0.1:8000` and stores data in `data/` next to the file.
5. Open `http://127.0.0.1:8000` in the phone browser. Use Evaluate → Run all, then Monitor → Start observer.
6. Keep Pydroid open and the screen on while the observer runs. Allow notifications and disable battery optimisation for Pydroid if Android stops it.

You can also use Pydroid's **Terminal**: `cd /storage/emulated/0/Documents/zlengine`, then `python -m zlengine status`, `python -m zlengine run-all`, `python -m zlengine serve --host 127.0.0.1 --port 8000`.

## Web app

One page, phone-first, no external assets:

- **Monitor**: data counts, model status, prediction and signal counts, observer controls and log, latest bar readings per config/symbol, recent predictions with outcomes.
- **Evaluate**: pipeline buttons, model metrics per target, Zero Lag vs ML table per symbol, equity curves, early-prediction quality and threshold sweep, price/bands/trend chart with probability panel.
- **Config**: symbols per strategy, thresholds, horizon, Zero Lag length and multiplier, symbol costs, model settings, and **per-pair settings**. Save writes to SQLite and applies to the next train/backtest and the running observer. A **Learn more** button at the bottom of this tab opens the guide page at `/guide`: it explains the app, every field and table, how to test the data (backtest, live observer, TradingView verify, unit tests), the data limits and the command list. The guide has jump links at the top and a Back button to the app.

API endpoints: `/api/status`, `/api/config` (GET/PUT), `/api/jobs` (GET), `/api/jobs/{collect|train|backtest|run-all|forward|resolve}` (POST), `/api/forward/stop`, `/api/evaluation`, `/api/predictions`, `/api/trades`, `/api/chart`.

## Project layout

```
zlengine/
  indicators.py   Zero Lag port, HTF alignment
  derivatives.py  Deriv WebSocket client, Biquote fallback
  storage.py      SQLite schema and helpers
  features.py     features and labels
  model.py        training, prediction, artifact saving
  evaluation.py   early-prediction scoring
  backtest.py     Zero Lag vs ML simulation
  pipeline.py     collect -> train -> backtest
  forward.py      live observer and outcome resolver
  verify.py       TradingView CSV comparison
  api.py          FastAPI backend
  static/index.html  dashboard
  static/guide.html  Learn more guide page
  static/app.css     shared styles
tools/zerolag_tv_check.pine   Pine copy with exportable plots
tests/test_zerolag.py         unit tests
```

## Status and limits

- `reports/first_run.md` holds the numbers of the first full run (models, out-of-sample backtest, early-prediction quality, first forward observations).

- The engine reproduces the Pine logic and matches an independent transcription on synthetic data. The match with your TradingView chart still needs the one-time `verify` step above.
- Forward testing has just started. The user-facing readiness rule is the same as in your plan: enough completed observations and agreement between forward results and the out-of-sample backtest, not a fixed number of weeks.
- The public Deriv endpoint limits history depth and rate (see the table above). Biquote has a small rolling window.
- Early predictions on the first run are weak in places (see the evaluation tab). The threshold sweep and the per-direction metrics show where.
- The app has no authentication.
