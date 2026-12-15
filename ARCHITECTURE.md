# SOL-MTF Automated Trading Bot — System Architecture & AI Handoff Spec (v6.0 — 4h Regime Switcher, Zero-Lookahead WF & Stage 2 Execution)

## 1. Project Overview & Operational State
- **Purpose:** 24/7 automated signal scanner, 150-day 6-window walk-forward backtester, paper & authenticated BingX Perpetual Futures execution engine, 2-axis mutually exclusive post-trade autopsy analyzer, 4h regime classifier (`TREND` vs. `CHOP`), 3-layer macro/volatility-shock/Gemini AI defense system, and interactive Telegram control plane for **SOL-USDT Perpetual Futures**, engineered for 1:1 parity with the custom **SOL-MTF** TradingView Pine Script strategy.
- **Current Operational State:** **SOL-MTF v6.0 Stage 2** validated on zero-lookahead 150-day 6-window walk-forward (`half_size` regime with `adx_chop=15.0`, `er_chop=0.18`, `chop_risk_mult=0.75`, `sizing_mode="percent"`, `risk_pct=5.0`, `maker_tp=true`), running on the Oracle Cloud VM (`sol-bot.service`) in **Hedge Mode** with live commission/income reconciliation into `trades.csv`.
- **Repository:** `A-rj-u-n/sol-usd`
  - **Local Windows Path:** `C:\Users\arjun\OneDrive\Documents\Sol_USD_Bot\sol-usd`
  - **Oracle Cloud VM Path:** `~/sol-usd` (`ubuntu@sol-bot`, static outbound IPv4 `129.225.106.14`)
- **Active Capital & Sizing Profile:** `$50.0` tracked `initial_capital` / `equity` in `bot_state.json`, scaled to **`$30.0` margin × `10x` leverage (`$300` notional)** with **`$3.0` `risk_usd` cap** (`~$3` risk / `~$6` target at `2.0R` on full-size trend trades; `~$1.50` / `~$3.00` on half-size `RB`/`SW`/event trades). `max_daily_loss_pct` is calibrated to **`15.0%` (`$7.50`)** so 1 full stop-loss does not prematurely lock the day. *(Pre-live USDT note: reduce `risk_usd` to `2%–3%` of real equity to cut worst chop-window DD from `~28%` down to `~10%–14%`.)*

---

## 2. Infrastructure, Runtime Loop & Repo Hygiene
- **Host:** Oracle Cloud Always-Free Ubuntu VM managed by `systemd` (`sol-bot.service`), running `/home/ubuntu/sol-usd/.venv/bin/python /home/ubuntu/sol-usd/main.py`.
- **Secrets (`.env`):** `TELEGRAM_TOKEN`, `TELEGRAM_CHAT_ID`, `GEMINI_API_KEY`, `BINGX_API_KEY`, and `BINGX_SECRET_KEY` (optional mode-specific overrides `BINGX_VST_API_KEY`/`BINGX_VST_SECRET_KEY` and `BINGX_LIVE_API_KEY`/`BINGX_LIVE_SECRET_KEY` are supported by `execution.py`). Loaded by `systemd` (`EnvironmentFile=/home/ubuntu/sol-usd/.env`) **and** explicitly by `ai_analyst.load_dotenv()` at startup of `main.py`, `telegram_bot.py`, and `execution.py`.
- **Continuous Scheduler (`main.py`):**
  1. **Every 3 seconds:** Polls Telegram `getUpdates` for commands/callbacks and prunes expired (>30m) pending AI trade proposals into `shadow_signals.csv` (preserving entry market context `ctx`).
  2. **Every 30 seconds:**
     - Runs `tracker.reconcile_exchange_trades()` across configured symbols so any SL/TP hit or manual close on BingX syncs into `trades.csv`, updates `equity`/`consecutive_losses`, and dispatches close alerts (with `Eff%`, `Giveback`, `Setup`, and `Exit` verdicts) + post-mortem charts within 30s.
     - Runs `check_live_proximity()` when positions are `OPEN`, alerting once per trade if live perp price comes within `proximity_alert_pct` (`0.2%`) of `SL` or `TP`.
  3. **Every 15m close + 3 seconds (`next_scan = (floor(now / 900) + 1) * 900 + 3`):** Runs `run_once()` to reconcile exchange positions, grade paper trades/MFE/MAE/4h 2-axis autopsies, enforce `max_bars` time stops on BingX positions (stamped accurately as `TIME_STOP` via `status_override`), evaluate macro/shock/AI layers, and scan/execute new signals.
  4. **00:00 UTC Rollover:** Sends automated Daily Heartbeat summary to Telegram and resets daily trade/loss counters.
- **Git & Runtime File Hygiene:**
  - GitHub Actions workflow is **disabled**; deployment workflow is local edit → `py_compile` → `git push` → VM `git pull && sudo systemctl restart sol-bot` (run PowerShell commands on separate lines locally).
  - Runtime & backtest artifacts excluded via `.gitignore`: `.env`, `trades.csv`, `shadow_signals.csv`, `macro_cache.json`, `bt_cache/`, `sweep_results.csv`, `wf_*.csv`, `*_results.csv`. On the VM, `bot_state.json` and `config.json` are marked with `git update-index --skip-worktree` so Telegram `/set` and `/live` edits never block `git pull`.

---

## 3. Codebase Module Map (13 Core Files + CI Gate)

| File | Responsibility |
| :--- | :--- |
| `config.json` | Single source of truth for `symbols`, `timeframes`, `risk` (sizing/multi-trade/anti-tilt), `strategy` (9 triggers & filters), `shock_and_ai`, `notifications`, `execution` (`enabled`, `mode`, `test_only`), and `api` settings. |
| `bingx_api.py` | Public BingX Perpetual Swap REST client: `fetch_klines` (TradingView-verified closed candles), `fetch_live_ticker` (`/openApi/swap/v2/quote/ticker` + `/openApi/swap/v2/quote/premiumIndex`), and `fetch_klines_paginated` (`/openApi/swap/v3/quote/klines` with `endTime` pagination up to ~9,600 bars, retry/backoff, `code == 0` check, `1.1s` spacing, and incomplete-bar stripping). |
| `execution.py` | Authenticated BingX Perpetual Swap REST execution client (`open-api-vst.bingx.com` for `vst`, `open-api.bingx.com` for `live`): raw-query HMAC-SHA256 signing, contract precision caching, Isolated margin & per-side Hedge Mode leverage enforcement, Hedge Mode `MARKET` + `MARK_PRICE` SL/TP bracket orders, v3 balance normalization, position/order/history queries, single-side close, and `/panic` emergency flatten. |
| `ai_analyst.py` | Zero-dependency `.env` loader (`load_dotenv`), public RSS headline aggregator (CoinDesk, Cointelegraph, Google News RSS), automated ForexFactory weekly High-Impact USD macro calendar (`ff_calendar_thisweek.json`) with 6-hour disk cache (`macro_cache.json`), Pre-Event Shield evaluator (`check_macro_defense`), and Gemini REST client (`gemini-3.5-flash-lite` in strict JSON mode). |
| `indicators.py` | TradingView-matched indicators (`EMA`, `RMA`, `RSI`, `ATR`, `Choppiness`, `DMI/ADX`, `Supertrend`, `LinReg`, `PercentRank`, Pine-exact `pivot_levels`, `Anchored VWAP`), HTF alignment, volatility shock tripwire metrics, anti-tilt sizing, and live `evaluate_bar()` across all 9 triggers. |
| `tracker.py` | `BASE_DIR`-anchored CSV ledger for `trades.csv` and `shadow_signals.csv` (**48 columns**), entry market regime snapshot (`ctx`), `open_trade_with_execution`, `reconcile_exchange_trades` (with newest-first `positionHistory` sorting and `status_override` for `TIME_STOP`), incremental bar grader (`last_graded_ts` + immutable `init_sl`), MFE/MAE + exit efficiency (`exit_eff_pct`, `giveback_r`), bounded 16-bar (4-hour) post-exit counterfactual engine for **all exit types** (`TP`, `SL`, `BE`, `TIME_STOP`, `MANUAL_*`, `PANIC_CLOSE`), mutually exclusive **2-axis verdicts (`setup_verdict` + `exit_verdict`)**, mode-filtered `compute_stats`, segmented `compute_autopsy_report` (`all`/`vst`/`paper`/`manual`/`<STRAT>`), and mode-filtered `compute_session_heatmap`. |
| `charting.py` | Headless `matplotlib` (`Agg`) renderer (`render_chart_png`) plotting 90 bars of 15m candles, EMAs (21/50/200), all concurrent open trades, unclipped right-axis live price badge (`bbox_inches="tight"`), and Post-Mortem Exit Charts pinning the exit dot onto the exact exit candle timestamp. |
| `backtester.py` | Full v5.3-parity simulator (`run_backtest`) across all 9 triggers, exact `linreg_slope`, multi-trade stacking/pyramiding, anti-tilt, shock pauses, Max Drawdown (`$` & `%`), Expectancy (`R`), 4-hour post-exit autopsy tags, accurate blocker breakdown, and a 30-day CLI benchmark harness. |
| `sweep.py` | Offline multi-config backtester & rolling/anchored Walk-Forward Analysis CLI (`--mode presets | grid | compare | wf`): disk candle cache (`bt_cache/`), `--symbol` multi-pair portability testing, `--override key=val` frozen testing, single-split IS/OOS ranking with `--min-oos-trades` anti-PF99 guard, multi-window rolling/anchored WF (`--wf-windows`, `--wf-ratio`, `--wf-type`) with stitched OOS PF, Composite WFE, % profitable windows, and CSV export. *(Local research tool; not imported by `sol-bot.service`.)* |
| `telegram_bot.py` | Telegram Bot API client (`sendMessage` with line-safe 3,900-char HTML chunking, `sendPhoto`, truncation-safe `editMessageText`, `deleteMessages`), full `html.escape()` protection, IST clock, **19 registered slash commands**, **59 `/set` keys** (added `rev_lookback`), tabbed `/config` UI, `/clear`, mode-filtered `/perf`, `/strategies`, `/hours`, and 2-axis `/autopsy` with one-tap mode (`All`/`VST`/`Paper`), `Manual`, and per-strategy (`PB`/`BO`/`ST`/`MC`/`RB`/`SW`) filter buttons. |
| `main.py` | `BASE_DIR`-anchored orchestration loop (`--once` or daemon): loads `.env` before imports, handles UTC rollover/heartbeats, 30s BingX reconciliation + live proximity alerts, shared `_handle_closed_trades` processor, passes entry `ctx` into `open_trade_with_execution` and `log_shadow_signal`, handles exchange `TIME_STOP` with `0.5s` settle + `status_override`, runs 3-layer Macro/Shock/AI defense, Hedge-Mode-aware `_can_stack_trade`, and dispatches alerts/charts. |
| `regime.py` | Closed-bar `4h` market regime classifier (`TREND` vs. `CHOP`) using `ADX(14)` and Kaufman Efficiency Ratio (`ER(12)`), hysteresis, and `min_dwell_bars` without look-ahead. |
| `market_specs.py` | Exchange contract spec loader (`price_prec`, `qty_prec`, `mintick`, `min_qty`, `min_usdt`), live commission rate lookup (`/openApi/swap/v2/user/commissionRate`), and trade-window realized fee/funding lookup (`/openApi/swap/v2/user/income`). |
| `test_suite.py` & `check.ps1` | Automated verification suite (`pytest` zero-lookahead & Stage 2 unit tests) and PowerShell gate (`check.ps1` running `ruff`, `pytest`, and `git status`). |

---

## 4. BingX Execution & State Reconciliation Architecture (`execution.py` + `tracker.py`)

### 4.1 Account & Protocol Configuration
- **Position Mode:** **Hedge Mode** (`positionSide`: `"LONG"` or `"SHORT"`, paired with `side`: `"BUY"` to open `LONG` / close `SHORT`, and `"SELL"` to open `SHORT` / close `LONG`).
- **Same-Side Stacking Lock:** When `config["execution"]["enabled"]` is `true`, same-side pyramiding is blocked so BingX never merges two separate `trades.csv` rows into one exchange position.
- **Contract Precision (`SOL-USDT`):** Cached from `GET /openApi/swap/v2/quote/contracts` (`price_prec = 3`, `qty_prec = 2`, `min_qty = 0.04`). Quantities are floored (`_round_floor`).
- **Margin & Leverage Sync:** Enforces `ISOLATED` margin and per-side Hedge Mode `leverage` before every order.

### 4.2 Endpoints & Authentication Rules
- **Domains:** `https://open-api-vst.bingx.com` (`vst`) and `https://open-api.bingx.com` (`live`).
- **Signature Invariant:** Parameters sorted alphabetically with `recvWindow = 5000` and millisecond `timestamp`. HMAC-SHA256 signs the **raw, unencoded** `key=value&...` string, while HTTP transmits `urlencode(sorted_items)`.
- **Maker vs. Taker TP (`place_bracket_order`):** Uses `TAKE_PROFIT` limit TP when `risk.maker_tp` is `true` (`0.02%` maker fee target) and `TAKE_PROFIT_MARKET` when `false` (`0.05%` taker fee), keeping `STOP_MARKET` on `stopLoss`.
- **Endpoints Used:** `GET /openApi/swap/v3/user/balance`, `GET /openApi/swap/v2/user/positions`, `POST /openApi/swap/v2/trade/order` (and `/order/test`), `GET /openApi/swap/v2/trade/order`, `GET /openApi/swap/v2/trade/openOrders`, `DELETE /openApi/swap/v2/trade/order`, `GET /openApi/swap/v2/trade/allOrders`, `GET /openApi/swap/v2/trade/positionHistory`, `GET /openApi/swap/v2/user/commissionRate`, `GET /openApi/swap/v2/user/income`, `DELETE /openApi/swap/v2/trade/allOpenOrders`, `POST /openApi/swap/v2/trade/closeAllPositions`.

### 4.3 3-Stage Sync Lifecycle (BingX as Source of Truth)
1. **Entry (`open_trade_with_execution`):** Places bracket order on BingX, queries `get_order` after `0.4s` if `avgPrice` is empty, records actual `entry`, `qty`, `sl`, `tp2`, `risk_usd`, and entry regime snapshot (`ctx`) to `trades.csv`.
2. **While Open (`_grade_file`):** Updates `bars_held`, `mfe_r`, and `mae_r` on exchange trades while skipping simulated SL/TP fills. Emits `TIME_STOP_REQ` at `max_bars`, which closes the side on BingX, waits `0.5s`, and reconciles with `status_override={signal_id: "TIME_STOP"}`.
3. **On Exit (`reconcile_exchange_trades` every 30s + every 15m bar):** Detects closed side (`positionAmt == 0` after 5s grace window), cancels leftover side orders, classifies via `status_override` or `allOrders` (`SL_HIT`, `TP_HIT`, `TIME_STOP`, or `MANUAL_EXCHANGE`), pulls exact `avgClosePrice` and `realisedProfit` from newest-first sorted `positionHistory`, applies initial 2-axis verdicts, updates `bot_state.json`, sends close alert + exit chart, and tracks 16 post-exit bars (4h) to finalize verdicts.

---

## 5. Strategy Specification (SOL-MTF v5.3 — Locked Baseline)

### 5.1 Timeframes & Data Limits
- **Live Scan:** `15m` (`1000` bars), `1h` (`300` bars), `4h` (`300` bars), optional `BTC-USDT 1h` (`300` bars).
- **30-Day Telegram Diff Cache (5-min TTL):** `15m` (`3000` bars), `1h` (`800` bars), `4h` (`250` bars), `BTC 1h` (`800` bars).
- **Offline `sweep.py` Disk Cache (`bt_cache/`):** Paginates BingX v3 klines up to ~9,600 bars (~100 days on `15m`).

### 5.2 All 9 Entry Triggers (6 Enabled — Locked)
- **Enabled (`["PB", "BO", "ST", "MC", "RB", "SW"]`):**
  1. **`PB` (EMA Pullback):** Crosses back over `EMA(21)` in full `21/50/200` EMA stack with directional candle.
  2. **`BO` (50-Bar Breakout):** Closes beyond prior 50-bar high/low with `vol > 1.3 × volMA(20)` and body `> 0.4 × ATR(14)`.
  3. **`ST` (Supertrend Flip):** `Supertrend(3.0, 10)` flips direction.
  4. **`MC` (MACD Zero-Side Cross):** `MACD(12, 26, 9)` crosses up below `0` (above `EMA200`) or down above `0` (below `EMA200`).
  5. **`RB` (Reversal / Change of Character):** Swept 50-bar extreme within `rev_lookback` (`20`), breaks confirmed `pivot_high/low(5, 5)`, closes past `EMA21`, `vol > volMA(20)`, within `6 × ATR` of 30-bar extreme. Bypasses `min_score`/MTF; half size (`0.5x`).
  6. **`SW` (Stop-Hunt / Liquidity Sweep):** Single bar wicks beyond prior 20-bar extreme with wick `>= 1.5 × ATR(14)` and `vol >= 2.5 × volMA(20)`, closes back inside range. Exempt from `atr_rank_hi`; wick stop (`min 1.0 × ATR`); `max_stop_pct × 1.25` cap; half size (`0.5x`).
- **Disabled by Default:** `RV` (Bollinger Mean Reversion), `SQ` (TTM Squeeze Release), `AV` (Anchored VWAP Bounce).

### 5.3 Trigger Memory, Confluence Score, Filters & Risk (Locked)
- **Trigger Memory:** `mem_bars = 2`, `max_chase_atr = 1.0` on trend triggers.
- **9-Point Score & MTF:** `min_score = 6`, `mtf_mode = "Strict"` (1h & 4h aligned), `btc_mode = "Off"`, `atr_rank` in `5.0..95.0` (except `SW`), `chop_max = 0.0` (off).
- **Stops & Exits:** `stop_mode = "Swing"` (10-bar swing `+/- 0.2 × ATR`, clamped `1.0..3.0 × ATR`), `max_stop_pct = 2.0%` (`2.5%` for `SW`/AI events), `exit_mode = "Fixed R:R"`, `rr_fixed = 2.0`, `be_at_r = 0.0`, `max_bars = 96` (24h).
- **Sizing, 4h Regime & Anti-Tilt:** Supports `sizing_mode = "percent"` (`eff_risk_usd = equity * risk_pct / 100`, `eff_margin_usd = equity * margin_pct / 100`) alongside `"fixed"`, plus `4h` `regime` (`chop_mode = "half_size"`, `adx_chop = 15.0`, `er_chop = 0.18`, `chop_risk_mult = 0.75`):
  $$\text{qty} = \min\left(\frac{\text{eff\_risk\_usd}}{\text{stop\_dist}},\; \frac{\text{eff\_margin\_usd} \times \text{leverage}}{\text{entry\_price}}\right) \times (\text{rev\_size\_mult if RB/SW else } 1.0) \times \text{tilt\_mult} \times \text{regime\_risk\_mult}$$
  `anti_tilt = true` halves size (`0.5x`) after `2` consecutive losses; resets on next win.
- **Concurrency & Cooldowns:** `max_open_trades = 2` (Hedge Mode allows 1 `LONG` + 1 `SHORT` via `allow_opp_rb = true`; same-side pyramiding blocked in execution mode). Max `5` trades/day, `3` losses/day, `15.0%` daily loss lock, `40%` max cost ratio (`0.05%` fee/side + `3` ticks slip). Cooldowns: `cd_win = 2`, `cd_loss = 5`, `cd_loss_opp = 2`.

---

## 6. 3-Layer Macro, Volatility Shock & Gemini AI Defense
1. **Layer 1 — Pre-Event Macro Shield:** Syncs weekly USD High-Impact events (`ff_calendar_thisweek.json`, 6h cache `macro_cache.json`) + manual `/macro add`. Warns at T-30m, locks regular entries from T-15m to T+15m (logged to `shadow_signals.csv`), leaves open BingX positions untouched, and auto-unlocks.
2. **Layer 2 — Unscheduled Volatility Shock Tripwire:** Fires on any closed 15m candle where `range >= 3.0 × ATR` or `volume >= 3.0 × volMA` (`last_shock_bar_ts` deduped), pausing regular trend entries for `shock_pause_bars = 2`.
3. **Layer 3 — Bounded Gemini AI Analyst (`gemini-3.5-flash-lite`):** Classifies shock candles into `NC_LONG`/`NC_SHORT` (`1.5R`, half size), `SW_LONG`/`SW_SHORT` (`2.0R`, half size, `wick_ratio >= 0.55`), or `STAND_DOWN`. Dispatches one-tap `✅ Take Trade / ❌ Skip (Shadow)` buttons (30-min TTL) or auto-executes when `ai_auto_paper = true`.

---

## 7. 2-Axis Mutually Exclusive Post-Trade Autopsy (`tracker.py`)
- **CSV Schema (`trades.csv` & `shadow_signals.csv`, 48 columns):**
  - **Core & Execution (35):** `signal_id`, `timestamp_utc`, `symbol`, `side`, `trigger`, `score`, `entry`, `init_sl`, `sl`, `tp1`, `tp2`, `sl_pct`, `tp_pct`, `qty`, `risk_usd`, `exit_mode`, `tp1_hit`, `be_done`, `last_graded_ts`, `status`, `exit_price`, `exit_time_utc`, `pnl_usd`, `r_multiple`, `bars_held`, `mfe_r`, `mae_r`, `post_bars_tracked`, `post_tp_max_r`, `wick_out_to_tp`, `sl_overshoot_atr`, `autopsy_tag`, `atr_at_entry`, `exec_mode`, `order_id`.
  - **Entry Market Context (5):** `entry_adx15`, `entry_rsi15`, `entry_chop15`, `entry_atr_rank`, `entry_htf`.
  - **Post-Exit & Efficiency Telemetry (6):** `exit_eff_pct`, `giveback_r`, `post_mfe_r`, `post_mae_r`, `post_first_hit`, `hold_delta_r`.
  - **Mutually Exclusive 2-Axis Verdicts (2):** `setup_verdict`, `exit_verdict`.
- **Axis 1 — `setup_verdict` (Strategy Call Quality Only, judged strictly against `entry`, `init_sl`, `tp2` across open + 4h post-exit path):**
  `SETUP_CLEAN_WIN` (`mae < 0.5R`), `SETUP_SWEATY_WIN` (`mae >= 0.5R`), `SETUP_EARLY_ENTRY` (SL hit then TP within 4h), `SETUP_LATE_ENTRY` (`mfe >= 1.0R` then SL), `SETUP_WRONG_CALL` (`mfe < 0.5R` straight to SL), `SETUP_STALLED`, `PENDING_4H`.
- **Axis 2 — `exit_verdict` (Bot vs. Manual Exit Execution Quality):**
  - **Manual / Panic:** `MANUAL_RIGHT` (`delta_r >= +0.25R`), `MANUAL_EARLY` (`delta_r <= -0.35R` on a profit), `MANUAL_LATE` (`mfe >= 1.0R` with `giveback >= 0.70R` or `eff < 40%`), `MANUAL_WRONG` (closed at loss with `HIT_TP` or `delta_r <= -0.35R`), `MANUAL_NEUTRAL`.
  - **Bot Automated:** `BOT_TP_CLEAN` / `BOT_TP_EARLY` (`post_tp_max >= 1.0R`), `BOT_SL_GOOD` / `BOT_SL_TIGHT` / `BOT_SL_NO_TRAIL` (`mfe >= 1.2R`), `BOT_BE_GOOD` / `BOT_BE_EARLY` / `BOT_BE_NEUTRAL`, `BOT_TIME_GOOD` / `BOT_TIME_EARLY` / `BOT_TIME_NEUTRAL`.
- **Backward Compatibility:** Existing 35-column CSV rows migrate automatically on write; recent closed rows inside the 1,000-bar window backfill 2-axis verdicts automatically on the next 15m scan.

---

## 8. Telegram Commands & UI Reference (`telegram_bot.py`)
- **19 Registered Slash Commands:** `/status`, `/balance`, `/live`, `/panic`, `/config`, `/chart`, `/perf [all|vst|paper|live]`, `/strategies [all|vst|paper|live]`, `/autopsy [all|vst|paper|manual|<STRAT>]`, `/hours [all|vst|paper|live]`, `/news`, `/last`, `/blocked`, `/macro` (`add`/`refresh`/`clear`), `/close_paper`, `/clear`, `/pause`, `/resume`, `/help` (59 `/set` keys).
- **Segmented Analytics UI:** `/perf` and `/strategies` provide one-tap `All / VST / Paper` filters; `/autopsy` provides one-tap `All / VST / Paper / Manual` + `Summary / PB / BO / ST / MC / RB / SW` drill-downs showing Setup Verdicts, Exit Verdicts, Bot vs. Manual R split, Excursion Profile, and Wins vs. Wrong-Call entry regime averages (`Chop`/`ADX`/`Score`).

---

## 9. Hardening Audit Log (Invariants #1–#19)
*Keep these invariants intact in any future edits:*
1. **Pine Pivot Parity (`indicators.py`):** Strict `>=` left / `>` right (mirrored for lows) matching TradingView `ta.pivothigh/low(5, 5)`.
2. **`SW` Regime & Stop Alignment (`indicators.py`, `backtester.py`, `main.py`):** `SW` bypasses `atr_rank_hi` and uses `max_stop_pct * 1.25` (bounded by `liq_safety`).
3. **AI Shock Authority & Deduplication (`main.py`):** `last_shock_bar_ts` prevents duplicate Gemini calls; `ai_fired_bar` prevents duplicate `SW` alerts; `shock_allow_sw` gates regular `SW` during shock pause.
4. **Incremental Grading & Immutable `init_sl` (`tracker.py`):** `last_graded_ts` prevents retroactive BE/trail replay; `init_sl` keeps `risk_dist` immutable.
5. **Bounded Autopsy Window & Deduplicated Logging (`tracker.py`):** `signal_id` deduplication; post-exit tracking bounded strictly to `exit_ts + 16 bars`.
6. **Clean Shadow Accounting (`main.py`, `telegram_bot.py`):** Expired/skipped AI proposals log to `shadow_signals.csv` with preserved `ctx`.
7. **30-Day Backtester Parity (`backtester.py`, `bingx_api.py`, `telegram_bot.py`):** Paginated 3,000-bar SOL + 800-bar BTC 1h data, exact `linreg_slope`, exact `shock_pause_bars`, separate `Range/Side` blockers.
8. **Gemini Model & `.env` Hygiene (`config.json`, `ai_analyst.py`, `main.py`):** Uses `gemini-3.5-flash-lite`; zero-dependency `.env` loader before imports; 6h `macro_cache.json`.
9. **Telegram Safety & Charts (`telegram_bot.py`, `charting.py`):** `html.escape()` across all external strings and proximity alerts; line-safe 3,900-char chunking; truncation-safe `edit_telegram()` (`3,950` chars); IST fallback; `bbox_inches="tight"` charts.
10. **BingX Raw-Query HMAC Signing & `recvWindow` (`execution.py`):** Signs unencoded sorted `key=value` string while sending `urlencode()`, `recvWindow = 5000`.
11. **BingX v2/v3 Endpoint & Balance Normalization (`execution.py`):** Uses `/openApi/swap/v3/user/balance` and `/openApi/swap/v2/trade/closeAllPositions`.
12. **Hedge Mode Single-Side Protection (`main.py`, `tracker.py`, `execution.py`):** Blocks same-side pyramiding in execution mode; isolates orphan-order cleanup and closes per `positionSide`.
13. **Path Anchoring & `getUpdates` Fix (`main.py`, `tracker.py`, `telegram_bot.py`):** Anchored all runtime files to `BASE_DIR`; fixed `getUpdates` exception variable and `_run_config_diff()`.
14. **VM `config.json` Git Isolation:** `git update-index --skip-worktree config.json` enabled on Oracle VM.
15. **Exchange `TIME_STOP` Status Override (`tracker.py`, `main.py`):** `reconcile_exchange_trades(..., status_override={signal_id: "TIME_STOP"})` + `0.5s` settle pause prevents exchange time-stops from being mislabeled as `MANUAL_EXCHANGE`.
16. **Sorted `positionHistory` Lookup (`tracker.py`):** Sorts BingX `positionHistory` descending by `closeTime`/`updateTime` so rapid same-side re-entries always match the latest closed PnL.
17. **Complete Manual Verdict Sensitivity (`tracker.py`):** `MANUAL_WRONG` triggers on any manual loss with `HIT_TP` or `hold_delta_r <= -0.35R`; `MANUAL_EARLY` triggers on any manual profit with `hold_delta_r <= -0.35R`.
18. **Mode-Isolated Diagnostics (`tracker.py`, `telegram_bot.py`):** `/perf`, `/strategies`, `/autopsy`, and `/hours` cleanly isolate `vst`, `paper`, `live`, and `all` rows.
19. **Walk-Forward Anti-PF99 Guard (`sweep.py`):** Enforces `--min-oos-trades`, pins `BASELINE` as `REF`, and stitches exact `gw/gl` across rolling OOS windows.
20. **Zero-Lookahead HTF Alignment & Regime (`backtester.py`, `regime.py`, `test_suite.py`):** Aligns `1h`/`4h` series strictly using closed-bar timestamps and enforces `pytest` + `ruff` checks via `check.ps1` before deployment.

---

## 10. Validated Walk-Forward Benchmark & Next Roadmap
- **Rolling 6-Window Walk-Forward Audit (`sweep.py --mode wf --days 150 --wf-windows 6`, 9,599 15m bars / 65 unseen OOS days, zero HTF look-ahead):**
  - **`BASELINE` (`136` OOS trades):** **`1.40` Stitched OOS PF** | **`+$60.94` OOS Net** | **`+0.264R` Weighted OOS ExpR** | **`4/6` (67%) Profitable Windows** | **`33.5%` Worst Window DD**.
  - **Selected Stage 1B `half_size` (`adx_chop=15.0`, `er_chop=0.18`, `chop_risk_mult=0.75`, `risk_pct=5.0`, `maker_tp=true`, `136` OOS trades):** **`1.36` Stitched OOS PF** | **`+$44.78` OOS Net** | **`+0.281R` Weighted OOS ExpR** | **`4/6` (67%) Profitable Windows** | **`23.9%` Worst Window DD** (`-9.6` pts vs. baseline).
- **Disproved Parameter Experiments (Do Not Re-Open):**
  - `ATR` stops (`1.3x–1.8x`): Curve-fit spike on 60d; collapsed on 90d (`44.5%–86.8%` DD, 3x–5x more wick-outs).
  - Binary `chop_max` (`50–61.8`): Fragile 2-point ridge at `54–55`, cliffs on both sides; `0.0` (Off) captures breakout winners.
  - `max_bars = 32 / 48` (`1.31 / 1.37` stitched OOS PF) & `exit_mode = Scaled` (`1.29` OOS PF): Cut SOL winners early and halved ExpR.
  - `be_at_r = 1.0`, `MTF Dynamic/Moderate`, `min_score = 7`, disabling `RB`, and deploying `BASELINE` on `ETH-USDT` (`0.93` OOS PF), `BTC-USDT` (`-0.045R` ExpR), or `SUI-USDT` (tick-size mismatch): All underperformed `SOL-USDT BASELINE`.
- **Next Milestones:**
  1. **Hands-Off VST Soak (20–30 Closed Trades):** Leave `SOL-MTF` frozen on `BASELINE`; audit live fill parity and 2-axis `/autopsy vst` data after ~25 trades.
  2. **Post-Soak Structural Execution Upgrade (Only):** Consider switching `TAKE_PROFIT_MARKET` (`0.05%` taker) to resting Maker Limit TP (`0.02%` maker) in `execution.py` to lift live PF without altering strategy logic.
  3. **Pre-Live Real USDT Checklist:** Dedicated IP-whitelisted `BINGX_LIVE_API_KEY` (withdrawals off), archive VST `trades.csv`, sync `equity`, lower risk to `2%–3%` per trade, and switch via `/live live`.
  4. **Companion Project (`~/scalper-bot`):** Build and walk-forward validate `SOL Scalper` in an isolated repo, virtualenv, Telegram bot, and `systemd` service (`scalper-bot.service`), isolated from `SOL-MTF` via a BingX Sub-Account or separate symbol.