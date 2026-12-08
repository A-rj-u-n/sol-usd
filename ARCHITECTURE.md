# SOL-MTF Automated Trading Bot — System Architecture & AI Handoff Spec (v5.3)

## 1. Project Overview & Operational State
- **Purpose:** 24/7 automated signal scanner, 30-day backtester, paper-trading & post-trade autopsy engine, 3-layer macro/volatility-shock/Gemini AI defense system, and interactive Telegram control plane for **SOL-USDT Perpetual Futures** on BingX, engineered for 1:1 parity with the custom **SOL-MTF** TradingView Pine Script strategy.
- **Execution Mode:** **Paper-tracking, autopsy logging & Telegram alerting only** (no authenticated live BingX order execution yet; user observes or manually mirrors alerts).
- **Current Version:** **v5.3** (code complete locally; ready for local compile/backtest verification, `.gitignore` update, GitHub push, Oracle VM deploy, and Telegram smoke test).
- **Repository:** `A-rj-u-n/sol-usd`
  - **Local Windows Path:** `C:\Users\arjun\OneDrive\Documents\Sol_USD_Bot\sol-usd`
  - **Oracle Cloud VM Path:** `~/sol-usd` (`ubuntu@sol-bot`)
- **Active Capital & Sizing Profile:** `$50.0` paper `initial_capital`, scaled to **`$30.0` margin × `10x` leverage (`$300` notional)** with **`$3.0` `risk_usd` cap** (`~$3` risk / `~$6` target at `2.0R` on full-size trend trades; `~$1.50` / `~$3.00` on half-size `RB`/`SW`/event trades). `max_daily_loss_pct` is calibrated to **`15.0%` (`$7.50`)** so 1 full stop-loss doesn't prematurely lock the day.

---

## 2. Infrastructure, Runtime Loop & Repo Hygiene
- **Host:** Oracle Cloud Always-Free Ubuntu VM managed by `systemd` (`sol-bot.service`), running `/home/ubuntu/sol-usd/.venv/bin/python /home/ubuntu/sol-usd/main.py`.
- **Secrets (`.env`):** `TELEGRAM_TOKEN`, `TELEGRAM_CHAT_ID`, and `GEMINI_API_KEY`. Loaded by `systemd` (`EnvironmentFile=/home/ubuntu/sol-usd/.env`) **and** explicitly by `ai_analyst.load_dotenv()` at startup of `main.py` and `telegram_bot.py` so manual CLI runs (`python main.py --once`, `python backtester.py`) never miss secrets.
- **Continuous Scheduler (`main.py`):**
  1. **Every 3 seconds:** Polls Telegram `getUpdates` for commands/callbacks and prunes expired (>30m) pending AI trade proposals into `shadow_signals.csv`.
  2. **Every 30 seconds:** Runs `check_live_proximity()` when positions are `OPEN`, fetching live perp price and alerting once per trade if within `proximity_alert_pct` (`0.2%`) of `SL` or `TP`.
  3. **Every 15m close + 3 seconds (`next_scan = (floor(now / 900) + 1) * 900 + 3`):** Runs `run_once()` to grade trades/autopsies, evaluate macro/shock/AI layers, and scan for new signals.
  4. **00:00 UTC Rollover:** Sends automated Daily Heartbeat summary to Telegram and resets daily trade/loss counters.
- **Git & Runtime File Hygiene:**
  - GitHub Actions workflow is **disabled**; deployment workflow is local edit -> `py_compile` -> `git push` -> VM `git pull && sudo systemctl restart sol-bot`.
  - Runtime files excluded from git conflicts: `.env`, `trades.csv`, `shadow_signals.csv`, `macro_cache.json`, and `bot_state.json` (`git update-index --skip-worktree bot_state.json` on VM).

---

## 3. Codebase Module Map (9 Core Files)

| File | Responsibility |
| :--- | :--- |
| `config.json` | Single source of truth for symbols, timeframes, risk/multi-trade/anti-tilt rules, 9-trigger strategy settings, `shock_and_ai` config, notifications/proximity alerts, and BingX API settings. |
| `bingx_api.py` | Public BingX Perpetual Swap REST client: `fetch_klines` (TradingView-verified closed candles), `fetch_live_ticker` (`/openApi/swap/v2/quote/ticker` + `/openApi/swap/v2/quote/premiumIndex` for live price, 24h%, mark price, and funding rate), and `fetch_klines_paginated` (`/openApi/swap/v3/quote/klines` with `endTime` pagination, retry/backoff, `code == 0` check, `1.1s` spacing, and incomplete-bar stripping for 30-day backtests). |
| `ai_analyst.py` | Zero-dependency `.env` loader (`load_dotenv`), public RSS headline aggregator (CoinDesk, Cointelegraph, Google News RSS), automated ForexFactory weekly High-Impact USD macro calendar (`https://nfs.faireconomy.media/ff_calendar_thisweek.json`) with 6-hour disk cache (`macro_cache.json`), Pre-Event Shield evaluator (`check_macro_defense`), and Gemini REST client (`analyze_market_with_gemini` using `gemini-3.5-flash-lite` in strict JSON mode with separate Shock Triage vs. Calm `/news` prompts and thought/fence stripping). |
| `indicators.py` | TradingView-matched indicators (`EMA`, `RMA`, `RSI`, `ATR`, `Choppiness`, `DMI/ADX`, `Supertrend`, `LinReg`, `PercentRank`, Pine-exact `pivot_levels`, `Anchored VWAP`), HTF alignment, volatility shock tripwire metrics, anti-tilt sizing, and live `evaluate_bar()` across all 9 triggers. |
| `tracker.py` | CSV ledger for `trades.csv` and `shadow_signals.csv` (33 columns), duplicate-safe `log_signal` / `log_shadow_signal`, incremental bar grader (`last_graded_ts` + immutable `init_sl`), MFE/MAE tracker, bounded 16-bar (4-hour) post-exit autopsy engine, auto-diagnosis tagger, fee-aware `force_close_all_open`, `compute_stats`, `compute_autopsy_report` (with same-window Taken vs. Shadow comparison), and `compute_session_heatmap`. |
| `charting.py` | Headless `matplotlib` (`Agg`) renderer (`render_chart_png`) plotting 90 bars of 15m candles, EMAs (21/50/200), **all concurrent open trades** (multi-palette Entry/SL/TP lines), unclipped right-axis live price badge (`bbox_inches="tight"`), and Post-Mortem Exit Charts pinning the exit dot onto the exact exit candle timestamp. |
| `backtester.py` | Full v5.3-parity simulator (`run_backtest`) across all 9 triggers, exact `linreg_slope`, multi-trade stacking/pyramiding, anti-tilt, shock pauses, Max Drawdown (`$` & `%`), Expectancy (`R`), 4-hour post-exit autopsy tags, accurate blocker breakdown (including `Shock pause` and `Range/Side`), and a 30-day CLI multi-scenario benchmark harness. |
| `telegram_bot.py` | Telegram Bot API client (`sendMessage` with line-safe 3,900-char HTML chunking & non-crashing error handling, `sendPhoto`, `editMessageText`, `deleteMessages`), full `html.escape()` protection, Windows/Linux safe IST clock, 16 registered slash commands, 58 `/set` keys with instant vs. 30-day cached backtest diffs, tabbed `/config` UI, `/clear` chat cleaner, and 30-min expiring AI `✅ Paper-Take / ❌ Skip` buttons. |
| `main.py` | Main orchestration loop (`--once` or daemon): loads `.env` before imports, handles UTC rollover/heartbeats, 30s live proximity alerts, trade grading & exit chart dispatch, 3-layer Macro/Shock/AI defense, concurrent trade stacking (`_can_stack_trade`), shadow logging of all blocked opportunities, and Telegram alerting. |

---

## 4. Strategy Specification (SOL-MTF v5.3)

### 4.1 Timeframes & Data Limits
- **Live Scan:** `15m` (`1000` bars), `1h` (`300` bars), `4h` (`300` bars), optional `BTC-USDT 1h` (`300` bars).
- **30-Day Backtest Cache (5-min TTL in `telegram_bot.py`):** `15m` (`3000` bars), `1h` (`800` bars), `4h` (`250` bars), and `BTC-USDT 1h` (`800` bars when `btc_mode != "Off"`).

### 4.2 All 9 Entry Triggers (6 Enabled by Default)
- **Enabled by Default (`["PB", "BO", "ST", "MC", "RB", "SW"]`):**
  1. **`PB` (EMA Pullback):** Crosses back over `EMA(21)` in full `21/50/200` EMA stack with directional candle.
  2. **`BO` (50-Bar Breakout):** Closes beyond prior 50-bar high/low with `vol > 1.3 × volMA(20)` and body `> 0.4 × ATR(14)`.
  3. **`ST` (Supertrend Flip):** `Supertrend(3.0, 10)` flips direction.
  4. **`MC` (MACD Zero-Side Cross):** `MACD(12, 26, 9)` crosses up below `0` (above `EMA200`) or down above `0` (below `EMA200`).
  5. **`RB` (Reversal / Change of Character):** Swept 50-bar extreme within `rev_lookback` (`20`), breaks confirmed `pivot_high/low(5, 5)` (Pine tie-breaking: `<=` left, `<` right), closes past `EMA21`, `vol > volMA(20)`, within `6 × ATR` of 30-bar extreme. Bypasses `min_score` and MTF; half size (`rev_size_mult = 0.5`).
  6. **`SW` (Stop-Hunt / Liquidity Sweep — New in v5.3):** Single bar wicks beyond prior 20-bar low/high with wick `>= 1.5 × ATR(14)` and `vol >= 2.5 × volMA(20)`, then closes back inside the 20-bar range. **Exempt from `atr_rank_hi` ceiling** (sweeps occur during vol spikes; only checks `atr_rank >= atr_rank_lo`), uses wick-based stop (`wick + 0.1 × ATR`, min `1.0 × ATR`), allows `max_stop_pct × 1.25` (still bounded by `liq_safety`), and trades at half size (`rev_size_mult = 0.5`).
- **Disabled by Default (Toggleable in `/config`):**
  7. **`RV` (Bollinger Mean Reversion):** Range-only (`ADX15 < 20` & `ADX1h < 25`), re-enters `BB(20, 2)` with `RSI < 40` / `> 60`.
  8. **`SQ` (TTM Squeeze Release):** `BB(20, 2)` expands outside `KC(20, 1.5)` after `>= 6` squeeze bars with accelerating linreg momentum.
  9. **`AV` (Anchored VWAP Bounce):** Wick touches VWAP anchored to 50-bar extreme and closes back in EMA21/50 trend direction.

### 4.3 Trigger Memory, Confluence Score & Filters
- **Trigger Memory (`mem_bars = 2`, `max_chase_atr = 1.0`):** Trend triggers (`PB`, `BO`, `ST`, `MC`, `SQ`, `AV`) stay armed up to 2 bars later (`(late)`) if price hasn't chased `> 1.0 × ATR`.
- **9-Point Directional Score (`min_score = 6`):** 15m EMA stack, 1h dir, 4h dir, 15m RSI (`48..70` L / `30..52` S), 15m ADX `> 20` + DI alignment, vol `> volMA`, 100-bar exact `linreg_slope`, room to run (`>= 1.5 × ATR` to 100-bar extreme or broken out), and price vs. 50-bar midpoint.
- **MTF & Regime:** `mtf_mode = "Strict"` (1h & 4h aligned; validated best in backtests), `btc_mode = "Off"`, `atr_rank` in `5.0..95.0` (except `SW`), `chop_max = 0.0` (off).

### 4.4 Risk Sizing, Multi-Trade Concurrency & Anti-Tilt
- **Sizing Formula:**
  $$\text{qty} = \min\left(\frac{\text{risk\_usd}}{\text{stop\_dist}},\; \frac{\min(\text{margin\_usd}, \max(\text{equity}, 1)) \times \text{leverage}}{\text{entry\_price}}\right) \times (\text{rev\_size\_mult if RB/SW else } 1.0) \times \text{tilt\_mult}$$
- **Stop & Exit Defaults:** `stop_mode = "Swing"` (10-bar swing `+/- 0.2 × ATR`, clamped `1.0..3.0 × ATR`), `max_stop_pct = 2.0%` (`2.5%` for `SW`/AI events) capped by `liq_safety * 100 / leverage` (`5.0%` at `10x`). `exit_mode = "Fixed R:R"` at `rr_fixed = 2.0`, `be_at_r = 0.0`, `max_bars = 96` (24h).
- **Anti-Tilt (`anti_tilt = true`):** Cuts size to `anti_tilt_mult = 0.5` after `anti_tilt_losses = 2` consecutive losses; resets to `1.0` on next winning close.
- **Concurrent Trades (`max_open_trades = 2`):**
  - **Same-side Pyramiding (`allow_pyramid = true`):** Allowed if Trade #1 unrealized P&L `>= +0.8R` (`pyramid_min_r`) **or** the 2nd signal is from a different trigger family.
  - **Opposite Reversal (`allow_opp_rb = true`):** Allows an opposite `RB` or `SW` entry while a trend trade is open.
  - **Shadow Logging:** Every valid signal blocked by `max_open_trades`, cooldown, session, daily lock, macro shield, or shock pause is logged to `shadow_signals.csv` and paper-graded in parallel.
- **Discipline & Cooldowns:** Max `5` trades/day, `3` losses/day, `15.0%` daily loss lock, `40%` max round-trip cost (`0.05%` fee/side + `3` ticks slippage). Cooldown: `2` bars after win (`cd_win`), `5` bars same side after loss (`cd_loss`), `2` bars opposite side after loss (`cd_loss_opp`).

---

## 5. 3-Layer Macro, Volatility Shock & Gemini AI Defense
1. **Layer 1 — Pre-Event Macro Shield:**
   - Auto-syncs weekly **USD High-Impact** events (CPI, FOMC, NFP, PCE, etc.) from ForexFactory (`ff_calendar_thisweek.json`) into a 6-hour disk cache (`macro_cache.json`), merged with manual `/macro add YYYY-MM-DD HH:MM` timestamps.
   - Sends a Telegram warning **30 minutes prior** (reminding user to move SL to BE or close if trades are open).
   - Auto-locks new entries from **T-15m to T+15m** (blocked signals logged to `shadow_signals.csv`).
2. **Layer 2 — Unscheduled Volatility Shock Tripwire:**
   - Fires on any closed 15m candle where `range >= 3.0 × ATR` or `volume >= 3.0 × volMA` (deduped per `bar_ts` via `state["last_shock_bar_ts"]`).
   - Pauses regular trend entries for `shock_pause_bars = 2` bars (`shock_pause_until_ts`).
3. **Layer 3 — Bounded Gemini AI Analyst (`ai_analyst.py`):**
   - Uses **`gemini-3.5-flash-lite`** via Google AI Studio REST API (`responseMimeType: "application/json"`, `temperature: 0.1`). Clean fallback to `STAND_DOWN` if `GEMINI_API_KEY` is missing.
   - Cross-checks latest RSS headlines + candle OHLC/wick ratio + BingX funding rate under strict price-action confirmation rules:
     - `NC_LONG` (Good news + Green shock candle) / `NC_SHORT` (Bad news + Red shock candle): 2-candle continuation/midpoint-SL scalp (`1.5R` target, half size).
     - `SW_LONG` / `SW_SHORT`: Fade liquidation sweep ONLY if no major catalyst AND `wick_ratio >= 0.55` (`2.0R` target, half size).
     - `STAND_DOWN`: Conflicting/unclear news; sets `state["shock_allow_sw"] = False` so regular `SW` cannot bypass the AI halt.
   - Sends one-tap **✅ Paper-Take / ❌ Skip (Shadow)** buttons (30-min TTL; expired/skipped signals go to `shadow_signals.csv` only—taken signals are never double-logged as shadows), or auto-logs if `ai_auto_paper = true`.
   - Separate non-shock prompt powers on-demand `/news` market briefs.

---

## 6. Post-Trade Analytics & Auto-Autopsy (`tracker.py`)
- **CSV Schema (`trades.csv` & `shadow_signals.csv`, 33 columns):** Includes `init_sl` (immutable original stop for exact `risk_dist`), `last_graded_ts` (prevents retroactive BE/trailing replay bugs), `bars_held`, `mfe_r`, `mae_r`, `post_bars_tracked`, `post_tp_max_r`, `wick_out_to_tp`, `sl_overshoot_atr`, `autopsy_tag`, and `atr_at_entry`.
- **Bounded 4-Hour Post-Exit Tracking:** After any trade closes, `tracker.py` scans strictly `(ts > exit_ts_ms) & (ts <= exit_ts_ms + 16 * 900_000)` (marking old migrated rows outside the 15m window complete so stale trades are never corrupted).
- **Auto-Diagnosis Tags:** `CLEAN_TP`, `LEFT_MONEY` (`post_tp_max_r >= 1.0R`), `WICK_OUT_STOP_HUNT` (hit SL then reached original TP within 4h), `NEAR_MISS_TP` (hit SL after MFE `>= 1.2R`), `WRONG_DIRECTION`, `BREAKEVEN_EXIT`, `TIME_OR_MANUAL`.
- **Reporting:** `/autopsy` shows tag counts, per-trigger Avg R / MFE / Bars Held, overall Shadow Best/Worst, and **Same-Window Taken vs. Shadow** comparisons (comparing each taken trade against shadow signals that fired during its open window). `/hours` breaks down Asia (`00–08 UTC`), London (`08–16 UTC`), and NY (`16–24 UTC`) win rates and net R.

---

## 7. Telegram Commands & UI Reference (`telegram_bot.py`)
- **16 Registered Slash Commands:** `/status`, `/config`, `/chart`, `/perf`, `/strategies`, `/autopsy`, `/hours`, `/news`, `/last`, `/blocked`, `/macro` (`add`/`refresh`/`clear`), `/close_paper`, `/clear`, `/pause`, `/resume`, `/help`.
- **Interactive Controls:**
  - `/status` -> Live SOL-USDT perp price, 24h%, funding rate, all open trades with live unrealized `$`/`R` P&L & bars held, active guardrails (Macro/Anti-Tilt), IST timestamp, and inline buttons (`Refresh`, `Chart`, `Pause/Resume`, `Perf`, `Autopsy`, `Hours`, `Strats`, `Config`, `Clear`).
  - `/config` -> 3 tabs (`Triggers` [9 tap-to-toggle strategies], `Risk & Fees`, `Filters & AI`) + quick MTF/BTC buttons + automatic **30-day Before -> After backtest diff** (Trades, WR, PF, Expectancy, Net, Max DD) on strategy/risk keys (skipped for instant notification/AI toggle keys).
  - `/clear` -> Tracks up to 180 bot & user `message_id`s in `bot_state.json` and bulk-deletes them via `deleteMessages` (subject to Telegram's 48h bot delete limit), leaving one clean `/status` card.

---

## 8. Hardening Audit Log (Every Fix Applied in v5.2 → v5.3)
*Keep these invariants intact in any future edits:*
1. **Pine Pivot Parity (`indicators.py`):** `pivot_levels()` uses strict `>=` left / `>` right (mirrored for lows) to match TradingView `ta.pivothigh/low(5, 5)` on flat candles.
2. **`SW` Regime & Stop Alignment (`indicators.py`, `backtester.py`, `main.py`):** `SW` bypasses `atr_rank_hi` (keeps `atr_rank >= atr_rank_lo`) and uses `max_stop_pct * 1.25` (bounded by `liq_safety`) uniformly across live, backtester, and AI event signals.
3. **AI Shock Authority & Deduplication (`main.py`):** `last_shock_bar_ts` prevents duplicate Gemini calls on restart; `ai_fired_bar` prevents duplicate `SW` alerts; `shock_allow_sw` ensures regular `SW` only bypasses `shock_pause_until_ts` when Gemini classified `LIQUIDATION_SWEEP` (never on `STAND_DOWN` or `REAL_CATALYST`).
4. **Incremental Grading & Immutable `init_sl` (`tracker.py`):** Uses `last_graded_ts` to stop BE/trailing SL moves from retroactively re-evaluating prior candles, and `init_sl` so `risk_dist` never drifts due to rounding.
5. **Bounded Autopsy Window & Deduplicated Logging (`tracker.py`):** `log_signal()` deduplicates by `signal_id`; post-exit autopsy bounds strictly to `exit_ts + 16 bars`; `/close_paper` deducts fees/slippage and syncs `state["equity"]`.
6. **Clean Shadow Accounting (`main.py`, `telegram_bot.py`):** AI proposals are only written to `shadow_signals.csv` when skipped or expired (>30m TTL), never when taken; AI message buttons are edited off after action.
7. **30-Day Backtester Parity (`backtester.py`, `bingx_api.py`, `telegram_bot.py`):** Uses paginated 3,000-bar SOL + 800-bar BTC 1h data, exact `linreg_slope` dot product, exact `shock_pause_bars` (`i < shock_pause_until_i`), and separates `Range/Side` blockers from `BTC` blockers.
8. **Gemini Model & `.env` Hygiene (`config.json`, `ai_analyst.py`, `main.py`):** Upgraded deprecated `gemini-2.5-flash` to **`gemini-3.5-flash-lite`**; added zero-dependency `.env` loader before imports; added 6-hour disk cache (`macro_cache.json`) for ForexFactory to avoid HTTP 429s.
9. **Telegram Safety & Charts (`telegram_bot.py`, `charting.py`, `main.py`):** Added `html.escape()` on all RSS headlines, AI summaries, macro event titles, errors, and callback texts; added line-safe 3,900-char chunking for `/help`; added Windows `ZoneInfo` UTC+5:30 fallback; updated `charting.py` to plot all concurrent open trades, prevent right-axis badge clipping (`bbox_inches="tight"`), and align exit markers to `exit_time_utc`.

---

## 9. Validated Historical Baseline (Reference)
- **v5.1/v5.2 10-Day Isolation Backtest (1,000 BingX 15m bars):** `Strict` MTF + `PB/BO/ST/MC/RB` + `be_at_r=0.0` + `cd_loss_opp=2` won (`8` trades | `50.0%` WR | `1.42` PF | `+1.67R`). `Dynamic` MTF degraded PF to `1.01`; enabling `be_at_r=1.0` dropped WR to `0.0%` (`-2.17R`); disabling `PB` dropped expectancy to `0.00R`.

---

## 10. Immediate Next Steps & Future Roadmap
1. **Deploy & Smoke-Test v5.3:**
   - Run `python -m py_compile bingx_api.py ai_analyst.py indicators.py tracker.py charting.py backtester.py telegram_bot.py main.py` and `python backtester.py` locally.
   - Add `macro_cache.json` and `shadow_signals.csv` to `.gitignore`, commit & push.
   - Add `GEMINI_API_KEY` to `~/sol-usd/.env` on the Oracle VM, pull (`git checkout -- config.json && git pull` if VM has local `/set` edits), and restart `sol-bot`.
   - Verify `/status`, `/macro`, `/news`, `/chart`, `/blocked`, `/last`, `/help`, and `/clear` in Telegram.
2. **Multi-Week Paper Forward Validation:** Collect 15–30 closed trades across `trades.csv` and `shadow_signals.csv`, then review `/perf`, `/strategies`, `/autopsy` (checking `LEFT_MONEY`, `WICK_OUT_STOP_HUNT`, and Taken vs. Shadow efficiency), and `/hours` (to tune `trade_session`).
3. **Optional Live Execution Module (Post-Validation Only):** Build an isolated `execution.py` for authenticated BingX Perpetual Futures orders (`MARKET` + attached `STOP_MARKET`/`TAKE_PROFIT_MARKET`) gated behind `"live_trading": false` in `config.json` and a Telegram safety toggle.