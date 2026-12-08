# SOL-MTF Automated Trading Bot — System Architecture & Handoff Spec (v5.2)

## 1. Project Overview & Current Status
- **Purpose:** Automated 24/7 signal scanner, backtester, paper-trader, and Telegram control interface for **SOL-USDT Perpetual Futures** on BingX, engineered for 1:1 parity with the custom **SOL-MTF** TradingView Pine Script strategy.
- **Execution Mode:** **Paper-tracking & Telegram alerting only** (no automated live order placement via exchange API keys; user manually executes or observes via Telegram alerts).
- **Current Version:** **v5.2** (deployed and running continuously on an Oracle Cloud Ubuntu VM via `systemd` service `sol-bot`).
- **Repository:** `A-rj-u-n/sol-usd` (local Windows path: `C:\Users\arjun\OneDrive\Documents\Sol_USD_Bot\sol-usd`, VM path: `~/sol-usd`).
- **Active Observation Phase:** Currently live-scanning and logging signals/exits to `trades.csv` for multi-day forward verification against TradingView before deploying real capital.

---

## 2. Infrastructure & Runtime Topology
- **Host:** Oracle Cloud Always-Free Ubuntu VM (`Ubuntu@sol-bot:~/sol-usd`).
- **Process Manager:** `systemd` (`sol-bot.service`), running `/home/ubuntu/sol-usd/.venv/bin/python /home/ubuntu/sol-usd/main.py`.
- **Scheduler Loop (`main.py`):**
  - Polls Telegram `getUpdates` every **3 seconds** for responsive slash commands and inline button callbacks.
  - Triggers market scan (`run_once()`) on every **15-minute candle close + 3 seconds** (`next_scan = (floor(now / 900) + 1) * 900 + 3`).
  - Sends an automated **00:00 UTC Daily Heartbeat** summary to Telegram on UTC day rollover.
- **Git & State Hygiene:**
  - `bot_state.json`, `trades.csv`, and `.env` live locally on the VM and are excluded from git conflicts (`git update-index --skip-worktree bot_state.json`).
  - GitHub Actions workflow has been disabled; deployment workflow is local edit -> `git push` -> VM `git pull && sudo systemctl restart sol-bot`.

---

## 3. Codebase Module Map

| File | Responsibility |
| :--- | :--- |
| `main.py` | Entrypoint (`--once` or continuous loop), UTC daily/weekly rollover & heartbeat, trade grading orchestration, discipline/cooldown gates, alert dispatch. |
| `config.json` | Single source of truth for symbols, timeframes, kline limits, risk/sizing/fee parameters, strategy thresholds, and notification toggles. |
| `indicators.py` | TradingView-matched technical indicators (`EMA`, `RMA`, `RSI`, `ATR`, `Choppiness`, `DMI/ADX`, `Supertrend`, `LinReg`, `PercentRank`, non-repainting `pivot_levels`, `Anchored VWAP`), HTF context alignment, and live bar evaluation (`evaluate_bar`). |
| `backtester.py` | Vectorized/bar-by-bar 10-day (1,000-bar) historical simulator mirroring `evaluate_bar()` rules, blocker diagnostics (`blk`), and CLI multi-scenario test harness. |
| `telegram_bot.py` | Telegram Bot API client (`sendMessage`, `sendPhoto`, `editMessageText`, `setMyCommands`), interactive tabbed `/config` UI, tap-to-toggle triggers, live `/set` validation with instant 10d Before->After backtest diffs, and copy-text buttons on alerts. |
| `charting.py` | Headless `matplotlib` (`Agg`) candlestick chart renderer (`render_chart_png`) plotting last 90 bars of 15m candles, EMAs (21/50/200), and dashed Entry/SL/TP levels for open positions. |
| `bingx_api.py` | Public BingX REST kline fetcher with retry/backoff and request spacing (`1.1s`) to respect rate limits. |
| `tracker.py` | CSV trade logger (`trades.csv`), open-position lookup (`get_open_trade`), live TP/SL/BE/TIME exit grader (`grade_open_trades`), and win-rate/PF/R-multiple aggregator (`compute_stats`). |

---

## 4. Strategy Specification (SOL-MTF v5.2)

### 4.1 Timeframes & Data
- **Entry TF:** `15m` (fetches `1000` bars)
- **HTF 1:** `1h` (fetches `300` bars)
- **HTF 2:** `4h` (fetches `300` bars)
- **Optional Macro Filter:** `BTC-USDT` on `1h` (`btc_mode`: `"Off"` default, `"BTC not against"`, or `"BTC trend agrees"`).

### 4.2 Entry Triggers (8 Total; 5 Enabled by Default)
- **Enabled by Default (`["PB", "BO", "ST", "MC", "RB"]`):**
  1. **`PB` (EMA Pullback):** Price crosses back above `EMA(21)` in bullish stack (`EMA21 > EMA50 > EMA200`) with green candle (mirrored for short).
  2. **`BO` (50-Bar Breakout):** `close > highest(high, 50)[1]`, `volume > volMA(20) * 1.3`, and candle body `> 0.4 * ATR(14)` (mirrored for short).
  3. **`ST` (Supertrend Flip):** `Supertrend(3.0, 10)` flips bullish/bearish.
  4. **`MC` (MACD Zero-Side Cross):** `MACD(12, 26, 9)` crosses up while `< 0` and `close > EMA(200)` (mirrored for short).
  5. **`RB` (Reversal / Change of Character):** Price swept 50-bar low within `rev_lookback` (20 bars), closes above confirmed `pivot_high(5, 5)`, `close > EMA(21)`, `volume > volMA(20)`, and distance from 30-bar low `<= 6 * ATR`. **Bypasses `min_score` and MTF strict alignment, but trades at half size (`rev_size_mult = 0.5`).**
- **Disabled by Default (Available via `/config` toggle):**
  6. **`RV` (Bollinger Mean Reversion):** Range-only (`ADX15 < 20` & `ADX1h < 25`), price re-enters `BB(20, 2)` with `RSI < 40` (long) or `> 60` (short).
  7. **`SQ` (TTM Squeeze Release):** `BB(20, 2)` expands outside `KC(20, 1.5)` after `>= 6` squeeze bars with accelerating linear-regression momentum.
  8. **`AV` (Anchored VWAP Bounce):** Wick touches VWAP anchored to 50-bar low/high and closes back in trend direction.

### 4.3 Trigger Memory & Confluence Scoring
- **Trigger Memory (`mem_bars = 2`, `max_chase_atr = 1.0`):** Trend triggers (`PB`, `BO`, `ST`, `MC`, `SQ`, `AV`) remain valid for up to `2` subsequent 15m bars if all confluence gates align later, provided price has not chased more than `1.0 * ATR(14)` from the trigger bar's close.
- **9-Point Directional Score (`min_score = 6`):**
  1. `15m` EMA stack (`EMA21 > EMA50` & `close > EMA200`)
  2. `1h` trend direction agrees (`close > EMA20 > EMA50`)
  3. `4h` trend direction agrees (`close > EMA20 > EMA50`)
  4. `15m RSI(14)` in sweet spot (`48..70` long / `30..52` short)
  5. `15m ADX(14) > 20` and directional DI agrees (`+DI > -DI` / `-DI > +DI`)
  6. `15m volume > SMA(volume, 20)`
  7. `100`-bar linear regression slope agrees
  8. Room to run (`>= 1.5 * ATR` to 100-bar high/low, or already broken out)
  9. Price on favorable side of 50-bar midpoint

### 4.4 Filters, Risk Sizing & Exit Logic
- **MTF Modes (`mtf_mode`):** `"Strict"` (default — requires both `1h` and `4h` trend alignment), `"Dynamic"` (`1h` agrees + `4h` above/below `EMA20` or `RSI > 45`/`< 55`), `"Moderate"`, `"TF1 only"`, `"Off"`.
- **Regime Gate:** `ATR(14)` percentile rank over 100 bars must be within `5.0..95.0`; optional `chop_max` (`0.0` = off; `61.8` when enabled).
- **Stop-Loss & Exits:**
  - `stop_mode = "Swing"` (`10`-bar swing low/high `+/- 0.2 * ATR`, clamped between `1.0 * ATR` and `3.0 * ATR`).
  - `max_stop_pct = 2.0%` of SOL market price, further bounded by `liq_safety * 100 / leverage`.
  - `exit_mode = "Fixed R:R"` at `rr_fixed = 2.0` (`be_at_r = 0.0` disabled; `max_bars = 96` time stop = 24h).
- **Position Sizing Formula:**
  $$\text{qty} = \min\left(\frac{\text{risk\_usd}}{\text{stop\_dist}},\; \frac{\min(\text{margin\_usd}, \text{equity}) \times \text{leverage}}{\text{entry\_price}}\right) \times (\text{rev\_size\_mult if RB else } 1.0)$$
  - *Note on `$3` Risk / `$6` Reward Sizing:* With `margin_usd = 10` and `leverage = 10`, max notional is `$100` (~`$1` risk / `~$2` reward on a `1%` stop). To target **~$3 risk / ~$6 reward**, set `margin_usd = 30` and `risk_usd = 3` (at `10x` leverage, `$300` notional).
- **Cost & Discipline Gates:**
  - Round-trip fee + slippage estimate (`0.05%` per side + `3` ticks) must be `<= 40%` of `risk_usd`.
  - Single open position at a time; max `5` trades/day, max `3` losses/day, max `7.0%` daily loss lock.
  - **Directional Cooldown:** `2` bars after a win (`cd_win`), `5` bars on the **same side** after a loss (`cd_loss`), `2` bars on the **opposite side** after a loss (`cd_loss_opp`).

---

## 5. Validated Backtest Findings & Parity Fixes
- **10-Day Isolation Backtest (1,000 BingX 15m bars):**
  - **v5.1/v5.2 `Strict` Baseline (`PB/BO/ST/MC/RB`, `be_at_r=0.0`, `cd_loss_opp=2`):** `8` trades | `50.0%` WR | **`1.42` PF** | **`+$2.54` (`+1.67R`)** -> **Winner / Active Default**.
  - `Dynamic` / `TF1 only` MTF: `11` trades | `36.4%` WR | `1.01` PF | `+$0.12` (`+0.12R`) -> Let through 3 extra losing counter-trend trades.
  - Disabling `PB`: Cut trades to `4` and dropped expectancy to `0.00R`.
  - Enabling `be_at_r = 1.0`: Dropped WR to `0.0%` (`-2.17R`) due to normal 15m pullback sweeps.
- **Pine Script Parity Fixes Applied:**
  - `pivot_levels()` in `indicators.py` enforces strict left/right tie-breaking (`np.all(h[p] >= l_h) and np.all(h[p] > r_h)`, mirrored for lows) to match TradingView's `ta.pivothigh/low(5, 5)` 1:1.

---

## 6. Telegram Command & UI Reference
- **Slash Commands:** `/status`, `/config`, `/chart`, `/perf`, `/strategies`, `/blocked`, `/pause`, `/resume`, `/set <key> <value>`, `/help`.
- **Interactive Inline Controls:**
  - `/status` -> `Refresh`, `Chart`, `Pause/Resume`, `Perf`, `Strats`, `Config`.
  - `/config` -> Tabs (`Triggers`, `Risk & Fees`, `Filters & MTF`), one-tap toggles for all 8 triggers, quick MTF/BTC selectors, and automatic **10d Before -> After backtest diff** on every setting change.
  - Signal Alerts -> One-tap copy buttons for `Entry`, `SL`, and `TP` + attached 15m PNG chart.

---

## 7. Next Planned Steps (Roadmap)
1. **Multi-Day Forward Observation (In Progress):** Monitor live paper-trades in `trades.csv` and verify 1:1 entry/exit alignment with TradingView over 5–10 closed trades and confirm `00:00 UTC` daily heartbeats.
2. **Apply `$3` Risk / `$6` Reward Sizing:** Run `/set margin_usd 30` and `/set risk_usd 3` in Telegram once ready to size up from the current `$10` margin (`~$1` risk) baseline.
3. **Post-Observation Review:** Inspect `/perf`, `/strategies`, and `/blocked` after 10+ live paper trades to evaluate per-trigger live edge (`RB` and `PB` vs. `BO/ST/MC`) before transitioning from paper alerts to live BingX capital.
4. **Optional Future Enhancements (Post-Validation):**
   - Add a `last_refreshed` UTC timestamp in `_status_view()` so tapping `Refresh` visibly updates even between 15m candle closes.
   - Optional BingX API order execution module (only after paper-trading validation is complete).