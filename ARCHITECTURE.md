# SOL-MTF Multi-Asset Automated Trading Bot — System Architecture & AI Handoff Spec (v7.0)

> **Purpose of this Document:** Complete technical ground truth and AI handoff specification for `A-rj-u-n/sol-usd`, covering the full evolution from `v4`/`v5.3` -> `v6.0` -> `v6.1` -> `v7.0` (`main` @ `259d548`), every module, BingX execution invariant, 180-day walk-forward benchmark (both proven and disproved), and active operational guardrails.

---

## 1. Project Overview, Philosophy & Operational State

- **Core Architecture Philosophy — "AI Proposes, Mechanical Disposes":**
  - Deterministic, walk-forward-validated strategies own **100% of trade entries, stops, targets, and sizing**.
  - AI (`ai_analyst.py`) **never generates live entries and never auto-mutates live strategy parameters**. Its two bounded roles are:
    1. **Live Risk Governor (Defense — Shadow Mode):** Evaluates macro/news/derivatives stress on deterministic entry signals and outputs a strict risk multiplier (`1.0` / `0.5` / `0.0`), logged silently until proven over `>= 30` closed trades.
    2. **Offline Pair Researcher (Discovery):** Synthesizes microstructure fingerprints + multi-source intel into bounded `grid_<SYMBOL>.json` proposals (`<= 20` combos, `risk_pct <= 3.0`), which `sweep.py` mechanically accepts or rejects via 5 hard rolling walk-forward gates.
- **Current Deployed Version:** **v7.0 Consolidated (`main` @ `259d548`)** running 24/7 on Oracle Cloud VM (`sol-bot.service`).
- **Active Pair Registry (`config.json`):**
  - **`SOL-USDT`:** `mode: "vst"`, `strategy: "v6.1"` (`mem_bars=0`, `allow_opp_rb=false`, `risk_pct=3.0`, `sizing_mode="percent"`, `maker_tp=true`, `4h CHOP` `0.75x` risk mult, `CONTRACT_PRICE` brackets).
  - **`HYPE-USDT`:** `mode: "shadow"`, `strategy: "early_ifvg"` (`entry_mode="maker_retest"`, `retest_ttl_bars=2`, `time_stop_bars=6`, `rr_fixed=1.6`, `max_fee_to_r_pct=0.10`, `risk_pct=3.0`).
- **Active Global Portfolio Caps (`config.json` -> `risk`):**
  - `max_portfolio_risk_pct = 6.0` across all active symbols.
  - `max_total_open_positions = 2` across all active symbols.
- **Account & Soak State (as of Dec 26, 2026):**
  - **Repository:** `A-rj-u-n/sol-usd` (single active branch `main` @ `259d548`; legacy branches `refactor` and `v5.3` remain archived).
  - **Local Path:** `C:\Users\arjun\OneDrive\Documents\Sol_USD_Bot\sol-usd` (Windows, Python `.venv`, Antigravity CLI `agy` + VS Code).
  - **Oracle VM Path:** `~/sol-usd` (`ubuntu@sol-bot`, static outbound IPv4 `129.225.106.14`, `systemd` unit `sol-bot.service`).
  - **VST Equity:** `$43.0259` (`initial_capital = $50.0` tracked; `trades.csv` cleanly reset at v7.0 deploy to collect full v7 schema).
  - **Active Objective:** Hands-off 7-day operational soak (Dec 26 – Jan 2+) verifying live BingX bracket protection, `3%` percent sizing, `4h CHOP 0.75x` parity, `HYPE-USDT` live shadow fills, and accumulating `>= 30` closed trades to score the Shadow AI Risk Governor.

---

## 2. Project Evolution Timeline (Where We Started -> Where We Are Now)

1. **v4.x – v5.3 (SOL-MTF Pine Parity & Stage 1 Execution):**
   - Ported custom TradingView `SOL-MTF` 9-trigger strategy to Python (`indicators.py`, `main.py`, `telegram_bot.py`) with 1:1 Pine pivot/EMA/Supertrend parity.
   - Added Hedge Mode BingX execution (`execution.py`), 48-column CSV ledger with 2-axis mutually exclusive post-trade autopsy (`tracker.py`), 3-layer Macro/Shock/AI defense (`ai_analyst.py`), and `sweep.py` walk-forward backtesting.
2. **v6.0 (4h Regime Classifier & Zero-Lookahead WF):**
   - Added closed-bar `4h` `TREND` vs. `CHOP` classifier (`regime.py`: `ADX(14) <= 15.0`, `ER(12) <= 0.18`, `chop_risk_mult = 0.75`), live commission/income lookup (`market_specs.py`), and zero-lookahead HTF timestamp alignment (`test_suite.py`).
3. **Wave 1 (`fix/p0-execution-parity` — Production Execution Hardening):**
   - Triggered by a real Dec 25 VST incident where a live trade suffered an unattached stop-loss (`SL_HIT` manual exit `-$5.32 / -1.72R`), exposed sizing drift (`risk_pct` & `4h CHOP` not applied identically to live execution), and coincided with BingX `ConnectionResetError(104)` drops.
   - Fixed BingX bracket payloads (`STOP_MARKET` strictly omitting `"price"`, `TAKE_PROFIT` using `CONTRACT_PRICE` + `"price"`, both legs on `CONTRACT_PRICE`), added post-entry `openOrders` verification + standalone fallback + `emergency_close_on_unprotected`, added 30s 2-check Bracket Watchdog, exponential backoff retries, crash-safe atomic I/O + OS kernel `ProcessLock` (`state_io.py`), and synced live execution to `v6.1` (`mem_bars=0`, `allow_opp_rb=false`, `risk_pct=3.0`, `sizing_mode="percent"`).
4. **Branch 1 (`feat/research-and-pairs` — Uncapped Data, True DD, Telemetry & Multi-Pair Plane):**
   - Bypassed BingX's 9,600-bar (~100d) server rolling cap by backfilling strictly older klines from Binance USDT-M Futures (`180d+` / `17,530` 15m bars).
   - Added `--no-baseline` WF flag, True Floating Equity Drawdown (`max_eq_dd_pct`), post-fill Adverse-Selection telemetry (`adv_sel_1b_r`, `adv_sel_3b_r`), exit slippage audit (`planned_exit`, `slip_r`), `/autopsy` Sections 5–7, and non-blocking Telegram multi-pair controls (`/pairs`, `/pair add`, `/pair test`, `/pair mode`) with global portfolio risk caps.
   - **Critical Discovery:** 180d cross-asset testing proved `v6.1` fails on `BTC`/`ETH`/`HYPE` and loses **75% of gross profit to exchange fees on `SOL-USDT`** (`$28.99` fees on `+$38.69` gross).
5. **Branch 2 (`research/early-catcher-ifvg` — Pluggable Early Catchers & Maker Microstructure):**
   - Built `strategies.py` (`early_ifvg`, `squeeze_ignition`, `two_brain`), `maker_retest` limit entries (`0.02%` maker fee, `2`-bar TTL, same-bar TP disallowed), hard `max_fee_to_r_pct=0.10` gate, 6-bar (`90m`) time stop, `ALT/BTC` RS filter, Speed Filter, and `--mode ablation` runner.
   - **Critical Discovery:** `HYPE-USDT` + `early_ifvg` (`maker_retest`) cleared all 5 promotion gates on 180d WF (`OOS PF 1.65`, `4/5` windows, `16.0%` EqDD, `13.8%` fee drag) and survived strict queue-penetration stress testing (`0.05%` pen -> `PF 1.37`, `4/5` windows).
6. **Branch 3 (`feat/ai-risk-governor` + Live Early Catcher Runtime — v7.0 Consolidated):**
   - Added zero-paid-API multi-source intel aggregator (`intel_feed.py`), BingX public derivatives telemetry (`premiumIndex`, `openInterest`, `bookTicker`, `ticker`), Shadow-Mode AI Risk Governor + `/autopsy` Section 8, and polished two-tier `/radar` + `/pair research` (`pair_radar.py`).
   - Wired `strategies.evaluate_early_bar()`, `PENDING_LIMIT` lifecycle, `LIMIT` bracket support, and 6-bar `TIME_STOP` into `main.py` / `execution.py` / `tracker.py`, added `HYPE-USDT` in `SHADOW`, merged everything into `main` (`259d548`), and deployed to the Oracle VM.

---

## 3. Infrastructure, Runtime Loop & Repo Hygiene

- **Process Safety (`state_io.py`):**
  - `ProcessLock` acquires an OS kernel non-blocking lock on `.bot.lock` (`fcntl.flock` on Ubuntu VM, `msvcrt.locking` on Windows) so duplicate `main.py` instances cannot collide, and the OS kernel auto-releases the lock after any hard crash or reboot.
  - All JSON/CSV writes (`bot_state.json`, `config.json`, `trades.csv`, `shadow_signals.csv`, `intel_cache.json`, `radar_cache.json`) use `atomic_write_json` / `atomic_write_csv` (write temp file -> `os.fsync()` -> `os.replace()`). `load_json_safe` quarantines corrupt JSON files rather than crashing startup.
- **Secrets (`.env`):** `TELEGRAM_TOKEN`, `TELEGRAM_CHAT_ID`, `GEMINI_API_KEY`, `BINGX_API_KEY`, `BINGX_SECRET_KEY` (optional mode-specific `BINGX_VST_*` / `BINGX_LIVE_*` overrides). Loaded by `systemd` (`EnvironmentFile`) and `ai_analyst.load_dotenv()` before module imports. **Never read, log, or commit `.env`.**
- **Continuous Scheduler (`main.py`):**
  1. **Every 3 seconds:** Polls Telegram `getUpdates` for commands/callbacks and expires stale (`>30m`) AI trade proposals to `shadow_signals.csv`. Heavy commands (`/pair test`, `/radar`, `/pair research`) spawn **non-blocking daemon threads** guarded by dedicated locks (`_PAIR_TEST_LOCK`, `_RADAR_LOCK`, `_RESEARCH_LOCK`) so the 30s watchdog is never stalled.
  2. **Every 30 seconds:**
     - Runs `tracker.reconcile_exchange_trades()` across all active `VST`/`LIVE` symbols: reconciles closed positions, promotes filled `PENDING_LIMIT` orders to `OPEN` and immediately verifies/repairs SL/TP brackets, cancels expired `PENDING_LIMIT` orders (`TTL_EXPIRED`), and runs the **2-check Bracket Watchdog** (verifying every open exchange position has live SL + TP orders; repairing or triggering `emergency_close_on_unprotected` if missing across 2 consecutive checks).
     - Runs `check_live_proximity()` alerting once if price comes within `0.2%` of SL/TP.
  3. **Every 10–15 minutes (async background):** Refreshes `intel_cache.json` via `intel_feed.py` (4 editorial RSS feeds + `cryptocurrency.cv` anonymous endpoints + macro blast-radius countdown).
  4. **Every 15m close + 3 seconds (`next_scan = (floor(now / 900) + 1) * 900 + 3`):**
     - Reconciles exchange trades, grades paper/shadow trades (including `PENDING_LIMIT` fills/expirations, `adv_sel_1b_r` / `adv_sel_3b_r`, MFE/MAE, 4h 2-axis autopsies, and per-row `time_stop_bars` / `max_bars` exits).
     - Evaluates each configured pair via its assigned strategy (`v6.1` -> `indicators.evaluate_bar`, `early_ifvg` / `squeeze_ignition` / `two_brain` -> `strategies.evaluate_early_bar`), lazily fetching `BTC-USDT` 15m klines only if `rs_btc_mode == "confirm"`.
     - On candidate signals: attaches `4h` regime context + BingX derivatives snapshot + Shadow AI Risk Governor (`ai_mult`, `ai_reason`, `spread_bps`, `funding_rate`, `mins_to_funding`), enforces global portfolio risk caps (`max_portfolio_risk_pct`, `max_total_open_positions`), and routes `SHADOW` pairs to `shadow_signals.csv` or `VST`/`LIVE` pairs to `execution.py`.
  5. **00:00 UTC Rollover:** Resets daily counters (`daily_trades`, `daily_losses`, `day_start_equity`) and dispatches Daily Heartbeat.
- **Git & `.gitignore` Hygiene:**
  - `.gitignore` excludes `.env`, `trades.csv`, `shadow_signals.csv`, `bt_cache/`, `intel_cache.json`, `macro_cache.json`, `radar_cache.json`.
  - *(Known cleanup item: ~30 local `wf_*.csv` / `sweep_*.csv` / `grid_*.json` research artifacts were committed during Branch 1 and exist on `main`; safe to untrack later with `git rm --cached`.)*
  - On the VM, apply `git update-index --skip-worktree bot_state.json config.json` after deploys if Telegram `/set` or `/pair mode` edits are used so `git pull` stays clean.

---

## 4. Complete Codebase Module Map (17 Core Modules + 5 Test Suites)

| File | Responsibility |
| :--- | :--- |
| `config.json` | Single source of truth: `pairs` registry (`SOL-USDT` in `vst`/`v6.1`, `HYPE-USDT` in `shadow`/`early_ifvg`), legacy `symbols`, `timeframes`, `risk` (including `max_portfolio_risk_pct=6.0`, `max_total_open_positions=2`, `risk_pct=3.0`, `sizing_mode="percent"`, `allow_opp_rb=false`), `strategy` (`mem_bars=0`), `regime` (`4h CHOP 0.75x`), `execution` (`CONTRACT_PRICE`, `verify_bracket_retries=3`, `emergency_close_on_unprotected=true`), `ai_governor` (`mode="shadow"`, `min_shadow_trades=30`), `shock_and_ai`, `notifications`, `api`. |
| `state_io.py` | Crash-safe persistence (`atomic_write_json`, `atomic_write_csv`, `load_json_safe`) and cross-platform OS kernel `ProcessLock` (`.bot.lock` via `fcntl.flock` / `msvcrt.locking`). |
| `bingx_api.py` | Public BingX Perpetual Swap REST client + Binance Futures backfill: `fetch_klines`, `fetch_klines_paginated` (backward `endTime` pagination on `/openApi/swap/v3/quote/klines` + `_backfill_binance_klines` from Binance `/fapi/v1/klines` past BingX's 9,600-bar cap for 180d+ history), `fetch_live_ticker`, `fetch_premium_index` (mark price, funding rate, `nextFundingTime`), `fetch_open_interest` (with rolling `oi_delta_pct`), `fetch_book_ticker` (live `spread_bps`), `fetch_universe_tickers`, and `fetch_symbol_derivatives_snapshot`. |
| `execution.py` | Authenticated BingX Swap REST client (`open-api-vst.bingx.com` / `open-api.bingx.com`): raw-query HMAC-SHA256 signing, exponential backoff retries, Isolated margin & Hedge Mode leverage enforcement, `place_bracket_order` (supports `MARKET` for `v6.1` and `LIMIT` `GTC` for `maker_retest`, inline `STOP_MARKET` omitting `"price"` + `TAKE_PROFIT` `maker_tp`, both `CONTRACT_PRICE`), post-entry `openOrders` bracket verification + standalone leg repair + emergency close, `cancel_order_by_id`, v3 balance normalization, `/panic` flatten, and `__main__` `/order/test` self-test. |
| `market_specs.py` | Contract spec loader & `validate_bingx_contract()` (validates symbols live against `/openApi/swap/v2/quote/contracts`, cleanly rejecting offline/unlisted contracts e.g. `109418`/`109419`), live commission rates (`/user/commissionRate`), and trade-window realized fees/funding (`/user/income`). |
| `indicators.py` | TradingView-matched indicators (`EMA`, `RMA`, `RSI`, `ATR`, `Choppiness`, `DMI/ADX`, `Supertrend`, `LinReg`, `PercentRank`, Pine-exact `pivot_levels`, `Anchored VWAP`), HTF alignment, volatility shock tripwire, anti-tilt, and `v6.1` `evaluate_bar()` across 9 triggers. |
| `regime.py` | Zero-lookahead closed-bar `4h` market regime classifier (`TREND` vs. `CHOP`) using `ADX(14)` (`<= 15.0`) and Kaufman `ER(12)` (`<= 0.18`) with hysteresis and `min_dwell_bars`. |
| `strategies.py` | Pluggable strategy registry (`v6.1`, `early_ifvg`, `squeeze_ignition`, `two_brain`), Playbook A (`generate_early_ifvg_signals`), Playbook B (`generate_squeeze_ignition_signals`), causal live/shadow evaluator (`evaluate_early_bar`), `check_speed_filter`, zero-lookahead `align_btc_15m_rs` (`ALT/BTC` vs. `EMA(8)`), and hard Fee-to-Risk Gate (`max_fee_to_r_pct`). |
| `intel_feed.py` | Zero-paid-API multi-source intel aggregator cached atomically to `intel_cache.json`: 4 direct editorial RSS feeds (CoinDesk, Cointelegraph, Decrypt, The Block; `<6h` deduplicated, symbol + systemic risk keyword tagged), anonymous `cryptocurrency.cv` endpoints (`/api/breaking`, `/api/fear-greed`, `/api/trending`) with RSS-only fallback, and macro shield context. |
| `ai_analyst.py` | Zero-dependency `.env` loader, ForexFactory weekly High-Impact USD macro calendar (`macro_cache.json` + `in_blast_radius` `-30m/+30m`), Gemini REST client (`gemini-3.5-flash-lite` strict JSON), legacy shock-candle classifier, **Live Shadow-Mode Risk Governor (`evaluate_risk_governor`)** with deterministic flags (`WIDE_SPREAD`, `IMMINENT_FUNDING`, `MACRO_BLAST_RADIUS`, `SYSTEMIC_NEWS_RISK`) and fail-open timeout fallback (`ai_mult = 1.0`), plus offline grid proposal helper. |
| `pair_radar.py` | Two-tier BingX universe discovery & "AI Proposes, `sweep.py` Disposes" engine: `scan_universe` (live BingX market spreads/volumes, `NON_CRYPTO_PREFIXES` filter, `MIN_ATR_TO_FEE_RATIO = 4.0`, drop-reason telemetry, Tier 1 "Hot Now" vs. Tier 2 "Evergreen Core"), `compute_pair_fingerprint`, `validate_proposed_grid` (strict schema guardrails), `propose_pair_grid`, and `check_promotion_gates` / `evaluate_proposal_gates` (all 5 hard rolling WF gates). |
| `tracker.py` | `BASE_DIR`-anchored atomic CSV ledger (`trades.csv`, `shadow_signals.csv` — **66 columns**, backward-compatible migration), `get_configured_pairs` / `get_pair_config`, `check_portfolio_risk_caps`, `open_trade_with_execution`, `PENDING_LIMIT` lifecycle (both exchange & shadow), 30s `reconcile_exchange_trades` + Bracket Watchdog, incremental grader (MFE/MAE, `adv_sel_1b_r`/`adv_sel_3b_r`, `slip_r`, 16-bar 4h counterfactual, 2-axis verdicts, per-row `time_stop_bars`), and 8-section `/autopsy` engine. |
| `main.py` | `BASE_DIR`-anchored daemon (`--once` or continuous): acquires `ProcessLock`, runs 3s Telegram poll, 30s reconciliation/watchdog/proximity loop, 10–15m async intel refresh, and 15m+3s multi-pair strategy scan dispatching `v6.1` vs. Early Catchers under global portfolio caps. |
| `telegram_bot.py` | HTML-escaped, chunk-safe Telegram control plane: `/status`, `/balance`, `/live`, `/panic`, `/config`, `/chart`, `/perf`, `/strategies`, `/autopsy` (8 sections + mode/strategy drill-downs), `/hours`, `/news`, `/last`, `/blocked`, `/macro`, `/close_paper`, `/clear`, `/pause`, `/resume`, `/help` (59 `/set` keys), plus v7 multi-pair & discovery commands: `/pairs`, `/pair add`, `/pair test` (async), `/pair mode`, `/pair research` (async), and `/radar` (async with inline `Research` / `Add to SHADOW` buttons). |
| `charting.py` | Headless `matplotlib` (`Agg`) renderer for 90-bar 15m charts, open trades, unclipped live price badge, and post-mortem exit charts. |
| `backtester.py` | Full-parity simulator across all registered strategies (`v6.1`, `early_ifvg`, `squeeze_ignition`, `two_brain`): `taker` vs. `maker_retest` (with `retest_ttl_bars`, `maker_fill_penetration_pct`, and same-bar TP suppression), `max_fee_to_r_pct` gate, True Floating Equity DD (`max_eq_dd_pct`), `adv_sel_1b_r` / `adv_sel_3b_r`, `fee_pct_of_gross`, `signal_fill_rate`, and per-brain attribution. |
| `sweep.py` | Offline research CLI (`--mode presets \| grid \| compare \| wf \| ablation`): 180d+ cached data, `--no-baseline`, `--strategy`, `--early-brain`, `--entry-mode`, rolling/anchored WF with stitched OOS PF, EqDD, adverse selection, and CSV export. |
| **Test Suites (`43` passed)** | `test_suite.py` (zero-lookahead HTF & Stage 2), `test_execution_parity.py` (Wave 1 brackets, watchdog, reconciliation, sizing, `state_io`), `test_research_and_pairs.py` (180d pagination, EqDD, adverse selection, `/autopsy`, portfolio caps, `/pair` workers), `test_early_catcher.py` (`IFVG`, `squeeze_ignition`, `maker_retest`, strict penetration, same-bar TP suppression, `two_brain`, runtime dispatcher & `PENDING_LIMIT` integration), `test_ai_risk_governor.py` (RSS/intel fallback, derivatives endpoints, governor schema/fail-open, Autopsy Section 8, grid guardrails, 5 promotion gates, `/radar` tiers & locks). |

---

## 5. BingX Execution, Bracket Safety & Reconciliation Architecture

### 5.1 Protocol & Precision Invariants
- **Position Mode:** **Hedge Mode** (`positionSide`: `LONG`/`SHORT`; `BUY` opens `LONG` / closes `SHORT`, `SELL` opens `SHORT` / closes `LONG`). Same-side pyramiding is blocked in execution mode so BingX never merges separate CSV rows.
- **Signing:** Parameters sorted alphabetically with `recvWindow=5000` and ms `timestamp`. HMAC-SHA256 signs the **raw unencoded** `key=value&...` string; HTTP sends `urlencode(sorted_items)`.
- **Contract Precision:** Cached via `/openApi/swap/v2/quote/contracts` (`SOL-USDT`: `price_prec=3`, `qty_prec=2`, `min_qty=0.04`). Quantities always floor-rounded (`_round_floor`).

### 5.2 Validated Bracket Payload Rules (Live-Verified on BingX VST `/order/test`)
- **`stopLoss` JSON:** `{"type": "STOP_MARKET", "stopPrice": <sl>, "workingType": "CONTRACT_PRICE"}` — **MUST omit `"price"`** (BingX rejects `STOP_MARKET` with `"price"`).
- **`takeProfit` JSON (`maker_tp=true`):** `{"type": "TAKE_PROFIT", "stopPrice": <tp>, "workingType": "CONTRACT_PRICE", "price": <tp>}` (`0.02%` maker fee target). Uses `TAKE_PROFIT_MARKET` without `"price"` if `maker_tp=false`.
- **Entry Order Types:**
  - `v6.1` (`entry_mode="taker"`): `type="MARKET"` + inline `stopLoss`/`takeProfit`.
  - Early Catchers (`entry_mode="maker_retest"`): `type="LIMIT"`, `price=<limit_px>`, `timeInForce="GTC"` + inline `stopLoss`/`takeProfit` (starts as `PENDING_LIMIT` in `trades.csv`).
- **Post-Entry Verification & 30s Watchdog:**
  1. Immediately after fill (or `PENDING_LIMIT` -> `OPEN` promotion), queries `get_open_orders` up to `verify_bracket_retries=3` times to capture exact numeric `sl_order_id` and `tp_order_id`.
  2. If either leg is missing, attempts standalone conditional order placement.
  3. If `sl_order_id` still cannot be confirmed and `emergency_close_on_unprotected=true`, immediately market-closes the naked position and alerts Telegram.
  4. Every 30s, the Bracket Watchdog re-verifies every open position (skipping unfilled `PENDING_LIMIT` orders); two consecutive missing-SL checks trigger automatic repair or emergency close.

### 5.3 Trade & Telemetry Ledger Schema (`trades.csv` / `shadow_signals.csv` — 66 Columns)
Extends the legacy 48-column 2-axis autopsy schema (backward-compatible auto-migration) with 18 v7 columns:
- **Wave 1 Execution Audit (3):** `sl_order_id`, `tp_order_id`, `entry_wall_ts_ms`
- **Branch 1 Regime, Adverse Selection & Slippage (7):** `regime_4h`, `adx_4h`, `er_4h`, `adv_sel_1b_r`, `adv_sel_3b_r`, `planned_exit`, `slip_r`
- **Branch 3 AI Governor & Derivatives Context (5):** `ai_mult`, `ai_reason`, `spread_bps`, `funding_rate`, `mins_to_funding`
- **v7 Early Catcher Lifecycle (3):** `entry_mode`, `retest_ttl_bars`, `time_stop_bars`

**`/autopsy` Report (8 Compact Sections):**
1. Setup Verdicts (Axis 1: Strategy Call Quality)
2. Exit Verdicts (Axis 2: Bot vs. Manual Execution)
3. Bot vs. Manual R Split
4. Excursion Profile & Wins vs. Wrong-Call Entry Regimes
5. **By `4h` Regime** (`TREND` vs. `CHOP`)
6. **Slippage Audit** (avg/worst `slip_r`, overshoots `> 0.25R`)
7. **Post-Fill Adverse Selection** (`adv_sel_1b_r` / `adv_sel_3b_r` by winners vs. losers & trigger)
8. **AI Risk Governor Shadow Scorecard** (`Raw PF/Net$/DD` vs. `AI-Governed Simulated PF/Net$/DD`, printing `READY FOR LIVE VETO` only once `N >= 30` and `AI PF > Raw PF`)

---

## 6. Strategy Specifications

### 6.1 Strategy A: `v6.1` (`SOL-USDT` — Active `VST`)
- **Enabled Triggers (6/9):** `PB` (EMA21 pullback), `BO` (50-bar breakout), `ST` (Supertrend 3.0/10 flip), `MC` (MACD zero-side cross), `RB` (sweep + pivot break + EMA21 cross, `0.5x`), `SW` (1.5 ATR wick + 2.5x vol liquidity sweep, `0.5x`, exempt from `atr_rank_hi`). Disabled: `RV`, `SQ`, `AV`.
- **Locked `v6.1` Parameters:** `mem_bars = 0` (eliminated stale delayed triggers), `allow_opp_rb = false`, `min_score = 6`, `mtf_mode = "Strict"` (`1h` & `4h`), `atr_rank` in `[5.0, 95.0]`, `chop_max = 0.0` (off), `stop_mode = "Swing"` (`10`-bar swing `+/- 0.2 ATR`, clamped `1.0..3.0 ATR`, `max_stop_pct = 2.0%`), `exit_mode = "Fixed R:R"`, `rr_fixed = 2.0`, `maker_tp = true`, `be_at_r = 0.0`, `max_bars = 96` (24h).
- **Sizing Formula:** `sizing_mode = "percent"`, `risk_pct = 3.0`, `anti_tilt = true` (`0.5x` after 2 losses), `4h CHOP` `chop_risk_mult = 0.75` (`ADX <= 15.0` & `ER <= 0.18`):
  $$\text{qty} = \min\left(\frac{\text{equity} \times (\text{risk\_pct}/100)}{\text{stop\_dist}},\; \frac{\text{eff\_margin\_usd} \times \text{leverage}}{\text{entry\_price}}\right) \times \text{rev\_mult} \times \text{tilt\_mult} \times \text{regime\_risk\_mult}$$

### 6.2 Strategy B: `early_ifvg` (`HYPE-USDT` — Active `SHADOW`, 30–90 Min Sprints)
- **Trigger:** Rolling `16`-bar (`4h`) swing high/low sweep -> 3-candle `15m` FVG (`>= 0.25 * ATR`) -> decisive inversion close back through the opposite edge of that FVG within `invert_window = 3` bars (`body / range >= 0.45`).
- **Execution & Risk:** `entry_mode = "maker_retest"` (limit at inverted FVG edge, `retest_ttl_bars = 2`, same-bar TP disallowed), SL behind sweep extreme `+ 0.15 * ATR`, `rr_fixed = 1.6`, hard `time_stop_bars = 6` (`90m`), `max_fee_to_r_pct = 0.10`, `risk_pct = 3.0`.
- **HYPE-Specific Market Detail:** BingX settles `HYPE-USDT` funding every **4 hours** (vs. 8h on `BTC`/`ETH`/`SOL`), handled automatically via `fetch_premium_index` (`nextFundingTime`).

### 6.3 Strategy C: `squeeze_ignition` (Registered — Candidate for `ETH-USDT` / Breakout Alts)
- **Trigger:** `>= 6` compressed `15m` bars (`ATR rank <= 25` or BB inside KC) -> breakout close outside box with `vol >= 1.8x SMA20` and `body / range >= 0.50`.
- **Execution & Risk:** **Must use `entry_mode = "taker"`** (breakouts that pull back to fill maker limits are disproportionately failed breakouts). SL at box midpoint/edge `+ 0.10 * ATR`, `rr_fixed = 1.8`, `time_stop_bars = 6`, `max_fee_to_r_pct = 0.10`.

---

## 7. Intelligence Layer, Two-Tier `/radar` & Promotion Gates

### 7.1 Multi-Source Intel & Derivatives Feeds (Zero Paid APIs)
- **RSS (`intel_feed.py`):** CoinDesk, Cointelegraph, Decrypt, The Block (`<6h`, title/URL deduplicated, tagged by active tickers + systemic keywords: `hack`, `exploit`, `halt`, `outage`, `SEC`, `ETF`, `depeg`, `delist`, `unlock`, `liquidation`).
- **Anonymous Crypto Aggregator:** `cryptocurrency.cv` (`/api/breaking`, `/api/fear-greed`, `/api/trending`), auto-degrading to RSS-only on timeout/rate-limit.
- **Macro Shield:** ForexFactory weekly USD High-Impact events (`FOMC`, `CPI`, `NFP`, `PCE`) with `in_blast_radius` (`-30m` to `+30m`).
- **BingX Derivatives (`bingx_api.py`):** `/premiumIndex` (`mins_to_funding`), `/openInterest` (`oi_delta_pct`), `/bookTicker` (`spread_bps`), and full-universe `/ticker`.

### 7.2 Two-Tier Pair Discovery (`/radar` via `pair_radar.py`)
Scans the entire ~898-contract BingX live market universe, excludes `NON_CRYPTO_PREFIXES` (`NCCO`, `NCFX`, `NCIDX`, `NCSI`, `NCSK`, `XAU`, `XAG`, `EUR`, `GBP`, `JPY`, `USDC`, `FDUSD`, `USDE`, `DAI`, `TUSD`), enforces `ATR/Fee >= 4.0`, and reports exact drop counters:
- **Tier 1 — Hot Now (Rotational, 7d/30d):** `Vol24h >= $15M`, `spread < 8 bps`, excludes `BTC-USDT`/`ETH-USDT`, ranked on `7d |RS|` + `ATR/Fee` + `4h ADX` + intel mentions.
- **Tier 2 — Evergreen Core (Structural, 30d/180d):** `Vol24h >= $50M`, `spread < 4 bps`, ranked on `log10(vol)` + tight spread + steady 30d `ATR/Fee` minus 7d spike penalty (`> 1.20x`).

### 7.3 Five Hard Mechanical Promotion Gates (`pair_radar.py` + `sweep.py`)
Every AI-proposed `grid_<SYMBOL>.json` (`<= 20` combos, `risk_pct <= 3.0`, `max_fee_to_r_pct <= 0.12`, no martingale, registered strategies only) must pass **all 5** on 180d 5-window rolling WF (`--no-baseline`) before saving to `configs/proposed_<SYMBOL>.json`:
1. **Stitched OOS PF:** `>= 1.25`
2. **Window Consistency:** `>= 4/5` profitable windows (or `3/5` with min window PF `>= 0.70`)
3. **Worst-Window Floating EqDD (`max_eq_dd_pct`):** `<= 25%`
4. **Minimum OOS Trades:** `>= 40` (`>= 25` on 60–90d Tier 1 Hot Now shadow track)
5. **Fee Efficiency:** Total fees `< 35%` of gross pre-fee profit

*(Passing proposals may only enter **`SHADOW`** mode first; promotion to `VST`/`LIVE` always requires manual user action via Telegram.)*

---

## 8. Verified 180-Day Benchmarks & Disproved Experiments (Do Not Re-Open)

### 8.1 180-Day 5-Window Rolling Walk-Forward Benchmarks (`17,530` 15m bars / `113` OOS days)

| Symbol | Strategy / Mode | OOS N | Fill% | Stitched OOS PF | ExpR | OOS Net$ | Win | Worst EqDD% | Fee% Gross / Notes |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`HYPE-USDT`** | **`early_ifvg` (`maker_retest`, `0.00%` pen)** | **83** | **65.9%** | **1.65** | **+0.155R** | **+$23.47** | **4/5** | **16.0%** | **13.8%** (`Adv1b/3b +0.07/+0.16R`) — **PASSES ALL 5 GATES** |
| **`HYPE-USDT`** | **`early_ifvg` (`maker_retest`, `0.05%` pen)** | **76** | **59.4%** | **1.37** | **+0.064R** | **+$13.07** | **4/5** | **21.6%** | **14.6%** (strict fill, no same-bar TP) — **STILL PASSES ALL 5 GATES** |
| `HYPE-USDT` | `early_ifvg` (`maker_retest`, `0.10%` pen) | 65 | 50.4% | 1.19 | +0.008R | +$5.83 | 4/5 | 21.6% | 15.4% (smooth degradation curve) |
| **`SOL-USDT`** | **Standalone `v6.1`** | **191** | **100%** | **1.13** | **+0.168R** | **+$14.84** | **3/5** | **18.7%** | Full 180d: `+$38.69` gross, `$28.99` fees (75% fee drag), EqDD `40.6%` |
| `ETH-USDT` | `squeeze_ignition` (`taker`) | 78 | 100% | 1.18 | +0.076R | +$5.83 | 4/5 | 10.5% | 25.4% — closest secondary candidate (just under `1.25` PF gate) |
| `BTC-USDT` | Standalone `v6.1` | 162 | 100% | 0.89 | -0.162R | -$9.71 | 3/5 | 23.8% | Full 180d profitable pre-fee (`+$8.39`), killed by `$22.71` fees |
| `ETH-USDT` | Standalone `v6.1` | 178 | 100% | 0.75 | -0.155R | -$26.02 | 1/5 | 29.4% | Fails (`+$2.55` pre-fee, `$22.61` fees) |
| `HYPE-USDT` | Standalone `v6.1` | 167 | 100% | 0.69 | -0.131R | -$31.71 | 1/5 | 32.1% | Fails (`Adv1b -0.047R`, tight stops wicked out) |

### 8.2 Key Structural Discoveries & Disproved Hypotheses (Do Not Re-Open)
1. **One Matched Strategy Per Pair Beats `two_brain`:** `two_brain` (`v6.1` in `4h TREND` + Early Catcher in `4h CHOP`) lost on all 4 symbols (`SOL 0.90`, `HYPE 0.95`, `ETH 0.95`, `BTC 0.94`). On `SOL-USDT`, restricting `v6.1` to `4h TREND` dropped it to `68` trades / `PF 0.85` (`-$8.26`) — proving `v6.1` generates most of its SOL alpha launching *early out of `4h CHOP`* before lagging `4h` indicators flip.
2. **Microstructure Entry Split:** Mean-reversion/sweep strategies (`early_ifvg`) thrive on `maker_retest` (HYPE `PF 1.03 -> 1.65`, flipping `Adv1b` from `-0.00R` to `+0.07R`). Breakout strategies (`squeeze_ignition`) **hate** `maker_retest` (ETH collapsed from `PF 1.18` taker to `PF 0.71` maker at `45.6%` fills due to adverse selection on failed breakouts).
3. **Filter Over-Stacking Hurts Edge:** Stacking `ALT/BTC RS` and `4h CHOP` filters on top of `HYPE-USDT` `early_ifvg` cut OOS net profit from `+$23.47` (`PF 1.65`) down to `+$7.80` (`PF 1.42`).
4. **ATR/Fee Ratio Drives 15m Viability:** Pairs with `ATR/Fee >= 9` (like `HYPE-USDT` at `9.32`, `ZEC-USDT` at `13.15`, `STRK-USDT` at `19.66`) overcome `0.04%–0.07%` perp fees cleanly; lower-vol majors (`BTC 6.69`, `SOL 6.98`) bleed heavily to frequent taker entries.
5. **Earlier Disproved `v5.3`/`v6.0` Tweaks:** `ATR` stops (`1.3x–1.8x`), binary `chop_max` (`50–61.8`), `max_bars = 32/48` on `v6.1`, `exit_mode = Scaled`, `be_at_r = 1.0`, `MTF Dynamic/Moderate`, `min_score = 7`, martingale grids (53% floating EqDD hidden behind 2.8% balance DD; 20/22 standard accounts blown), and retail options spread-scalping (incompatible with tight-spread crypto perp fees).

---

## 9. Hardening Audit Log (Invariants #1–#30 — Keep Intact)

- **#1–#20 (Legacy v5.3–v6.0 Invariants):** Pine-exact pivots (`>=` left / `>` right); `SW` `atr_rank_hi` exemption & `1.25x` stop cap; `last_shock_bar_ts` & `ai_fired_bar` dedupe; incremental `last_graded_ts` & immutable `init_sl`; bounded 16-bar autopsy window & `signal_id` dedupe; shadow `ctx` preservation; exact `linreg_slope` & `shock_pause_bars` backtester parity; `gemini-3.5-flash-lite` + `.env` pre-import load; HTML escaping + 3,900-char chunking; BingX raw-query HMAC-SHA256 + `recvWindow=5000`; v3 balance & `closeAllPositions`; Hedge Mode single-side protection; `BASE_DIR` path anchoring; `TIME_STOP` `status_override` + `0.5s` settle; newest-first `positionHistory` sort; manual verdict sensitivity; mode-isolated diagnostics; `--min-oos-trades` anti-PF99 guard; zero-lookahead closed-bar HTF alignment.
- **#21 Atomic I/O & Kernel Lock (`state_io.py`):** All runtime JSON/CSV writes use `fsync` + `os.replace`; `.bot.lock` uses kernel `fcntl.flock` / `msvcrt.locking`.
- **#22 Bracket Payload Parity (`execution.py`):** `STOP_MARKET` strictly omits `"price"`; `TAKE_PROFIT` includes `"price"` when `maker_tp=true`; both legs use `CONTRACT_PRICE`.
- **#23 Post-Entry Verification & 30s Watchdog (`execution.py`, `tracker.py`):** Every open exchange position must have verified numeric `sl_order_id` and `tp_order_id`, with automated repair and `emergency_close_on_unprotected=true` fail-safe; unfilled `PENDING_LIMIT` orders are skipped by the watchdog until filled.
- **#24 Live/Backtest Sizing Parity (`main.py`, `tracker.py`, `indicators.py`):** Live `v6.1` uses `sizing_mode="percent"`, `risk_pct=3.0`, `mem_bars=0`, `allow_opp_rb=false`, and active `4h CHOP 0.75x` sizing.
- **#25 Global Portfolio Caps (`tracker.py`, `main.py`, `telegram_bot.py`):** `max_portfolio_risk_pct=6.0` and `max_total_open_positions=2` enforced across all active symbols before any exchange entry.
- **#26 Strict Maker-Retest Simulation (`backtester.py`, `tracker.py`):** Same-bar TP and `be_at_r` are strictly disabled on the fill bar while same-bar SL remains active.
- **#27 Non-Blocking Telegram Workers (`telegram_bot.py`):** `/pair test`, `/radar`, and `/pair research` run inside locked daemon threads so the 30s watchdog loop never blocks.
- **#28 Fail-Open Shadow AI Governor (`ai_analyst.py`, `main.py`):** Always defaults to `ai_mult=1.0` on timeout/schema error; `mode="shadow"` never alters live sizing until `N >= 30` and `AI PF > Raw PF`.
- **#29 Bounded Proposal Schema (`pair_radar.py`):** Hard validator blocks `> 20` combos, `risk_pct > 3.0`, `max_fee_to_r_pct > 0.12`, martingale keys, or unregistered strategies.
- **#30 Non-Crypto & Fee-Toxic Radar Exclusion (`pair_radar.py`):** Rejects TradFi/FX/commodity/stablecoin contracts (`NCCO*`, `NCFX*`, `NCIDX*`, `NCSI*`, `NCSK*`, `XAU*`, `USDC*`, etc.) and requires `ATR/Fee >= 4.0`.

---

## 10. Known Minor Items & Next Roadmap

### Known Open Items (Non-Blocking for Current Soak)
1. **Verify `HYPE-USDT` `LIMIT` + inline brackets on live `/order/test` (and evaluate `PostOnly` vs. `GTC` + live 6-bar `TIME_STOP`)** before ever flipping `HYPE-USDT` from `SHADOW` to `VST`.
2. **Cosmetic & Minor Hygiene:** Update `main.py` boot banner from `v6.0` -> `v7.0`; lowercase `make_client_order_id()` output to match BingX server response; optionally untrack committed `wf_*.csv`/`sweep_*.csv` research files from `main`; re-enable `git update-index --skip-worktree` on VM `bot_state.json`/`config.json` if needed.
3. **Deferred v7.1 Enhancements (Post-Soak):** Automated weekly scheduled `/radar` + meta-researcher digest, Tier 1 auto-demotion alerts when rolling shadow PF `< 0.9`, and optional token-unlock supply-shock feed.

### Immediate Operational Sequence (Dec 26 – Jan 2+)
1. **Verify First Live `SOL-USDT` VST Trade:** Confirm `sl_order_id`/`tp_order_id` populate in `trades.csv`, match `get_open_orders()`, and size to `3.0%` (`~$1.29` in `TREND` / `~$0.97` in `CHOP`).
2. **Monitor `HYPE-USDT` `SHADOW` Parity (2–3 Days):** Confirm `early_ifvg` signals, `PENDING_LIMIT` fills/expirations, and 6-bar `TIME_STOP`s run cleanly on live candles -> run `/order/test` for `HYPE-USDT` `LIMIT` -> promote via `/pair mode HYPE-USDT vst`.
3. **Score Shadow AI Risk Governor (`>= 30` Closed Trades):** Inspect `/autopsy` Section 8; enable active veto (`mode: "live"`) only if `AI-Governed PF > Raw PF`.
4. **Expand Watchlist via `/radar` -> `/pair research`:** Test high-`ATR/Fee` rotational leaders (e.g., `ZEC-USDT`, `STRK-USDT`) through the 5 mechanical gates before adding any new symbol to `SHADOW`.
5. **Pre-Live Real USDT Gate:** Dedicated IP-whitelisted `BINGX_LIVE_API_KEY` (withdrawals disabled), archive VST `trades.csv`, sync real equity, keep `risk_pct <= 2.0%–3.0%` and `max_portfolio_risk_pct <= 5.0%–6.0%`.