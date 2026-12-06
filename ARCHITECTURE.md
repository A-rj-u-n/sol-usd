# SOL MTF Scanner — Architecture & Rules

## Core Principles
1. **Human-in-the-Loop Only:** The core bot strictly scans, alerts via Telegram, and tracks outcomes. It never places live trades. (Any future auto-execution will live in an isolated `demo_executor.py` pointed strictly at a BingX VST demo account.)
2. **Closed-Loop Signal Logging:** Every generated signal is appended to `trades.csv` with `status=OPEN` and automatically graded on subsequent runs (`TP_HIT`, `SL_HIT`, or `TIME_STOP`) so parameters can be tuned using real forward-tested data.
3. **Config-Driven:** All tunable parameters live in `config.json`—never hardcoded inside strategy logic.
4. **Shared Math:** `indicators.py` is pure calculation with no API or Telegram dependencies, so live scanning and future local backtesting use the exact same math.

## File Map
| File | Responsibility |
| :--- | :--- |
| `ARCHITECTURE.md` | Project rules, file map, data flow, and changelog |
| `config.json` | Tunable settings (symbols, risk, leverage, cooldown, min score, RR) |
| `bot_state.json` | Runtime state (daily alert count, last alert timestamp per symbol) |
| `trades.csv` | Historical signal & outcome log for performance analysis |
| `bingx_api.py` | BingX REST klines fetcher with retry/backoff (and future funding/OI) |
| `indicators.py` | EMA, RSI, ATR, and MTF confluence engine |
| `tracker.py` | Appends new signals to `trades.csv` and grades open signals |
| `telegram_bot.py` | HTML-formatted alerts (tap-to-copy prices) and Telegram API sender |
| `main.py` | Entry point: grade open trades → run MTF scan → log/alert → save state |

## Execution Flow (15m Cycle)
1. Triggered at `:01, :16, :31, :46` via `cron-job.org` → GitHub Actions `workflow_dispatch` (future: 24/7 Oracle Cloud VPS).
2. Load `config.json` and `bot_state.json`.
3. Fetch closed candles (`15m`, `1h`, `4h`) from BingX.
4. `tracker.py` grades any `OPEN` rows in `trades.csv` against the latest closed `15m` candle (`high`/`low` vs `tp`/`sl`, plus 24h time stop).
5. `indicators.py` evaluates MTF confluence on closed candles.
6. If a valid signal triggers (and passes daily limit + cooldown):
   - Append signal to `trades.csv`
   - Send HTML alert via `telegram_bot.py`
   - Update `bot_state.json`

## `trades.csv` Schema
`signal_id,timestamp_utc,symbol,side,trigger,score,entry,sl,tp,sl_pct,tp_pct,qty,status,exit_price,exit_time_utc,r_multiple`

## Changelog
- **v1.0:** Single-file `sol_usd.py` live on GitHub Actions + `cron-job.org` with HTML Telegram alerts and 4-attempt API retry.
- **v2.0 (In Progress):** Modular refactor on `refactor` branch with `config.json` and automated `trades.csv` outcome tracking.

## Deployment & Runtime Architecture

### 1. Hosting Environment
* **Platform:** Oracle Cloud Infrastructure (OCI) Ubuntu VM (Always Free tier).
* **Resources:** 1 GB RAM + 2 GB swap file (typical bot footprint: ~50 MB RAM, 0 B swap).
* **Python Runtime:** Isolated virtual environment at `~/sol-usd/.venv`.
* **GitHub Actions:** Disabled to prevent duplicate alerts and Telegram `409 Conflict` polling errors.

---

### 2. Process Management (`systemd`)
The bot runs 24/7 in the background as a managed `systemd` service (`/etc/systemd/system/sol-bot.service`), configured to auto-restart on crash or VM reboot.

* **Service Name:** `sol-bot`
* **Entry Point:** `~/sol-usd/.venv/bin/python ~/sol-usd/main.py`
* **Environment Injection:** Loads credentials automatically via `EnvironmentFile=/home/ubuntu/sol-usd/.env`.

---

### 3. Secrets & Configuration (`.env`)
Credentials are stored locally on the VM (never committed to GitHub) at `~/sol-usd/.env` with restricted permissions (`chmod 600`):

```env
TELEGRAM_TOKEN=<bot_token_from_botfather>
TELEGRAM_CHAT_ID=<numeric_chat_id>
