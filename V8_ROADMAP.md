# V8 Roadmap — Pod-Isolated Multi-Pair Architecture

> Blueprint for evolving `sol-usd` beyond **v7.4** while preserving every invariant in `ARCHITECTURE.md`
> (atomic `state_io` writes, zero-lookahead HTF alignment, strict-fill maker testing, non-blocking Telegram workers,
> and "AI Proposes, Mechanical Disposes").

## Completed Foundation (v7.4)
- **Git-safe live config:** `config.json` untracked + gitignored, bootstrapped and forward-merged from `config.example.json` via `state_io.load_and_merge_config()`.
- **Instant rollback:** Automatic pre-mutation snapshots (`config_backups/`, capped at latest 5) + Telegram `/undo`.
- **Pod-level state isolation:** Per-pair `consecutive_losses`, `anti_tilt_active`, `last_exit_ts`, `last_exit_side`, `last_was_loss`, `losses_today`, `trigger_mem`, `regime_state`, `regime_risk_mult`, and `last_scanned_bar_ts` stored strictly inside `bot_state.json -> pair_states[SYMBOL]`.
- **Single source of truth:** `tracker.get_configured_pairs(config)` (`config.json -> pairs`) with `"market"` (`"perp"`/`"spot"`) and `"exec_tf"` (`"15m"`/`"1h"`) metadata.
- **Deterministic entries:** Legacy Layer-3 AI shock entry proposals gated off behind `shock_and_ai.ai_shock_entries = false`.
- **Multi-pair UX & diagnostics:** Tiered `/status` + `/status <SYM>`, dynamic symbol + `IFVG`/`SQZ` filters in `/perf`, `/strategies`, `/autopsy`, `/hours`, grouped `00:00 UTC` Daily Heartbeat, and async `/replay <TRADE_ID>`.
- **Fail-safe kline fetching:** Bounded `code=109500` backoff retries in `bingx_api.fetch_klines()` and HTF fail-safe bar skips in `main.py` without marking bars scanned prematurely.

## Planned V8 Milestones

### V8.0 — 365-Day Multi-TF Research & Decorrelated Engine #2
- Extend `sweep.py` / `bingx_api.py` historical backfill validation to **365d** so `1h` trend/squeeze strategies (`SOL-USDT 1h v6.1`, `TAO-USDT 1h v6.1`, `LINK-USDT 1h squeeze_ignition`) clear statistical sample-size gates (`N >= 40` OOS).
- Add correlation-aware portfolio heat checks (prevent simultaneous full-size correlated longs across high-beta alts).

### V8.1 — Venue & Market Adapter Layer (`market: "perp" | "spot"`)
- Formalize adapter interface in `execution.py` keyed on `pairs[SYMBOL].market` so Spot accumulation or hedged perp/spot pods share the same ledger, reconciliation, and risk governor without leaking perp-only flags.

### V8.2 — Automated Shadow Scoring & Live AI Governor Gate
- Scheduled weekly `/radar` + shadow pod digest reporting rolling PF, EqDD, adverse selection, and `Fee%` of gross per pod.
- Auto-recommend demotion when rolling shadow PF drops below threshold (`< 0.90` over `N >= 25`).
- Graduate `ai_governor.mode` from `"shadow"` -> `"live"` only after clearing the hard readiness gate (`N >= 30` closed trades AND `AI-Governed PF > Raw PF`).

### V8.3 — Real-USDT Production Gate
- Dedicated IP-whitelisted live API credentials (withdrawals disabled).
- Clean archive of VST ledger, strict per-pod `risk_pct <= 2.0%` and global `max_portfolio_risk_pct <= 5.0%–6.0%`.
