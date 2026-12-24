# MT5 automated execution and live-account safety

## Current bridge contract

The FastAPI brain exposes `POST /api/bridge/signal`. The bridge must send its latest account mode (`DEMO` or `REAL`) in the JSON body, or send a fresh `/api/bridge/heartbeat` first so the server can use the last reported mode.

The signal response now includes:

- `action`: `BUY`, `SELL`, or `HOLD`
- `executionAllowed`: whether the server's account-mode safety gate permits execution
- `executionGate`: machine-readable reason when execution is blocked
- `accountMode`: the account mode used for the decision
- SL/TP distances, risk plan, lot estimate, and trailing parameters

A bridge/EA must treat `executionAllowed=false` or `action=HOLD` as a hard no-trade instruction. It must never infer permission from the presence of a BUY/SELL signal alone.

## Live trading is locked by default

The default configuration is intentionally fail-closed:

- `demo_only_safety=true`
- `real_trading_enabled=false`

For a live account, all of the following are required simultaneously:

1. Set `demo_only_safety=false` and `real_trading_enabled=true` in the local `config.json`.
2. Set environment variable `MT5_REAL_TRADING_ENABLED=1`.
3. Set `MT5_REAL_TRADING_ACK=I_UNDERSTAND_LIVE_RISK`.
4. Configure a non-empty, high-entropy `MT5_BRIDGE_TOKEN`; the EA must send it in the `x-bridge-token` header.
5. The server must have received an MT5 heartbeat within the previous 15 seconds reporting `accountMode=REAL`.

If any condition is missing, the signal is changed to `HOLD`. Do not store the bridge token in source control or expose it in browser code, URLs, logs, or screenshots.

## Required EA behaviour before enabling a live account

The EA must independently enforce the following safeguards:

- Validate symbol, account currency, contract size, tick size/value, volume min/max/step, stops level, freeze level, and free margin from the connected broker. Do not assume every broker's XAUUSD contract is identical.
- Calculate volume from the actual tick value and the distance to the server-approved SL, then round DOWN to the broker's volume step. Reject the order if the calculated risk cannot be respected at the minimum lot.
- Reject stale signals, duplicate signal IDs, invalid prices, excessive spread, invalid SL/TP, and any order that would breach daily-loss, total-exposure, or drawdown caps.
- Use a unique magic number and persist processed signal IDs so reconnects/retries cannot duplicate orders.
- Confirm every trade operation using the MT5 trade result and report retcode, ticket, actual fill price, actual volume, and final SL/TP.
- Manage only positions belonging to this EA/magic number. Never close or modify unrelated manual trades.
- Only move SL in the protective direction. Never widen an existing stop to increase risk. Respect broker stop/freeze levels and retry safely after requotes.
- On disconnect, stale heartbeat, server error, or invalid response: do not open new trades. Existing broker-side SL/TP must remain in place.
- A model promotion must not silently change the rules for an already-open live position.

## Important integration limitation

The repository currently contains the Python brain and HTTP bridge endpoints, but no MetaTrader `.mq5` Expert Advisor source file. Therefore the Python-side lock is implemented, but the EA's order placement, close/modify operations, idempotency, broker-specific volume calculation, and handling of `executionAllowed` cannot yet be verified from this repository.

Do not enable live trading until the exact EA source used by the terminal has been added and reviewed, and the full flow has passed Strategy Tester and demo-account tests. The first live rollout should use the smallest broker-allowed size and a separately limited allocation.

## EA review findings (uploaded v5.00 source)

The supplied `XAUUSD_AI_Bridge.mq5` already contains order entry, ticket-scoped close/modify operations, broker SL/TP placement, profit-lock/trailing logic, heartbeat telemetry, and closed-deal reporting.

A reviewed v5.10 working copy adds:
- explicit terminal-side live-account switches and acknowledgement, disabled by default;
- a fail-closed requirement for the server's `executionAllowed=true` response;
- local lot recalculation capped by the terminal's risk budget;
- volume rounding down, rejecting trades when the minimum broker volume would exceed the calculated risk;
- trade-result retcode validation before reporting an order as accepted.

This reviewed copy still requires compilation in MetaEditor, Strategy Tester runs, and demo-account verification. It is not approved for live use merely because the source edits are present.
