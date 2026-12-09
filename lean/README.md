# LEAN Migration Scaffold

This directory is the landing zone for the future LEAN-based backtesting engine.

What exists today:
- `algorithms/hydra_v6.py`: first-pass port target for the Hydra V6 state machine
- `projects/smoke/`: minimal smoke-test project proving the local LEAN runtime works
- `backtesting/backends/lean.py`: executable backend which shells out to the LEAN CLI

What does not exist yet:
- local market data in LEAN `Data/` format for real strategy runs
- automated Streamlit UI selection for the LEAN backend
- option strategy ports (`wheel`, `pmcc`, `put_credit_spread`)

What has been validated:
- LEAN CLI is installed in the repo virtual environment
- the Docker engine can run LEAN locally
- the smoke project runs end-to-end and produces result JSON
- the service-layer backend can call LEAN and report strategy/data readiness failures clearly

Why this scaffold exists:
- The current app and CLI now talk to `backtesting.service.run_backtest()`
- That service can keep using the legacy engine until LEAN is installed
- Once the LEAN data bridge is ready, we only need to swap the execution backend instead of rewriting the UI again

Migration order:
1. Convert the existing cached ETF history into LEAN `Data/` format and re-run `hydra_v6`.
2. Port `wheel` to validate assignment and covered-call lifecycle.
3. Port `pmcc` and `put_credit_spread` last, because multi-leg option logic is the hardest part.
