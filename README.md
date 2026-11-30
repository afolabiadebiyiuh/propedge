# PropEdge

**Data-driven risk assessment for funded trading challenges.**

PropEdge turns a trader's own history into a decision: is the edge statistically real,
what risk per trade gives the best odds, and what will getting funded actually cost?
It only serves traders who can prove an edge, then stops them from failing on bad sizing.

> The bundled `data/sample_trades.csv` is **made-up demo data**, not real performance.

## Features
| | |
|---|---|
| **Eligibility gate** | 100+ trades, 3+ years, 95% CI expectancy > 0, consistent years, no single lucky year. Verified exports get full confidence; backtests are labeled lower confidence. |
| **Readiness score** | 0–100 from evidence, edge, consistency and resilience → Beginner / Intermediate / Advanced. |
| **Challenge simulator** | 10,000-run Monte Carlo (bootstrap of your own R results) against static or trailing drawdown rules. Compares risk levels plus the Golden Bullet plan on pass rate, breach rate, time to pass and **expected cost per funded account**. |
| **Execution quality** | Slippage and latency by platform, converted into R lost per trade and per year. |
| **Discipline check** | Flags trades outside your time window or beyond your daily limit. |
| **Risk Analyst Agent** | Claude with tool calling orchestrates the engine: it decides which analyses to run, reads the results, and proposes a plan that is only saved after **human approval**. |

## Architecture
```
CSV / MT5 export ─► ingest.py (clean, R after costs) ─► SQLite / DataFrame
                                                          │
     metrics.py · eligibility.py · readiness.py · simulator.py · execution.py · rules.py
                       (deterministic engine — all numbers come from here)
                                                          │
            agent.py (Claude tool calling, human approval) │ app.py (Streamlit dashboard)
```

## Setup (macOS)
```bash
cd propedge
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

## Run the dashboard
```bash
export ANTHROPIC_API_KEY=sk-ant-...      # optional: only needed for the agent tab
streamlit run app.py
```
Opens at http://localhost:8501. Upload a CSV in the sidebar or explore the demo data.

## Command line
```bash
python3 -m propedge.ingest data/sample_trades.csv --name "Demo" --source backtest
python3 -m propedge.metrics
python3 -m propedge.eligibility --dataset 1
python3 -m propedge.simulator --dataset 1 --target 8 --max-dd 7 --fee 540
python3 -m pytest -q tests
```

## CSV format
Needs a **symbol** and a **date** column, plus one way to compute R:
1. an `R` column, or
2. `profit` + `risk` (commission/swap included if present), or
3. `entry`, `exit`, `SL` and `direction` (buy/sell)

Optional: `platform`, `slippage` (pips, + = worse fill), `latency` (ms), `setup`.
Common column names (Pair, Date, Side, P/L, S/L, Lots...) are recognized automatically.

## Deploy (free)
Push to GitHub → share.streamlit.io → New app → `app.py`.
Add `ANTHROPIC_API_KEY` under the app's **Settings → Secrets**.
