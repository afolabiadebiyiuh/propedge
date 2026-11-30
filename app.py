"""PropEdge dashboard.   Run:  streamlit run app.py"""
import os
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from propedge import eligibility, execution, metrics, readiness, rules, simulator
from propedge.ingest import clean

SAMPLE = Path(__file__).parent / "data" / "sample_trades.csv"
ACCENT = "#22c55e"

st.set_page_config(page_title="PropEdge", page_icon="📈", layout="wide")


# ---------------- data ----------------
@st.cache_data
def load_csv(file) -> pd.DataFrame:
    return clean(pd.read_csv(file))


@st.cache_data(show_spinner="Running 10,000 simulated challenges...")
def run_sizing(r_tuple, target, max_dd, dd_type, fee, max_trades, risks, tpm):
    firm = simulator.FirmRules(profit_target_pct=target, max_drawdown_pct=max_dd,
                               drawdown_type=dd_type, max_trades=max_trades, fee=fee)
    return simulator.sizing_table(np.array(r_tuple), firm, tpm, risks=risks)


with st.sidebar:
    st.title("📈 PropEdge")
    st.caption("Data-driven risk assessment for funded trading challenges")
    upload = st.file_uploader("Upload your trades (CSV)", type="csv")
    source_type = st.radio("Data type", ["backtest", "verified"],
                           help="Verified = live broker or MT5 export. Backtest results get lower confidence.")
    if upload is None:
        st.info("Showing **made-up demo data**. Upload a CSV to analyze your own trades.")

try:
    trades = load_csv(upload if upload is not None else SAMPLE)
except ValueError as e:
    st.error(f"Could not read that file: {e}")
    st.stop()

stats = metrics.summarize(trades)
gate = eligibility.assess(trades, source_type)
ready = readiness.score(trades, source_type)
r_values = trades["r_multiple"].to_numpy(float)
tpm = simulator.trades_per_month(trades)

tabs = st.tabs(["Overview", "Eligibility", "Challenge Simulator", "Execution Quality",
                "Discipline", "🤖 Risk Analyst Agent"])

# ---------------- overview ----------------
with tabs[0]:
    level_color = {"Advanced": "🟢", "Intermediate": "🟡", "Beginner": "🔴"}[ready.level]
    c = st.columns(5)
    c[0].metric("Readiness", f"{ready.score}/100", f"{level_color} {ready.level}", delta_color="off", delta_arrow="off")
    c[1].metric("Eligible", "Yes" if gate.eligible else "No", gate.confidence, delta_color="off", delta_arrow="off")
    c[2].metric("Expectancy", f"{stats['expectancy_r']:+.2f}R",
                f"95% CI {stats['expectancy_ci95'][0]:+.2f} to {stats['expectancy_ci95'][1]:+.2f}",
                delta_color="off", delta_arrow="off")
    c[3].metric("Win rate", f"{stats['win_rate']:.0%}", f"{stats['trades']} trades", delta_color="off", delta_arrow="off")
    c[4].metric("Max drawdown", f"{stats['max_drawdown_r']}R",
                f"worst streak {stats['max_losing_streak']} losses", delta_color="off", delta_arrow="off")

    st.info(f"**{ready.level}:** {ready.advice}")

    eq = trades[["open_time", "r_multiple"]].copy()
    eq["equity_r"] = eq["r_multiple"].cumsum()
    eq["peak"] = eq["equity_r"].cummax().clip(lower=0)
    left, right = st.columns([2, 1])
    with left:
        st.subheader("Equity curve (R)")
        base = alt.Chart(eq).encode(x=alt.X("open_time:T", title=None))
        st.altair_chart(
            base.mark_area(opacity=0.15, color=ACCENT).encode(y="equity_r:Q")
            + base.mark_line(color=ACCENT).encode(y=alt.Y("equity_r:Q", title="Cumulative R")),
            width="stretch")
    with right:
        st.subheader("R by year")
        yearly = trades.groupby(trades["open_time"].dt.year)["r_multiple"].sum().reset_index()
        yearly.columns = ["year", "R"]
        st.altair_chart(
            alt.Chart(yearly).mark_bar().encode(
                x=alt.X("year:O", title=None), y=alt.Y("R:Q", title="Total R"),
                color=alt.condition("datum.R > 0", alt.value(ACCENT), alt.value("#ef4444"))),
            width="stretch")

    st.subheader("Readiness breakdown")
    comp = pd.DataFrame({"component": list(ready.components), "points": list(ready.components.values())})
    st.altair_chart(
        alt.Chart(comp).mark_bar(color=ACCENT).encode(
            x=alt.X("points:Q", scale=alt.Scale(domain=[0, 25]), title="Points (max 25 each)"),
            y=alt.Y("component:N", sort=None, title=None)).properties(height=160),
        width="stretch")

# ---------------- eligibility ----------------
with tabs[1]:
    st.subheader("Eligibility gate")
    st.caption("PropEdge only serves traders who can prove a statistically real edge.")
    if gate.eligible:
        st.success(f"Eligible. Confidence: **{gate.confidence}**")
    else:
        st.error("Not eligible yet. PropEdge won't size a challenge until every check passes.")
    for chk in gate.checks:
        st.markdown(f"{'✅' if chk.passed else '❌'} **{chk.name}**: {chk.detail}")

# ---------------- simulator ----------------
with tabs[2]:
    st.subheader("Challenge simulator")
    st.caption("Resamples your own trade results 10,000 times against the firm's rules. "
               "Check your firm's current rules before entering them.")
    if not gate.eligible:
        st.warning("You're not eligible yet, so treat these results as a what-if only.")
    a, b, c_, d, e = st.columns(5)
    target = a.number_input("Profit target %", 1.0, 30.0, 8.0, 0.5)
    max_dd = b.number_input("Max drawdown %", 1.0, 30.0, 7.0, 0.5)
    dd_type = c_.selectbox("Drawdown type", ["static", "trailing"])
    fee = d.number_input("Challenge fee $", 0.0, 5000.0, 540.0, 10.0)
    max_trades = e.number_input("Give up after (trades)", 20, 1000, 200, 10)
    risks = st.multiselect("Risk % per trade to compare", [0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.6, 0.75, 1.0],
                           default=[0.25, 0.35, 0.45, 0.6])

    table = run_sizing(tuple(r_values), target, max_dd, dd_type, fee, int(max_trades), tuple(sorted(risks)), tpm)
    best = table.loc[table["expected_cost_per_pass"].idxmin()]
    fastest = table.loc[table["median_trades_to_pass"].idxmin()]
    m = st.columns(3)
    m[0].metric("Cheapest plan", best["plan"], f"${best['expected_cost_per_pass']:,.0f} per funded account",
                delta_color="off", delta_arrow="off")
    m[1].metric("Its pass rate", f"{best['pass_rate']:.0%}", f"{best['median_months_to_pass']} months median",
                delta_color="off", delta_arrow="off")
    m[2].metric("Fastest plan", fastest["plan"],
                f"{fastest['pass_rate']:.0%} pass · {fastest['median_months_to_pass']} months", delta_color="off", delta_arrow="off")

    show = table.rename(columns={
        "plan": "Plan", "risk_pct": "Risk %", "pass_rate": "Pass rate", "breach_rate": "Breach rate",
        "timeout_rate": "Timed out", "median_trades_to_pass": "Median trades", "median_months_to_pass":
        "Median months", "expected_cost_per_pass": "Cost per funded $"})
    st.dataframe(show.style.format({"Risk %": "{:.2f}", "Pass rate": "{:.1%}", "Breach rate": "{:.1%}",
                                    "Timed out": "{:.1%}", "Median months": "{:.1f}",
                                    "Cost per funded $": "${:,.0f}"}),
                 hide_index=True, width="stretch")

    chart_df = table.melt(id_vars=["plan", "risk_pct"], value_vars=["pass_rate", "breach_rate"],
                          var_name="outcome", value_name="rate")
    chart_df["outcome"] = chart_df["outcome"].map({"pass_rate": "Pass", "breach_rate": "Breach"})
    st.altair_chart(
        alt.Chart(chart_df).mark_line(point=True).encode(
            x=alt.X("risk_pct:Q", title="Risk % per trade"),
            y=alt.Y("rate:Q", title="Probability", axis=alt.Axis(format="%")),
            color=alt.Color("outcome:N", scale=alt.Scale(domain=["Pass", "Breach"],
                                                         range=[ACCENT, "#ef4444"])),
            tooltip=["plan", alt.Tooltip("rate:Q", format=".1%")]),
        width="stretch")
    st.caption("Golden Bullet = risk sized so any 3 wins reach the target, even at your smallest win.")

# ---------------- execution ----------------
with tabs[3]:
    st.subheader("Execution quality by platform")
    ex = execution.by_platform(trades)
    if ex.empty:
        st.info("Add `platform`, `slippage` and `latency` columns to your CSV to track execution quality.")
    else:
        stop = st.slider("Typical stop loss (pips)", 3.0, 20.0, 6.0, 0.5)
        ex["avg_slippage_r"] = (ex["avg_slippage_pips"] / stop).round(3)
        worst, best_p = ex.iloc[-1], ex.iloc[0]
        gap_r = worst["avg_slippage_r"] - best_p["avg_slippage_r"]
        st.metric(f"{worst['platform']} vs {best_p['platform']}", f"{gap_r:.3f}R lost per trade",
                  f"≈ {gap_r * tpm * 12:.1f}R per year at your trade frequency", delta_color="off", delta_arrow="off")
        st.dataframe(ex.rename(columns={
            "platform": "Platform", "trades": "Trades", "avg_slippage_pips": "Avg slip (pips)",
            "worst_slippage_pips": "Worst slip (pips)", "pct_negative_fills": "Worse-than-requested fills",
            "median_latency_ms": "Median latency (ms)", "p95_latency_ms": "95th pct latency (ms)",
            "cost_per_lot_usd": "Cost per lot $", "avg_slippage_r": "Avg slip (R)"}).style.format({
            "Avg slip (pips)": "{:+.2f}", "Worst slip (pips)": "{:+.2f}", "Worse-than-requested fills": "{:.0%}",
            "Median latency (ms)": "{:,.0f}", "95th pct latency (ms)": "{:,.0f}", "Cost per lot $": "${:+.2f}",
            "Avg slip (R)": "{:+.3f}"}), hide_index=True, width="stretch")
        l, r = st.columns(2)
        l.altair_chart(alt.Chart(ex).mark_bar(color=ACCENT).encode(
            x=alt.X("platform:N", title=None, sort=None), y=alt.Y("avg_slippage_pips:Q", title="Avg slippage (pips)")),
            width="stretch")
        if "median_latency_ms" in ex:
            r.altair_chart(alt.Chart(ex).mark_bar(color="#60a5fa").encode(
                x=alt.X("platform:N", title=None, sort=None),
                y=alt.Y("median_latency_ms:Q", title="Median latency (ms)")),
                width="stretch")

# ---------------- discipline ----------------
with tabs[4]:
    st.subheader("Rule-break check")
    a, b, c_ = st.columns(3)
    start = a.time_input("Window start", rules.TradingRules.window_start)
    end = b.time_input("Window end", rules.TradingRules.window_end)
    per_day = c_.number_input("Max trades per day", 1, 10, 1)
    last_n = st.select_slider("Check the last", options=[20, 50, 100, len(trades)],
                              value=len(trades), format_func=lambda n: "all trades" if n == len(trades) else f"{n} trades")
    rc = rules.check(trades, rules.TradingRules(start, end, per_day), last_n=last_n)
    k = st.columns(4)
    k[0].metric("Discipline", f"{rc['discipline_pct']}%")
    k[1].metric("Outside time window", rc["outside_time_window"])
    k[2].metric("Over daily limit", rc["extra_trades_beyond_daily_limit"])
    k[3].metric("R from rule-break trades", f"{rc['rule_break_r']:+}R")
    if rc["rule_break_r"] > 0:
        st.caption("Rule-break trades made money here. That's luck, not edge: they aren't part of the tested system.")
    if rc["examples_outside_window"]:
        st.write("Examples outside the window:", ", ".join(rc["examples_outside_window"]))

# ---------------- agent ----------------
with tabs[5]:
    st.subheader("Risk Analyst Agent")
    st.caption("Ask a risk question. The agent decides which PropEdge tools to run, then proposes a plan "
               "that's only saved if you approve it.")

    key = os.environ.get("ANTHROPIC_API_KEY")
    if not key:
        try:
            key = st.secrets.get("ANTHROPIC_API_KEY")       # Streamlit Cloud: Settings > Secrets
        except Exception:
            key = None
    if not key:
        key = st.text_input("Anthropic API key", type="password",
                            help="Stays in this browser session only. Or set ANTHROPIC_API_KEY.")

    from propedge.agent import RiskAnalystAgent, approve_plan, load_plans

    ss = st.session_state
    ss.setdefault("chat", [])
    ss.setdefault("pending", None)

    for msg in ss.chat:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg.get("steps"):
                with st.expander(f"🔧 {len(msg['steps'])} tool calls"):
                    for s in msg["steps"]:
                        st.markdown(f"**{s['tool']}** `{s['input']}`")
                        st.json(s["output"], expanded=False)

    examples = ["Should I buy an 8% target / 7% static drawdown challenge for $540?",
                "How disciplined have my last 20 trades been?",
                "Which platform is costing me the most?"]
    picked = st.pills("Try:", examples, selection_mode="single")
    question = st.chat_input("Ask the Risk Analyst...", disabled=not key) or picked

    if question and key and ss.get("last_q") != question:
        ss.last_q = question
        if "agent" not in ss or ss.get("agent_key") != key:
            ss.agent = RiskAnalystAgent(trades, source_type, api_key=key)
            ss.agent_key = key
        ss.chat.append({"role": "user", "content": question})
        with st.spinner("Analyzing..."):
            try:
                res = ss.agent.ask(question)
                ss.chat.append({"role": "assistant", "content": res.answer or "(no answer)", "steps": res.steps})
                if res.pending_plan:
                    ss.pending = res.pending_plan
            except Exception as exc:
                ss.chat.append({"role": "assistant", "content": f"⚠️ Agent error: {exc}"})
        st.rerun()

    if ss.pending:
        p = ss.pending
        with st.container(border=True):
            st.markdown("### 📝 Plan awaiting your approval")
            st.markdown(f"**{p.get('firm_or_account')}** at **{p.get('risk_pct')}% risk per trade**")
            if p.get("expected_pass_rate") is not None:
                pr = p["expected_pass_rate"]
                st.markdown(f"Expected pass rate: {pr:.0%}" if pr <= 1 else f"Expected pass rate: {pr:.0f}%")
                if p.get("expected_cost_per_pass") is not None:
                    st.markdown(f"Cost per funded account: ${p['expected_cost_per_pass']:,.0f}")
            for cond in p.get("conditions", []):
                st.markdown(f"- {cond}")
            st.caption(p.get("rationale", ""))
            a, b = st.columns(2)
            if a.button("✅ Approve & save", type="primary"):
                approve_plan(p)
                ss.pending = None
                st.toast("Plan saved.")
                st.rerun()
            if b.button("✖ Reject"):
                ss.pending = None
                st.rerun()

    saved = load_plans()
    if saved:
        with st.expander(f"Approved plans ({len(saved)})"):
            st.dataframe(pd.DataFrame(saved), hide_index=True, width="stretch")
