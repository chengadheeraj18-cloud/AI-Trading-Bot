# =============================================================
# STREAMLIT DASHBOARD
# A visual website you open in your browser to see everything.
# Updated for Indian stocks and Indian Rupee (₹) display
# Run it with: streamlit run src/dashboard/dashboard.py
# Then open: http://localhost:8501
# =============================================================

import streamlit as st
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from datetime import datetime, timedelta
import sys
sys.path.append("C:/TradingBot")
from config.config import *
from src.utils.database import get_all_trades, get_portfolio_history, get_daily_stats
from src.data.data_collector import DataCollector
from src.indicators.technical_indicators import TechnicalIndicators

# ─────────────────────────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="AI Trading Bot — NSE India",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ─────────────────────────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────────────────────────
with st.sidebar:
    st.title("🤖 AI Trading Bot")
    st.caption("NSE India | Paper Trading")
    st.markdown("---")

    selected_symbol = st.selectbox(
        "📌 Symbol", WATCHLIST, index=0
    )
    selected_timeframe = st.selectbox(
        "⏱️ Timeframe", ["1d", "1h", "15m", "5m"], index=2
    )
    trading_mode = st.radio("🎭 Mode", ["paper", "real"], index=0)

    st.markdown("---")
    st.markdown("### ⚙️ Settings")
    show_indicators = st.multiselect(
        "Indicators",
        ["EMA 9", "EMA 21", "EMA 50", "EMA 200", "BB", "VWAP"],
        default=["EMA 9", "EMA 21", "BB"]
    )

    if st.button("🔄 Refresh Data", use_container_width=True):
        st.cache_data.clear()
        st.rerun()

    st.markdown("---")
    st.markdown(f"**Capital:** {CURRENCY_SYMBOL}{INITIAL_CAPITAL:,.0f}")
    st.markdown(f"**Market:** {MARKET_OPEN_HOUR}:{MARKET_OPEN_MINUTE:02d} - {MARKET_CLOSE_HOUR}:{MARKET_CLOSE_MINUTE:02d} IST")
    st.caption(f"Last update: {datetime.now().strftime('%H:%M:%S')}")

# ─────────────────────────────────────────────────────────────
# LOAD DATA
# ─────────────────────────────────────────────────────────────
@st.cache_data(ttl=300)
def load_market_data(symbol, timeframe):
    collector = DataCollector()
    indicators = TechnicalIndicators()

    period_map = {
        "1d": "1y",
        "1h": "60d",
        "15m": "60d",
        "5m": "5d"
    }
    period = period_map.get(timeframe, "60d")

    df = collector.download_historical_data(
        symbol, period=period, interval=timeframe
    )
    if not df.empty:
        df = indicators.add_all_indicators(df)
    return df

@st.cache_data(ttl=60)
def load_trades(mode):
    return get_all_trades(mode=mode)

df = load_market_data(selected_symbol, selected_timeframe)
trades_df = load_trades(trading_mode)
c = CURRENCY_SYMBOL

# ─────────────────────────────────────────────────────────────
# HEADER METRICS
# ─────────────────────────────────────────────────────────────
st.title(f"🤖 AI Trading Bot — {selected_symbol}")

if not df.empty:
    latest = df.iloc[-1]
    prev = df.iloc[-2] if len(df) > 1 else latest

    price_change = float(latest["close"]) - float(prev["close"])
    price_change_pct = price_change / float(prev["close"]) * 100

    col1, col2, col3, col4, col5, col6 = st.columns(6)

    with col1:
        st.metric(
            "💰 Price",
            f"{c}{float(latest['close']):.2f}",
            f"{price_change:+.2f} ({price_change_pct:+.2f}%)"
        )
    with col2:
        rsi_val = float(latest.get("rsi", 50))
        rsi_color = "🟢" if RSI_OVERSOLD < rsi_val < RSI_OVERBOUGHT else "🔴"
        st.metric(f"RSI {rsi_color}", f"{rsi_val:.1f}")
    with col3:
        macd_val = float(latest.get("macd", 0))
        macd_sig = float(latest.get("macd_signal", 0))
        st.metric("MACD", f"{macd_val:.4f}", f"Signal: {macd_sig:.4f}")
    with col4:
        adx_val = float(latest.get("adx", 0))
        trend_str = "Strong" if adx_val > ADX_THRESHOLD else "Weak"
        st.metric("ADX", f"{adx_val:.1f}", f"{trend_str} trend")
    with col5:
        if not trades_df.empty:
            total_pnl = trades_df[trades_df["status"] == "CLOSED"]["pnl"].sum()
            st.metric("💵 Total P&L", f"{c}{total_pnl:+,.2f}")
        else:
            st.metric("💵 Total P&L", f"{c}0.00")
    with col6:
        if not trades_df.empty:
            closed = trades_df[trades_df["status"] == "CLOSED"]
            if len(closed) > 0:
                win_rate = len(closed[closed["pnl"] > 0]) / len(closed)
                st.metric("🎯 Win Rate", f"{win_rate:.1%}")
            else:
                st.metric("🎯 Win Rate", "N/A")
        else:
            st.metric("🎯 Win Rate", "N/A")

st.markdown("---")

# ─────────────────────────────────────────────────────────────
# MAIN TABS
# ─────────────────────────────────────────────────────────────
tab1, tab2, tab3, tab4 = st.tabs(
    ["📈 Chart", "📊 Signals", "💼 Portfolio", "📋 Trade Log"]
)

with tab1:
    if not df.empty:
        fig = go.Figure()

        # Candlestick chart
        fig.add_trace(go.Candlestick(
            x=df.index,
            open=df["open"],
            high=df["high"],
            low=df["low"],
            close=df["close"],
            name=selected_symbol,
            increasing_line_color="#00d4b1",
            decreasing_line_color="#ff4b4b",
        ))

        # Add selected indicators
        if "EMA 9" in show_indicators and "ema_9" in df.columns:
            fig.add_trace(go.Scatter(
                x=df.index, y=df["ema_9"],
                name="EMA 9",
                line=dict(color="#f9ca24", width=1.5)
            ))
        if "EMA 21" in show_indicators and "ema_21" in df.columns:
            fig.add_trace(go.Scatter(
                x=df.index, y=df["ema_21"],
                name="EMA 21",
                line=dict(color="#6ab04c", width=1.5)
            ))
        if "EMA 50" in show_indicators and "ema_50" in df.columns:
            fig.add_trace(go.Scatter(
                x=df.index, y=df["ema_50"],
                name="EMA 50",
                line=dict(color="#eb4d4b", width=1.5)
            ))
        if "EMA 200" in show_indicators and "ema_200" in df.columns:
            fig.add_trace(go.Scatter(
                x=df.index, y=df["ema_200"],
                name="EMA 200",
                line=dict(color="#a29bfe", width=2)
            ))
        if "BB" in show_indicators and "bb_upper" in df.columns:
            fig.add_trace(go.Scatter(
                x=df.index, y=df["bb_upper"],
                name="BB Upper",
                line=dict(color="#636e72", dash="dash", width=1)
            ))
            fig.add_trace(go.Scatter(
                x=df.index, y=df["bb_lower"],
                name="BB Lower",
                line=dict(color="#636e72", dash="dash", width=1),
                fill="tonexty",
                fillcolor="rgba(99,110,114,0.1)"
            ))
        if "VWAP" in show_indicators and "vwap" in df.columns:
            fig.add_trace(go.Scatter(
                x=df.index, y=df["vwap"],
                name="VWAP",
                line=dict(color="#fd79a8", width=2, dash="dot")
            ))

        # Add trade markers
        if not trades_df.empty:
            buys = trades_df[trades_df["side"] == "BUY"]
            if not buys.empty and "entry_time" in buys.columns:
                try:
                    fig.add_trace(go.Scatter(
                        x=pd.to_datetime(buys["entry_time"]),
                        y=buys["entry_price"],
                        mode="markers",
                        marker=dict(symbol="triangle-up", size=15, color="green"),
                        name="Buy Entry"
                    ))
                except Exception:
                    pass

        fig.update_layout(
            title=f"{selected_symbol} — {selected_timeframe}",
            template="plotly_dark",
            height=600,
            xaxis_rangeslider_visible=False,
            legend=dict(orientation="h", yanchor="bottom", y=1.02),
            paper_bgcolor="#0e1117",
            plot_bgcolor="#0e1117",
            yaxis_title=f"Price ({c})",
        )

        st.plotly_chart(fig, use_container_width=True)

        # RSI sub-chart
        if "rsi" in df.columns:
            fig_rsi = go.Figure()
            fig_rsi.add_trace(go.Scatter(
                x=df.index, y=df["rsi"],
                name="RSI",
                line=dict(color="#f9ca24", width=2)
            ))
            fig_rsi.add_hline(
                y=RSI_OVERBOUGHT, line_dash="dash",
                line_color="red", annotation_text="Overbought"
            )
            fig_rsi.add_hline(
                y=RSI_OVERSOLD, line_dash="dash",
                line_color="green", annotation_text="Oversold"
            )
            fig_rsi.add_hline(y=50, line_dash="dot", line_color="gray")
            fig_rsi.update_layout(
                title="RSI", template="plotly_dark", height=200,
                paper_bgcolor="#0e1117", plot_bgcolor="#0e1117",
                showlegend=False
            )
            st.plotly_chart(fig_rsi, use_container_width=True)

        # MACD sub-chart
        if "macd" in df.columns:
            fig_macd = go.Figure()
            fig_macd.add_trace(go.Bar(
                x=df.index, y=df["macd_histogram"],
                name="Histogram",
                marker_color=df["macd_histogram"].apply(
                    lambda x: "#00d4b1" if x > 0 else "#ff4b4b"
                )
            ))
            fig_macd.add_trace(go.Scatter(
                x=df.index, y=df["macd"],
                name="MACD",
                line=dict(color="#74b9ff", width=2)
            ))
            fig_macd.add_trace(go.Scatter(
                x=df.index, y=df["macd_signal"],
                name="Signal",
                line=dict(color="#fd79a8", width=2)
            ))
            fig_macd.update_layout(
                title="MACD", template="plotly_dark", height=200,
                paper_bgcolor="#0e1117", plot_bgcolor="#0e1117"
            )
            st.plotly_chart(fig_macd, use_container_width=True)
    else:
        st.error("❌ Could not load market data. Check your internet connection.")

with tab2:
    st.subheader("📊 Latest Indicator Values")

    if not df.empty:
        latest = df.iloc[-1]

        col1, col2, col3 = st.columns(3)

        with col1:
            st.markdown("### 📐 Indicators")
            indicators_table = {
                "Indicator": ["RSI", "MACD", "ADX", "ATR", "Volume Ratio"],
                "Value": [
                    f"{float(latest.get('rsi', 0)):.2f}",
                    f"{float(latest.get('macd', 0)):.4f}",
                    f"{float(latest.get('adx', 0)):.2f}",
                    f"{c}{float(latest.get('atr', 0)):.2f}",
                    f"{float(latest.get('volume_ratio', 1)):.2f}x",
                ],
                "Signal": [
                    "🔴 Overbought" if float(latest.get("rsi", 50)) > RSI_OVERBOUGHT
                    else "🟢 Oversold" if float(latest.get("rsi", 50)) < RSI_OVERSOLD
                    else "⚪ Neutral",
                    "🟢 Bullish" if float(latest.get("macd", 0)) > float(latest.get("macd_signal", 0))
                    else "🔴 Bearish",
                    "✅ Strong" if float(latest.get("adx", 0)) > ADX_THRESHOLD else "⚠️ Weak",
                    "High vol" if float(latest.get("atr_pct", 0)) > 2 else "Low vol",
                    "🚀 Spike" if float(latest.get("volume_ratio", 1)) > VOLUME_SPIKE_THRESHOLD
                    else "Normal",
                ]
            }
            st.dataframe(
                pd.DataFrame(indicators_table),
                use_container_width=True
            )

        with col2:
            st.markdown("### 📏 Moving Averages")
            current_price = float(latest["close"])
            ma_data = {}
            for ema in [9, 21, 50, 200]:
                col_name = f"ema_{ema}"
                if col_name in df.columns:
                    val = float(latest[col_name])
                    ma_data[f"EMA {ema}"] = {
                        "Value": f"{c}{val:.2f}",
                        "vs Price": f"{(current_price/val - 1)*100:+.2f}%",
                        "Signal": "🟢 Above" if current_price > val else "🔴 Below"
                    }
            if ma_data:
                st.dataframe(
                    pd.DataFrame(ma_data).T,
                    use_container_width=True
                )

        with col3:
            st.markdown("### 🕯️ Candle Patterns")
            patterns = {
                "Bullish Engulfing": latest.get("bullish_engulfing", False),
                "Bearish Engulfing": latest.get("bearish_engulfing", False),
                "Morning Star": latest.get("morning_star", False),
                "Evening Star": latest.get("evening_star", False),
                "Three White Soldiers": latest.get("three_white_soldiers", False),
                "Three Black Crows": latest.get("three_black_crows", False),
                "Hammer": latest.get("hammer", False),
                "Shooting Star": latest.get("shooting_star", False),
            }
            active = [(p, v) for p, v in patterns.items() if v]
            if active:
                for pattern, _ in active:
                    bullish = any(w in pattern for w in
                                  ["Bullish", "White", "Morning", "Hammer"])
                    emoji = "🟢" if bullish else "🔴"
                    st.success(f"{emoji} {pattern} detected!")
            else:
                st.info("No major patterns detected on current candle")

with tab3:
    st.subheader("💼 Portfolio Overview")

    col1, col2 = st.columns([1, 2])

    with col1:
        if not trades_df.empty:
            closed_trades = trades_df[trades_df["status"] == "CLOSED"]
            open_trades = trades_df[trades_df["status"] == "OPEN"]

            total_pnl = closed_trades["pnl"].sum() if len(closed_trades) > 0 else 0
            winners = closed_trades[closed_trades["pnl"] > 0]
            losers = closed_trades[closed_trades["pnl"] < 0]
            win_rate = len(winners) / max(len(closed_trades), 1)

            st.markdown("### 📊 Performance Summary")
            summary = {
                "Metric": [
                    "Total Trades", "Win Rate", "Total P&L",
                    "Avg Win", "Avg Loss", "Profit Factor",
                    "Open Positions"
                ],
                "Value": [
                    len(closed_trades),
                    f"{win_rate:.1%}",
                    f"{c}{total_pnl:+,.2f}",
                    f"{c}{winners['pnl'].mean():+.2f}" if len(winners) > 0 else "N/A",
                    f"{c}{losers['pnl'].mean():+.2f}" if len(losers) > 0 else "N/A",
                    f"{abs(winners['pnl'].sum()) / max(abs(losers['pnl'].sum()), 0.01):.2f}"
                    if len(losers) > 0 else "N/A",
                    len(open_trades)
                ]
            }
            st.dataframe(
                pd.DataFrame(summary),
                use_container_width=True,
                hide_index=True
            )
        else:
            st.info("📭 No trades yet.")

    with col2:
        if not trades_df.empty and len(trades_df[trades_df["status"] == "CLOSED"]) > 0:
            closed = trades_df[trades_df["status"] == "CLOSED"]
            fig_pnl = px.histogram(
                closed, x="pnl",
                title=f"P&L Distribution ({c})",
                color_discrete_sequence=["#00d4b1"],
                template="plotly_dark",
                nbins=30,
            )
            fig_pnl.add_vline(x=0, line_dash="dash", line_color="white")
            fig_pnl.update_layout(
                paper_bgcolor="#0e1117",
                plot_bgcolor="#0e1117",
                xaxis_title=f"P&L ({c})",
            )
            st.plotly_chart(fig_pnl, use_container_width=True)
        else:
            st.info("📭 No closed trades yet. Start paper trading to see results!")

with tab4:
    st.subheader("📋 Trade History")

    if not trades_df.empty:
        display_cols = [
            "trade_id", "symbol", "side", "entry_price", "exit_price",
            "quantity", "pnl", "pnl_pct", "status", "exit_reason", "entry_time"
        ]
        available_cols = [c for c in display_cols if c in trades_df.columns]

        styled_df = trades_df[available_cols].copy()
        if "pnl" in styled_df.columns:
            styled_df["pnl"] = styled_df["pnl"].apply(
                lambda x: f"{CURRENCY_SYMBOL}{x:+.2f}" if pd.notna(x) else "Open"
            )
        if "pnl_pct" in styled_df.columns:
            styled_df["pnl_pct"] = styled_df["pnl_pct"].apply(
                lambda x: f"{x:.2%}" if pd.notna(x) else "Open"
            )
        if "entry_price" in styled_df.columns:
            styled_df["entry_price"] = styled_df["entry_price"].apply(
                lambda x: f"{CURRENCY_SYMBOL}{x:.2f}" if pd.notna(x) else "-"
            )
        if "exit_price" in styled_df.columns:
            styled_df["exit_price"] = styled_df["exit_price"].apply(
                lambda x: f"{CURRENCY_SYMBOL}{x:.2f}" if pd.notna(x) else "Open"
            )

        st.dataframe(styled_df, use_container_width=True)

        csv = trades_df.to_csv(index=False).encode("utf-8")
        st.download_button(
            "⬇️ Download Trade Log (CSV)",
            data=csv,
            file_name=f"trades_{datetime.now().strftime('%Y%m%d')}.csv",
            mime="text/csv",
        )
    else:
        st.info("📭 No trades yet. Run the bot in paper trading mode.")

# Footer
st.markdown("---")
st.caption(
    "⚠️ This is an educational trading system for NSE India paper trading. "
    "Past performance does not guarantee future results. "
    "Always paper trade before using real money. "
    "Never trade money you can't afford to lose."
)