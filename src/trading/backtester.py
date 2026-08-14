# =============================================================
# BACKTESTING ENGINE
# Tests our strategy on HISTORICAL data.
# Updated for Indian Rupee (₹) display
# =============================================================

import pandas as pd
import numpy as np
from datetime import datetime
from loguru import logger
import sys
sys.path.append("C:/TradingBot")
from config.config import *
from src.data.data_collector import DataCollector
from src.indicators.technical_indicators import TechnicalIndicators
from src.trading.signal_generator import SignalGenerator


class Backtester:
    """
    Simulates the trading strategy on historical data.
    Shows results in Indian Rupees (₹).
    """

    def __init__(self):
        self.collector = DataCollector()
        self.indicators = TechnicalIndicators()
        self.signal_gen = SignalGenerator()
        self.initial_capital = BACKTEST_INITIAL_CAPITAL
        self.commission = BACKTEST_COMMISSION
        self.slippage = BACKTEST_SLIPPAGE
        self.currency = CURRENCY_SYMBOL

    def run(
        self,
        symbol: str,
        start_date: str = None,
        end_date: str = None,
        timeframe: str = "1d",
        use_ai: bool = False
    ) -> dict:
        """Run the full backtest."""
        start = start_date or BACKTEST_START_DATE
        end = end_date or BACKTEST_END_DATE

        logger.info(
            f"⏪ Starting backtest: {symbol} | "
            f"{start} to {end} | {timeframe}"
        )

        df = self.collector.download_historical_data(
            symbol, period="5y", interval=timeframe
        )

        if df.empty:
            logger.error("❌ No data available for backtest")
            return {}

        df = df[df.index >= start]
        df = df[df.index <= end]

        if len(df) < 100:
            logger.error(f"❌ Insufficient data: only {len(df)} rows")
            return {}

        df = self.indicators.add_all_indicators(df)
        logger.info(f"📊 Backtesting on {len(df)} candles...")

        capital = self.initial_capital
        position = None
        trades = []
        equity_curve = [capital]
        warmup = 50

        for i in range(warmup, len(df)):
            current_bar = df.iloc[i]
            current_price = float(current_bar["close"])
            current_time = df.index[i]

            # Check open position
            if position is not None:
                new_trailing = max(
                    position["trailing_stop"],
                    current_price * (1 - TRAILING_STOP_PCT)
                )
                position["trailing_stop"] = new_trailing

                should_exit = False
                exit_reason = ""

                if current_price <= position["stop_loss"]:
                    should_exit = True
                    exit_reason = "Stop Loss"
                elif current_price >= position["take_profit"]:
                    should_exit = True
                    exit_reason = "Take Profit"
                elif current_price <= position["trailing_stop"]:
                    should_exit = True
                    exit_reason = "Trailing Stop"

                if should_exit:
                    exit_price = current_price * (1 - self.slippage)
                    pnl = (exit_price - position["entry_price"]) * position["shares"]
                    pnl -= position["entry_price"] * position["shares"] * self.commission
                    pnl -= exit_price * position["shares"] * self.commission

                    capital += position["invested"] + pnl

                    trades.append({
                        "entry_time": position["entry_time"],
                        "exit_time": str(current_time),
                        "symbol": symbol,
                        "entry_price": position["entry_price"],
                        "exit_price": exit_price,
                        "shares": position["shares"],
                        "pnl": round(pnl, 2),
                        "pnl_pct": pnl / (position["entry_price"] * position["shares"]),
                        "exit_reason": exit_reason,
                        "hold_periods": i - position["entry_bar"],
                    })
                    position = None

            # Look for new signal
            if position is None:
                hist_window = df.iloc[max(0, i-100):i+1]
                try:
                    signal = self.signal_gen.generate_signal(
                        hist_window, symbol, timeframe,
                        include_ai=use_ai,
                        include_sentiment=False
                    )
                except Exception:
                    signal = {"signal": "HOLD"}

                if signal.get("signal") == "BUY":
                    entry_price = current_price * (1 + self.slippage)
                    atr = float(current_bar.get("atr", current_price * 0.02))
                    stop_loss = entry_price - (atr * ATR_STOP_MULTIPLIER)
                    take_profit = entry_price + (atr * ATR_PROFIT_MULTIPLIER)
                    trailing_stop = entry_price - (atr * 1.5)

                    risk_per_share = entry_price - stop_loss
                    if risk_per_share <= 0:
                        continue

                    max_risk = capital * MAX_RISK_PER_TRADE
                    shares = int(min(
                        max_risk / risk_per_share,
                        (capital * MAX_POSITION_SIZE) / entry_price
                    ))
                    shares = max(1, shares)

                    invested = shares * entry_price
                    commission_paid = invested * self.commission

                    if invested + commission_paid <= capital:
                        capital -= invested + commission_paid
                        position = {
                            "entry_time": str(current_time),
                            "entry_price": entry_price,
                            "stop_loss": stop_loss,
                            "take_profit": take_profit,
                            "trailing_stop": trailing_stop,
                            "shares": shares,
                            "invested": invested,
                            "entry_bar": i,
                            "signal_score": signal.get("score", 0),
                        }

            # Track equity
            if position:
                equity = capital + (current_price * position["shares"])
            else:
                equity = capital
            equity_curve.append(equity)

        # Force close remaining position
        if position and len(df) > 0:
            final_price = float(df.iloc[-1]["close"])
            pnl = (final_price - position["entry_price"]) * position["shares"]
            capital += position["invested"] + pnl
            trades.append({
                "exit_reason": "End of backtest",
                "pnl": round(pnl, 2),
                "pnl_pct": pnl / (position["entry_price"] * position["shares"]),
            })

        results = self._calculate_stats(trades, equity_curve, capital)
        results["symbol"] = symbol
        results["start_date"] = start
        results["end_date"] = end
        results["timeframe"] = timeframe
        results["total_candles"] = len(df)

        self._print_results(results)
        return results

    def _calculate_stats(
        self, trades: list, equity_curve: list, final_capital: float
    ) -> dict:
        """Calculate comprehensive backtest statistics."""
        if not trades:
            return {"total_trades": 0, "message": "No trades generated"}

        pnls = [t["pnl"] for t in trades if "pnl" in t]
        winners = [p for p in pnls if p > 0]
        losers = [p for p in pnls if p < 0]

        total_return = (final_capital - self.initial_capital) / self.initial_capital

        equity_series = pd.Series(equity_curve)
        rolling_max = equity_series.cummax()
        drawdown = (equity_series - rolling_max) / rolling_max
        max_drawdown = float(drawdown.min())

        if len(pnls) > 1:
            daily_returns = pd.Series(pnls) / self.initial_capital
            sharpe = (
                (daily_returns.mean() / daily_returns.std()) * np.sqrt(252)
                if daily_returns.std() > 0 else 0
            )
        else:
            sharpe = 0

        total_wins = sum(winners) if winners else 0
        total_losses = abs(sum(losers)) if losers else 0.01
        profit_factor = total_wins / total_losses

        return {
            "initial_capital": self.initial_capital,
            "final_capital": round(final_capital, 2),
            "total_return": round(total_return, 4),
            "total_return_pct": f"{total_return:.2%}",
            "total_trades": len(trades),
            "winning_trades": len(winners),
            "losing_trades": len(losers),
            "win_rate": round(len(winners) / len(trades), 4) if trades else 0,
            "avg_win": round(np.mean(winners), 2) if winners else 0,
            "avg_loss": round(np.mean(losers), 2) if losers else 0,
            "best_trade": round(max(pnls), 2) if pnls else 0,
            "worst_trade": round(min(pnls), 2) if pnls else 0,
            "total_pnl": round(sum(pnls), 2),
            "max_drawdown": round(max_drawdown, 4),
            "max_drawdown_pct": f"{max_drawdown:.2%}",
            "sharpe_ratio": round(sharpe, 2),
            "profit_factor": round(profit_factor, 2),
            "equity_curve": equity_curve,
        }

    def _print_results(self, results: dict):
        """Print formatted backtest results in Indian Rupees."""
        c = self.currency
        print("\n" + "="*60)
        print(f"  📊 BACKTEST RESULTS: {results.get('symbol', '?')}")
        print("="*60)
        print(f"  Period: {results.get('start_date')} → {results.get('end_date')}")
        print(f"  Timeframe: {results.get('timeframe')}")
        print("-"*60)
        print(f"  Initial Capital:  {c}{results.get('initial_capital', 0):>10,.2f}")
        print(f"  Final Capital:    {c}{results.get('final_capital', 0):>10,.2f}")
        print(f"  Total Return:     {results.get('total_return_pct', '0%'):>10}")
        print(f"  Total P&L:        {c}{results.get('total_pnl', 0):>+10,.2f}")
        print("-"*60)
        print(f"  Total Trades:     {results.get('total_trades', 0):>10}")
        print(f"  Winning Trades:   {results.get('winning_trades', 0):>10}")
        print(f"  Losing Trades:    {results.get('losing_trades', 0):>10}")
        print(f"  Win Rate:         {results.get('win_rate', 0):>9.1%}")
        print("-"*60)
        print(f"  Avg Win:          {c}{results.get('avg_win', 0):>+10,.2f}")
        print(f"  Avg Loss:         {c}{results.get('avg_loss', 0):>+10,.2f}")
        print(f"  Best Trade:       {c}{results.get('best_trade', 0):>+10,.2f}")
        print(f"  Worst Trade:      {c}{results.get('worst_trade', 0):>+10,.2f}")
        print(f"  Profit Factor:    {results.get('profit_factor', 0):>10.2f}")
        print("-"*60)
        print(f"  Max Drawdown:     {results.get('max_drawdown_pct', '0%'):>10}")
        print(f"  Sharpe Ratio:     {results.get('sharpe_ratio', 0):>10.2f}")
        print("="*60)

        win_rate = results.get("win_rate", 0)
        total_return = results.get("total_return", 0)

        if total_return > 0.1 and win_rate > 0.45:
            print("  ✅ STRATEGY SHOWS PROMISE — test more before live trading")
        elif total_return > 0:
            print("  ⚠️ MARGINALLY POSITIVE — needs improvement")
        else:
            print("  ❌ STRATEGY NEEDS WORK — do not use live")
        print("="*60)


# ─────────────────────────────────────────────────────────────
# TEST
# ─────────────────────────────────────────────────────────────
if __name__ == "__main__":
    from src.utils.database import initialize_database
    initialize_database()

    print("⏪ Running backtest on RELIANCE.NS...")
    print("This will take 1-2 minutes — please wait...\n")

    backtester = Backtester()
    results = backtester.run(
        symbol=BACKTEST_START_DATE and "RELIANCE.NS" or "RELIANCE.NS",
        start_date=BACKTEST_START_DATE,
        end_date=BACKTEST_END_DATE,
        timeframe="1d",
        use_ai=False
    )