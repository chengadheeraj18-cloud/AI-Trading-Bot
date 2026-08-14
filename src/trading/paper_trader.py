# =============================================================
# PAPER TRADING ENGINE
# Paper trading = trading with fake/simulated money.
# Updated for Indian Rupee (₹) display and capital persistence.
# Key fix: reloads open trades from database on startup so
# stop loss / take profit monitoring continues after restart.
# =============================================================

import uuid
from datetime import datetime
from loguru import logger
import sys
sys.path.append("C:/TradingBot")
from config.config import *
from src.utils.database import save_trade, update_trade, get_open_trades
from src.risk.risk_manager import RiskManager
from src.notifications.telegram_notifier import TelegramNotifier


class PaperTrader:
    """
    Simulates trading without real money.

    Key improvements:
    1. Capital is loaded from the database on startup so restarts
       do not reset your balance back to the initial amount.
    2. Open trades are reloaded from the database on startup so
       stop loss / take profit monitoring continues after restart.
    """

    def __init__(self, initial_capital: float = None):
        self.capital = initial_capital or INITIAL_CAPITAL
        self.currency = CURRENCY_SYMBOL
        self.mode = "paper"

        # Load real capital from database instead of starting fresh
        real_capital = self._load_capital_from_db()
        if real_capital > 0:
            self.current_capital = real_capital
            logger.info(
                f"💾 Loaded capital from database: "
                f"{self.currency}{real_capital:,.2f}"
            )
        else:
            self.current_capital = self.capital

        self.available_capital = self.current_capital
        self.invested_capital = 0.0
        self.positions = {}
        self.trade_history = []
        self.total_pnl = self.current_capital - self.capital

        self.risk_manager = RiskManager(
            capital=self.current_capital, mode="paper"
        )
        self.notifier = TelegramNotifier()

        # Reload open trades from database so monitoring continues
        self._reload_open_trades()

        logger.info(
            f"📝 PaperTrader initialized | "
            f"Capital: {self.currency}{self.current_capital:,.2f} | "
            f"Open positions: {len(self.positions)}"
        )

    def _load_capital_from_db(self) -> float:
        """
        Load actual capital from closed trades in database.
        This makes the bot remember your real balance across restarts.
        """
        try:
            import sqlite3
            conn = sqlite3.connect(str(DB_PATH))
            cursor = conn.cursor()

            cursor.execute(
                "SELECT COALESCE(SUM(pnl), 0) FROM trades "
                "WHERE status='CLOSED' AND mode='paper'"
            )
            total_pnl = cursor.fetchone()[0] or 0

            cursor.execute(
                "SELECT COUNT(*) FROM trades "
                "WHERE status='OPEN' AND mode='paper'"
            )
            open_count = cursor.fetchone()[0] or 0
            conn.close()

            if total_pnl != 0 or open_count > 0:
                real_capital = round(INITIAL_CAPITAL + total_pnl, 2)
                logger.info(
                    f"📊 Database P&L: {self.currency}{total_pnl:+.2f} | "
                    f"Real capital: {self.currency}{real_capital:,.2f}"
                )
                return real_capital
            return 0

        except Exception as e:
            logger.error(f"❌ Error loading capital from DB: {e}")
            return 0

    def _reload_open_trades(self):
        """
        Reload any open trades from the database into memory.

        Without this fix: if the bot restarts while a trade is open,
        the trade exists in the database but self.positions is empty,
        so stop loss / take profit checks never run on it.

        With this fix: all previously open trades are reloaded into
        self.positions so the bot monitors them immediately.
        """
        try:
            open_trades_df = get_open_trades(self.mode)

            if open_trades_df.empty:
                return

            reloaded = 0
            for _, row in open_trades_df.iterrows():
                symbol = row.get("symbol", "")
                if not symbol:
                    continue

                trade = {
                    "trade_id": row.get("trade_id", ""),
                    "symbol": symbol,
                    "side": row.get("side", "BUY"),
                    "entry_price": float(row.get("entry_price") or 0),
                    "exit_price": None,
                    "quantity": int(row.get("quantity") or 0),
                    "entry_time": row.get("entry_time", ""),
                    "exit_time": None,
                    "stop_loss": float(row.get("stop_loss") or 0),
                    "take_profit": float(row.get("take_profit") or 0),
                    "trailing_stop": float(row.get("trailing_stop") or 0),
                    "pnl": 0.0,
                    "pnl_pct": 0.0,
                    "status": "OPEN",
                    "exit_reason": None,
                    "signal_score": float(row.get("signal_score") or 0),
                    "ai_confidence": float(row.get("ai_confidence") or 0),
                    "mode": "paper",
                    "commission": float(row.get("commission") or 0),
                    "notes": row.get("notes", ""),
                }

                self.positions[symbol] = trade

                invested = trade["quantity"] * trade["entry_price"]
                self.available_capital -= invested
                self.invested_capital += invested
                reloaded += 1

                logger.info(
                    f"♻️ Reloaded open trade: {symbol} | "
                    f"{trade['quantity']} shares @ "
                    f"{self.currency}{trade['entry_price']:.2f} | "
                    f"Stop: {self.currency}{trade['stop_loss']:.2f} | "
                    f"Target: {self.currency}{trade['take_profit']:.2f}"
                )

            if reloaded > 0:
                logger.info(
                    f"✅ Reloaded {reloaded} open trade(s) — "
                    f"monitoring will continue immediately"
                )

        except Exception as e:
            logger.error(f"❌ Error reloading open trades: {e}")

    def open_trade(self, signal: dict, df=None) -> dict:
        """Open a new paper trade based on a signal."""
        symbol = signal.get("symbol")
        price = signal.get("price")
        signal_type = signal.get("signal")

        if signal_type not in ["BUY", "SELL"]:
            return {"success": False, "reason": "Not a BUY/SELL signal"}

        can_trade, reason = self.risk_manager.can_trade()
        if not can_trade:
            return {"success": False, "reason": reason}

        atr = signal.get("atr", None)
        stops = self.risk_manager.calculate_stops(
            price, atr, direction="long"
        )

        position_info = self.risk_manager.calculate_position_size(
            entry_price=price,
            stop_loss_price=stops["stop_loss"],
            symbol=symbol
        )

        if position_info["shares"] <= 0:
            return {"success": False, "reason": "Position size is zero"}

        shares = position_info["shares"]
        trade_value = shares * price
        commission = trade_value * BACKTEST_COMMISSION

        if trade_value + commission > self.available_capital:
            max_affordable = (self.available_capital * 0.95) / price
            shares = max(1, int(max_affordable))
            trade_value = shares * price
            commission = trade_value * BACKTEST_COMMISSION

        trade_id = str(uuid.uuid4())[:8].upper()

        trade = {
            "trade_id": trade_id,
            "symbol": symbol,
            "side": "BUY",
            "entry_price": price,
            "exit_price": None,
            "quantity": shares,
            "entry_time": datetime.now().isoformat(),
            "exit_time": None,
            "stop_loss": stops["stop_loss"],
            "take_profit": stops["take_profit"],
            "trailing_stop": stops["trailing_stop"],
            "pnl": 0.0,
            "pnl_pct": 0.0,
            "status": "OPEN",
            "exit_reason": None,
            "signal_score": signal.get("score", 0),
            "ai_confidence": signal.get("ai_confidence", 0),
            "mode": "paper",
            "commission": commission,
            "notes": (
                f"Score: {signal.get('score', 0):.1f}/10 | "
                f"AI: {signal.get('ai_confidence', 0):.0%}"
            ),
        }

        self.available_capital -= (trade_value + commission)
        self.invested_capital += trade_value
        self.positions[symbol] = trade

        save_trade(trade)

        self.notifier.send_trade_alert({
            **trade,
            "price": price,
            "shares": shares,
            "position_value": trade_value,
            "sentiment": "neutral",
            "score": signal.get("score", 0),  # explicit score from signal
        })

        logger.info(
            f"✅ PAPER TRADE OPENED:\n"
            f"   ID: {trade_id} | {symbol} | BUY {shares} shares @ "
            f"{self.currency}{price:.2f}\n"
            f"   Value: {self.currency}{trade_value:.2f} | "
            f"Commission: {self.currency}{commission:.2f}\n"
            f"   Stop: {self.currency}{stops['stop_loss']:.2f} | "
            f"Target: {self.currency}{stops['take_profit']:.2f}\n"
            f"   Available Capital: {self.currency}{self.available_capital:.2f}"
        )

        return {"success": True, "trade": trade}

    def close_trade(
        self, symbol: str, current_price: float, reason: str
    ) -> dict:
        """Close an open position."""
        if symbol not in self.positions:
            return {
                "success": False,
                "reason": f"No open position for {symbol}"
            }

        trade = self.positions[symbol]
        shares = trade["quantity"]
        entry_price = trade["entry_price"]
        commission = current_price * shares * BACKTEST_COMMISSION

        gross_pnl = (current_price - entry_price) * shares
        net_pnl = gross_pnl - trade["commission"] - commission
        pnl_pct = net_pnl / (entry_price * shares)

        update_data = {
            "exit_price": current_price,
            "exit_time": datetime.now().isoformat(),
            "pnl": round(net_pnl, 2),
            "pnl_pct": round(pnl_pct, 4),
            "status": "CLOSED",
            "exit_reason": reason,
        }
        update_trade(trade["trade_id"], update_data)

        trade_value = shares * current_price
        self.available_capital += trade_value - commission
        self.invested_capital -= shares * entry_price
        self.total_pnl += net_pnl
        self.current_capital += net_pnl

        self.risk_manager.record_trade_result(net_pnl)
        del self.positions[symbol]

        self.notifier.send_exit_alert(
            {**trade, "exit_price": current_price},
            reason,
            net_pnl
        )

        result_emoji = "💰" if net_pnl > 0 else "💸"
        logger.info(
            f"{result_emoji} PAPER TRADE CLOSED:\n"
            f"   ID: {trade['trade_id']} | {symbol}\n"
            f"   Entry: {self.currency}{entry_price:.2f} → "
            f"Exit: {self.currency}{current_price:.2f}\n"
            f"   P&L: {self.currency}{net_pnl:+.2f} ({pnl_pct:.2%})\n"
            f"   Reason: {reason}\n"
            f"   Available Capital: "
            f"{self.currency}{self.available_capital:.2f}"
        )

        return {"success": True, "pnl": net_pnl, "pnl_pct": pnl_pct}

    def monitor_positions(self, current_prices: dict) -> list:
        """Check all open positions against current prices."""
        exits = []
        symbols_to_close = []

        for symbol, trade in list(self.positions.items()):
            if symbol not in current_prices:
                continue

            current_price = current_prices[symbol]

            # Update trailing stop
            new_trailing = self.risk_manager.update_trailing_stop(
                current_price=current_price,
                current_trailing_stop=trade["trailing_stop"],
                direction="long",
                atr=None
            )
            trade["trailing_stop"] = new_trailing

            # Check exit conditions
            exit_check = self.risk_manager.check_exit_conditions(
                current_price, trade
            )

            if exit_check["should_exit"]:
                symbols_to_close.append({
                    "symbol": symbol,
                    "price": current_price,
                    "reason": exit_check["reason"]
                })
            else:
                # Log current status
                pnl_now = (
                    (current_price - trade["entry_price"]) *
                    trade["quantity"]
                )
                logger.info(
                    f"👁️ Monitoring {symbol}: "
                    f"Price={self.currency}{current_price:.2f} | "
                    f"Entry={self.currency}{trade['entry_price']:.2f} | "
                    f"P&L={self.currency}{pnl_now:+.2f} | "
                    f"Stop={self.currency}{trade['stop_loss']:.2f} | "
                    f"Target={self.currency}{trade['take_profit']:.2f}"
                )

        for item in symbols_to_close:
            result = self.close_trade(
                item["symbol"], item["price"], item["reason"]
            )
            if result["success"]:
                exits.append(item)

        return exits

    def get_portfolio_summary(self) -> dict:
        """Get current portfolio status."""
        total_value = self.available_capital + sum(
            pos["quantity"] * pos["entry_price"]
            for pos in self.positions.values()
        )

        return {
            "total_capital": round(total_value, 2),
            "available_capital": round(self.available_capital, 2),
            "invested_capital": round(self.invested_capital, 2),
            "total_pnl": round(self.total_pnl, 2),
            "total_pnl_pct": round(self.total_pnl / self.capital, 4),
            "open_positions": len(self.positions),
            "positions": list(self.positions.keys()),
            "mode": self.mode,
        }


# ─────────────────────────────────────────────────────────────
# TEST
# ─────────────────────────────────────────────────────────────
if __name__ == "__main__":
    from src.utils.database import initialize_database
    initialize_database()

    print("📝 Testing PaperTrader with capital persistence...")
    trader = PaperTrader(initial_capital=10000)

    print(f"\n💼 Portfolio summary:")
    portfolio = trader.get_portfolio_summary()
    print(f"   Total capital:   {CURRENCY_SYMBOL}{portfolio['total_capital']:,.2f}")
    print(f"   Available:       {CURRENCY_SYMBOL}{portfolio['available_capital']:,.2f}")
    print(f"   Total P&L:       {CURRENCY_SYMBOL}{portfolio['total_pnl']:+.2f}")
    print(f"   Open positions:  {portfolio['open_positions']}")
    if portfolio["positions"]:
        print(f"   Symbols:         {portfolio['positions']}")