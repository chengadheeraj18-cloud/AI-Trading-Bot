# =============================================================
# MAIN BOT CONTROLLER
# This is the brain that runs everything together.
# Run this file to start the trading bot!
#
# How to run:
#   python main.py --mode paper      ← Safe: fake money
#   python main.py --mode real       ← DANGEROUS: real money
#   python main.py --mode backtest   ← Test on history
#   python main.py --mode train      ← Train AI
#   python main.py --mode dashboard  ← Open dashboard
# =============================================================

import argparse
import sys
import time
import schedule
from datetime import datetime
from loguru import logger
import pytz

sys.path.append("C:/TradingBot")

from config.config import *
from src.utils.database import initialize_database, get_daily_stats
from src.data.data_collector import DataCollector
from src.indicators.technical_indicators import TechnicalIndicators
from src.ai.ml_predictor import MLPredictor
from src.trading.signal_generator import SignalGenerator
from src.trading.paper_trader import PaperTrader
from src.trading.backtester import Backtester
from src.risk.risk_manager import RiskManager
from src.notifications.telegram_notifier import TelegramNotifier


# ─────────────────────────────────────────────────────────────
# LOGGING SETUP
# ─────────────────────────────────────────────────────────────
logger.remove()
logger.add(
    sys.stdout,
    format="<green>{time:HH:mm:ss}</green> | <level>{level: <8}</level> | {message}",
    level="INFO",
    colorize=True
)
logger.add(
    LOG_FILE,
    rotation="50 MB",
    retention="30 days",
    level="DEBUG"
)


# ─────────────────────────────────────────────────────────────
# TRADING BOT CLASS
# ─────────────────────────────────────────────────────────────
class TradingBot:
    """
    Main orchestrator that runs the complete trading pipeline.
    """

    def __init__(self, mode: str = "paper"):
        self.mode = mode
        logger.info(f"\n{'='*50}")
        logger.info(f"🤖 AI TRADING BOT STARTING")
        logger.info(f"{'='*50}")
        logger.info(f"📅 Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        logger.info(f"🎭 Mode: {mode.upper()}")
        logger.info(f"💰 Initial Capital: {CURRENCY_SYMBOL}{INITIAL_CAPITAL:,.2f}")
        logger.info(f"📌 Watchlist: {', '.join(WATCHLIST)}")
        logger.info(f"⏱️  Timeframe: {PRIMARY_TIMEFRAME}")
        logger.info(
            f"🕐 Market: {MARKET_OPEN_HOUR}:{MARKET_OPEN_MINUTE:02d} - "
            f"{MARKET_CLOSE_HOUR}:{MARKET_CLOSE_MINUTE:02d} ({TIMEZONE})"
        )
        logger.info(f"{'='*50}\n")

        # Initialize all components
        initialize_database()

        self.collector = DataCollector()
        self.indicators = TechnicalIndicators()
        self.predictor = MLPredictor()
        self.signal_gen = SignalGenerator()
        self.notifier = TelegramNotifier()

        if mode in ["paper", "real"]:
            # PaperTrader loads real capital from DB automatically
            self.trader = PaperTrader(initial_capital=INITIAL_CAPITAL)
            real_capital = self.trader.current_capital
            self.risk_manager = RiskManager(
                capital=real_capital, mode=mode
            )
        else:
            self.risk_manager = RiskManager(
                capital=INITIAL_CAPITAL, mode=mode
            )
            real_capital = INITIAL_CAPITAL

        # Try to load pre-trained models
        if not self.predictor.load_models():
            logger.warning(
                "⚠️ No pre-trained models found. Run --mode train first!"
            )

        logger.info("✅ All systems initialized!")
        logger.info(
            f"💼 Current Capital: {CURRENCY_SYMBOL}{real_capital:,.2f}"
        )

        # Send startup notification with REAL capital
        self.notifier.send_startup_message(mode, real_capital)

    def run_trading_cycle(self):
        """One complete trading cycle."""
        logger.info(f"\n{'─'*40}")
        logger.info(f"🔄 TRADING CYCLE — {datetime.now().strftime('%H:%M:%S')}")
        logger.info(f"{'─'*40}")

        # Check if market is open
        if not self._is_market_open():
            logger.info("💤 Market is closed. Skipping cycle.")
            return

        # Check if we should force close positions before market close
        if FORCE_CLOSE_BEFORE_MARKET_CLOSE:
            self._check_force_close()

        # Check risk limits
        can_trade, reason = self.risk_manager.can_trade()
        if not can_trade:
            logger.warning(f"⛔ Trading blocked: {reason}")

        # Get current prices for all positions
        current_prices = {}
        for symbol in WATCHLIST:
            try:
                quote = self.collector.get_latest_quote(symbol)
                if quote.get("price"):
                    current_prices[symbol] = quote["price"]
            except Exception as e:
                logger.error(f"❌ Price error for {symbol}: {e}")

        # Monitor open positions
        if hasattr(self, "trader") and current_prices:
            exits = self.trader.monitor_positions(current_prices)
            if exits:
                logger.info(f"📤 {len(exits)} positions closed")

        # Look for new signals
        if can_trade:
            for symbol in WATCHLIST:
                try:
                    self._analyze_symbol(symbol)
                    time.sleep(2)
                except Exception as e:
                    logger.error(f"❌ Error analyzing {symbol}: {e}")
                    self.notifier.send_error_alert(
                        str(e), f"analyze_{symbol}"
                    )

        # Log portfolio status
        if hasattr(self, "trader"):
            portfolio = self.trader.get_portfolio_summary()
            logger.info(
                f"💼 Portfolio: "
                f"Capital={CURRENCY_SYMBOL}{portfolio['total_capital']:,.2f} | "
                f"P&L={CURRENCY_SYMBOL}{portfolio['total_pnl']:+.2f} "
                f"({portfolio['total_pnl_pct']:.2%}) | "
                f"Positions: {portfolio['open_positions']}"
            )

        logger.info("✅ Trading cycle complete\n")

    def _analyze_symbol(self, symbol: str):
        """Analyze one symbol and execute if signal found."""
        # Don't open new position if already have one
        if hasattr(self, "trader") and symbol in self.trader.positions:
            return

        # timeframe to period mapping
        period_map = {
            "15m": ("60d", "15m"),
            "1h":  ("60d", "1h"),
            "1d":  ("1y",  "1d"),
            "5m":  ("5d",  "5m"),
        }
        period, interval = period_map.get(PRIMARY_TIMEFRAME, ("60d", "1h"))

        df = self.collector.download_historical_data(
            symbol, period=period, interval=interval
        )

        if df.empty or len(df) < 50:
            return

        df = self.indicators.add_all_indicators(df)

        signal = self.signal_gen.generate_signal(
            df, symbol, PRIMARY_TIMEFRAME,
            include_ai=self.predictor.is_trained,
            include_sentiment=True
        )

        if (signal["signal"] in ["BUY", "SELL"] and
                signal["score"] >= MIN_SIGNAL_SCORE):
            if hasattr(self, "trader"):
                result = self.trader.open_trade(signal, df)
                if result.get("success"):
                    logger.info(
                        f"✅ Trade opened: {symbol} {signal['signal']}"
                    )
                else:
                    logger.info(
                        f"⏸️ Trade blocked: {result.get('reason', 'Unknown')}"
                    )

    def _check_force_close(self):
        """Force close all positions before market close."""
        try:
            tz = pytz.timezone(TIMEZONE)
            now = datetime.now(tz)

            force_close_time = now.replace(
                hour=MARKET_CLOSE_HOUR,
                minute=MARKET_CLOSE_MINUTE - FORCE_CLOSE_MINUTES_BEFORE,
                second=0
            )

            if now >= force_close_time and hasattr(self, "trader"):
                if self.trader.positions:
                    logger.info(
                        "⏰ Force closing all positions before market close..."
                    )
                    for symbol in list(self.trader.positions.keys()):
                        quote = self.collector.get_latest_quote(symbol)
                        price = quote.get("price", 0)
                        if price > 0:
                            self.trader.close_trade(
                                symbol, price,
                                "Force close — market ending"
                            )
        except Exception as e:
            logger.error(f"❌ Force close error: {e}")

    def _is_market_open(self) -> bool:
        """Check if market is currently open."""
        try:
            tz = pytz.timezone(TIMEZONE)
            now = datetime.now(tz)

            # Check weekday (Monday=0, Sunday=6)
            if now.weekday() >= 5:
                return False

            market_open = now.replace(
                hour=MARKET_OPEN_HOUR,
                minute=MARKET_OPEN_MINUTE,
                second=0
            )
            market_close = now.replace(
                hour=MARKET_CLOSE_HOUR,
                minute=MARKET_CLOSE_MINUTE,
                second=0
            )

            return market_open <= now <= market_close
        except Exception:
            return True

    def send_daily_report(self):
        """Generate and send end-of-day summary."""
        try:
            stats = get_daily_stats()
            portfolio = (
                self.trader.get_portfolio_summary()
                if hasattr(self, "trader") else {}
            )

            if not stats.empty and len(stats) > 0:
                row = stats.iloc[0]
                self.notifier.send_daily_report({
                    "total_trades": int(row.get("total_trades") or 0),
                    "winning_trades": int(row.get("winning_trades") or 0),
                    "losing_trades": int(row.get("losing_trades") or 0),
                    "net_pnl": float(row.get("total_pnl") or 0),
                    "best_trade_pnl": float(row.get("best_trade") or 0),
                    "worst_trade_pnl": float(row.get("worst_trade") or 0),
                    "win_rate": float(row.get("winning_trades") or 0) / max(
                        int(row.get("total_trades") or 1), 1
                    ),
                    "capital_end": portfolio.get(
                        "total_capital", INITIAL_CAPITAL
                    ),
                })
            else:
                # No trades today — send simple summary
                self.notifier.send_message(
                    f"📊 <b>DAILY REPORT</b>\n\n"
                    f"📅 {datetime.now().strftime('%A, %B %d %Y')}\n\n"
                    f"📭 No trades taken today\n"
                    f"💼 Capital: {CURRENCY_SYMBOL}"
                    f"{portfolio.get('total_capital', INITIAL_CAPITAL):,.2f}"
                )

            self.risk_manager.reset_daily_stats()

        except Exception as e:
            logger.error(f"❌ Daily report error: {e}")

    def run_scheduler(self):
        """Set up and run the task scheduler."""
        logger.info("⏰ Setting up scheduler...")

        schedule.every(SCAN_INTERVAL_MINUTES).minutes.do(
            self.run_trading_cycle
        )
        schedule.every().day.at(
            f"{DAILY_REPORT_HOUR:02d}:00"
        ).do(self.send_daily_report)

        logger.info(
            f"✅ Scheduler running — checking every "
            f"{SCAN_INTERVAL_MINUTES} minutes"
        )
        logger.info("Press Ctrl+C to stop\n")

        # Run once immediately
        self.run_trading_cycle()

        while True:
            try:
                schedule.run_pending()
                time.sleep(30)
            except KeyboardInterrupt:
                logger.info("\n🛑 Bot stopped by user")
                break
            except Exception as e:
                logger.error(f"❌ Scheduler error: {e}")
                self.notifier.send_error_alert(str(e), "scheduler")
                time.sleep(60)


# ─────────────────────────────────────────────────────────────
# COMMAND LINE INTERFACE
# ─────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(description="AI Trading Bot")
    parser.add_argument(
        "--mode",
        choices=["paper", "real", "backtest", "train", "dashboard", "test"],
        default="paper",
        help="Run mode"
    )
    parser.add_argument(
        "--symbol", default=PRIMARY_STOCK, help="Stock symbol"
    )
    parser.add_argument(
        "--start", default=BACKTEST_START_DATE, help="Backtest start date"
    )
    parser.add_argument(
        "--end", default=BACKTEST_END_DATE, help="Backtest end date"
    )

    args = parser.parse_args()

    print(f"""
╔══════════════════════════════════════════════════════╗
║          🤖 AI TRADING BOT v1.0                      ║
║          Mode: {args.mode.upper():<38}║
╚══════════════════════════════════════════════════════╝
⚠️  DISCLAIMER: For educational purposes only.
    Past performance does not guarantee future results.
    Always paper trade first!
══════════════════════════════════════════════════════
    """)

    if args.mode == "dashboard":
        import subprocess
        logger.info("🖥️ Opening dashboard...")
        subprocess.run(["streamlit", "run", "src/dashboard/dashboard.py"])

    elif args.mode == "train":
        logger.info("🎓 Starting AI model training...")
        initialize_database()
        collector = DataCollector()
        indicators = TechnicalIndicators()
        predictor = MLPredictor()

        logger.info(f"📥 Downloading training data for {args.symbol}...")
        df = collector.download_historical_data(
            args.symbol, period="2y", interval="1d"
        )

        logger.info("📐 Calculating indicators...")
        df = indicators.add_all_indicators(df)

        logger.info("🎓 Training models...")
        results = predictor.train(df)

        print("\n📊 Training Results:")
        for model, acc in results.items():
            print(f"   {model}: {acc:.2%}")
        print(f"\n✅ Models saved! Now run with --mode paper")

    elif args.mode == "backtest":
        logger.info("⏪ Starting backtest...")
        initialize_database()
        backtester = Backtester()
        backtester.run(
            symbol=args.symbol,
            start_date=args.start,
            end_date=args.end,
            timeframe="1d"
        )

    elif args.mode == "test":
        logger.info("🧪 Running system test...")
        initialize_database()

        collector = DataCollector()
        df = collector.download_historical_data(
            WATCHLIST[0], period="1mo", interval="1d"
        )
        print(f"✅ Data collection: {len(df)} rows downloaded for {WATCHLIST[0]}")

        indicators = TechnicalIndicators()
        df = indicators.add_all_indicators(df)
        print(f"✅ Indicators: {df.shape[1]} columns calculated")

        from src.utils.database import get_all_trades
        trades = get_all_trades()
        print(f"✅ Database: Connected ({len(trades)} trades stored)")

        print(
            f"✅ Config: {CURRENCY_SYMBOL}{INITIAL_CAPITAL:,.2f} capital | "
            f"{PRIMARY_TIMEFRAME} timeframe | "
            f"Market {MARKET_OPEN_HOUR}:{MARKET_OPEN_MINUTE:02d}-"
            f"{MARKET_CLOSE_HOUR}:{MARKET_CLOSE_MINUTE:02d} {TIMEZONE}"
        )

        print(f"\n🎉 All systems working! Ready to trade.")
        print(f"Next step: python main.py --mode train")

    elif args.mode in ["paper", "real"]:
        if args.mode == "real":
            confirm = input(
                "\n⚠️  REAL MONEY MODE!\n"
                "This will use REAL money!\n"
                "Type 'I UNDERSTAND THE RISK' to continue: "
            )
            if confirm != "I UNDERSTAND THE RISK":
                print("❌ Cancelled. Good choice — always paper trade first!")
                return

        bot = TradingBot(mode=args.mode)
        bot.run_scheduler()


if __name__ == "__main__":
    main()