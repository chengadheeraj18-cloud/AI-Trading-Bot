@echo off
echo ============================================
echo   AI TRADING BOT — QUICK START SETUP
echo ============================================
echo.

cd C:\TradingBot

echo [1/5] Installing Python libraries...
pip install -r requirements.txt
echo.

echo [2/5] Creating database...
python -c "from src.utils.database import initialize_database; initialize_database(); print('Database ready!')"
echo.

echo [3/5] Testing data download...
python main.py --mode test
echo.

echo [4/5] Training AI models (this takes 2-5 minutes)...
python main.py --mode train --symbol SPY
echo.

echo [5/5] Running backtest to verify strategy...
python main.py --mode backtest --symbol SPY
echo.

echo ============================================
echo   SETUP COMPLETE!
echo ============================================
echo.
echo To start paper trading:    python main.py --mode paper
echo To open dashboard:         streamlit run src\dashboard\dashboard.py
echo To run backtest:           python main.py --mode backtest
echo.
pause