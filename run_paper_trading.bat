@echo off
title AI Trading Bot - Paper Trading Mode
cd C:\TradingBot
echo ============================================
echo   AI TRADING BOT - PAPER TRADING MODE
echo ============================================
echo   Starting bot... Press Ctrl+C to stop
echo   Dashboard: http://localhost:8501
echo ============================================
echo.
python main.py --mode paper
pause