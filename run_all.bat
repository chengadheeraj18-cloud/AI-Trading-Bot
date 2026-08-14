@echo off
cd C:\TradingBot
start cmd /k "cd C:\TradingBot && python main.py --mode paper"
timeout /t 10 /nobreak
start cmd /k "cd C:\TradingBot && streamlit run src\dashboard\dashboard.py"