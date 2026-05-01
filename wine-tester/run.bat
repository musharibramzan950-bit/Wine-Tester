@echo off
echo Installing dependencies...
pip install -r requirements.txt
echo.
echo Starting Wine Tester...
echo Open: http://127.0.0.1:5000
echo.
python app.py
pause
