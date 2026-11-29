@echo off
cd /d "%~dp0"
echo Monte Carlo optimizer (terminal only, no web page).
echo Press Ctrl+C to stop - progress is saved and the next run resumes from it.
echo.
python mc_optimize.py --forever %*
pause
