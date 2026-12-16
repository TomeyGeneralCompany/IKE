@echo off
cd /d "%~dp0"
where py >nul 2>nul
if errorlevel 1 (
    python talk_to_ike.py %*
) else (
    py -3 talk_to_ike.py %*
)
if errorlevel 1 pause
