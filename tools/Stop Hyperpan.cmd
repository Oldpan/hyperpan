@echo off
title Stop Hyperpan
where pwsh >nul 2>nul
if errorlevel 1 (
    powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0stop-hyperpan.ps1" %*
) else (
    pwsh -NoProfile -ExecutionPolicy Bypass -File "%~dp0stop-hyperpan.ps1" %*
)
echo.
pause
