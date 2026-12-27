@echo off
title Start Hyperpan
where pwsh >nul 2>nul
if errorlevel 1 (
    powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0start-hyperpan.ps1" %*
) else (
    pwsh -NoProfile -ExecutionPolicy Bypass -File "%~dp0start-hyperpan.ps1" %*
)
echo.
pause
