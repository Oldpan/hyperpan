@echo off
rem Installs Hyperpan: runs install.ps1 next to this file (pwsh if installed, else Windows PowerShell).
rem Options pass through, e.g. "Install Hyperpan.cmd" -Target D:\Hyperpan; set HYPERPAN_NO_PAUSE=1 to skip the pause.
title Install Hyperpan
where pwsh >nul 2>nul
if errorlevel 1 (
    powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0install.ps1" %*
) else (
    pwsh -NoProfile -ExecutionPolicy Bypass -File "%~dp0install.ps1" %*
)
set HYPERPAN_EXIT=%errorlevel%
echo.
if not defined HYPERPAN_NO_PAUSE pause
exit /b %HYPERPAN_EXIT%
