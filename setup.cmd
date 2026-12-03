@echo off
setlocal
powershell.exe -NoLogo -NoProfile -File "%~dp0run.ps1" -Maintenance setup %*
exit /b %errorlevel%
