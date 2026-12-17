@echo off
rem Double-click to open the PACE demo menu (Windows). Simulation only.
cd /d "%~dp0.."
uv run pace demo %*
pause
