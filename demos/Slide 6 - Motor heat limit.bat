@echo off
rem Double-click to play this demo live (Windows). Simulation only.
cd /d "%~dp0.."
uv run pace demo motor-heat %*
pause
