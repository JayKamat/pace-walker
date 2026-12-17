@echo off
rem Double-click to play this demo live (Windows). Simulation only.
cd /d "%~dp0.."
uv run pace demo blind-vs-lidar %*
pause
