#!/bin/zsh
# Double-click to play this demo live (simulation only).
cd "${0:A:h}/.." || exit 1
.venv/bin/python -m pace demo blind-vs-lidar "$@"
