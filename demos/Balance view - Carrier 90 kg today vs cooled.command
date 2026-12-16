#!/bin/zsh
# Double-click to play this demo live with shadows and balance markers (simulation only).
cd "${0:A:h}/.." || exit 1
.venv/bin/python -m pace demo carrier-90kg --cinematic "$@"
