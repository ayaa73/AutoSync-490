#!/bin/sh
cd "$(dirname "$0")" || exit 1
"$(command -v python3 || command -v python)" scripts/run_gui.py "$@"
printf "Press Enter to close this window. "; read _
