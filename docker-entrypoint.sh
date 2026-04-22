#!/bin/bash
set -e

# Start the embedded Phoenix server unless something else provides one
# (e.g. compose sets EMBEDDED_PHOENIX=false and runs its own phoenix service).
if [ "${EMBEDDED_PHOENIX:-true}" = "true" ]; then
    phoenix serve &
fi

# Streamlit takes PID 1 via exec so SIGTERM/SIGINT from Docker propagate
# cleanly. When it exits, the container stops (any embedded phoenix is
# killed with it).
exec streamlit run streamlit_app.py \
    --server.address=0.0.0.0 \
    --server.port=8501
