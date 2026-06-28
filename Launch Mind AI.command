#!/bin/bash
#
# Launch Mind AI — Collections Intelligence dashboard.
# Double-click in Finder, or run:  ./Launch\ Mind\ AI.command
#
# On first run it creates the local database (free — no API calls).
# It does NOT generate transcripts (the only step that spends money); run
#   python3 -m synthetic_generation.generate_transcripts
# yourself when you want the transcript-dependent panels populated.

# Move to the project directory (handles spaces in the path).
cd "$(dirname "$0")" || exit 1

echo "=================================================="
echo "  Mind AI — Collections Intelligence"
echo "=================================================="

# Activate a virtualenv if the project has one, else use system python3.
if [ -d "venv" ]; then
    # shellcheck disable=SC1091
    source venv/bin/activate
elif [ -d ".venv" ]; then
    # shellcheck disable=SC1091
    source .venv/bin/activate
fi

PY=python3

# Confirm Streamlit is available before doing anything else.
if ! $PY -c "import streamlit" 2>/dev/null; then
    echo
    echo "Streamlit is not installed. Install dependencies first:"
    echo "    pip install -r requirements.txt"
    echo
    read -r -p "Press Return to close..."
    exit 1
fi

# First-run setup: create the DB with the two free steps only (no API spend).
if [ ! -f "data/collections.db" ]; then
    echo
    echo "First run — building the database (free, no API calls)..."
    $PY -m synthetic_generation.generate_accounts || { echo "Account generation failed."; read -r -p "Press Return..."; exit 1; }
    $PY -c "from config.db_config import get_connection; from layers.layer1_scoring.model_train import bootstrap_first_model; print('bootstrap model:', bootstrap_first_model(get_connection()))" \
        || { echo "Bootstrap failed."; read -r -p "Press Return..."; exit 1; }
    echo "Database ready."
fi

echo
echo "Launching dashboard at http://localhost:8520"
echo "(A browser tab should open automatically. Press Ctrl+C here to stop.)"
echo

# Port + theme come from .streamlit/config.toml (port 8520, browser auto-opens).
$PY -m streamlit run dashboard/app.py
