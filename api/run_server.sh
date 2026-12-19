#!/bin/bash
# Start the ticket classification API locally.
#
# Usage: ./run_server.sh
# Then open http://localhost:8000/docs for interactive API docs.

set -e

cd "$(dirname "$0")"

echo "Checking dependencies..."
python3 -c "import fastapi, torch, transformers, peft" || {
    echo "Missing dependencies. Install with: pip install -r ../requirements.txt"
    exit 1
}

if [ -d "../training/adapter" ]; then
    echo "Adapter found: ../training/adapter"
else
    echo "No adapter found — the API will fall back to the base model only."
fi

echo
echo "Starting API at http://localhost:8000 (docs at /docs)"
echo "Press Ctrl+C to stop."
echo

python3 -m uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
