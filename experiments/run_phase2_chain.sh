#!/bin/bash
# Drives the full Phase 2 experiment once transcript generation finishes:
#   wait for generation → extract all → build history cohort → rewire + compare.
cd "$(dirname "$0")/.." || exit 1

echo "[chain] waiting for transcript generation to finish..."
while pgrep -f "synthetic_generation.generate_transcripts" >/dev/null; do
    sleep 10
done
echo "[chain] generation done. transcript count:"
python3 -c "from config.db_config import get_connection; d=get_connection(); print('  transcripts:', d.execute('SELECT COUNT(*) FROM transcripts').fetchone()[0], 'unprocessed:', d.execute('SELECT COUNT(*) FROM transcripts WHERE processed=0').fetchone()[0]); d.close()"

echo "[chain] extracting unprocessed transcripts (ingestion agent)..."
python3 -c "
from agents.ingestion_agent import ingestion_agent
s={'errors':[],'token_usage':{},'metrics':{}}
ingestion_agent(s)
print('  extracted:', s['metrics'])
print('  errors:', len(s['errors']))
"

echo "[chain] building history cohort..."
python3 -m synthetic_generation.generate_history_cohort --n 30

echo "[chain] running Phase 1 vs Phase 2 comparison (with outcome rewire)..."
python3 -m experiments.phase2_comparison --rewire

echo "[chain] COMPLETE"
