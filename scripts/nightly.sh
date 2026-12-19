#!/usr/bin/env bash
# Nightly refresh of the 2026-27 transition RAPM site.
# Run from the repository root. The model code expects the repo at /home/claude (the workflow links it there).
set -euo pipefail
cd "$(dirname "$0")/.."
export NEWHMM=1 PPT=1 FILT=1 RECAL=1
S=20262027
mkdir -p data/raw/$S data/ppt_compact out/v3
log() { echo "[$(date -u +%H:%M:%S)] $*"; }

log "Unpack saved games and goal tracking"
for f in data/raw_gz/$S/*.json.gz; do
  out="data/raw/$S/$(basename "$f" .gz)"; [ -f "$out" ] || gunzip -c "$f" > "$out"
done
[ -f data/ppt_compact/$S.jsonl ] || gunzip -c data/ppt_compact_gz/$S.jsonl.gz > data/ppt_compact/$S.jsonl
before=$(ls data/raw/$S | wc -l)

log "Fetch new games, shifts (feed or HTML reports), coaches and current rosters"
python3 v3/update_2627.py
after=$(ls data/raw/$S | wc -l)
log "Games: $before -> $after"
if [ "$after" -eq "$before" ] && [ "${FORCE:-0}" != "1" ]; then
  log "No new games; rosters refreshed only"
  exit 0
fi

log "Fetch EDGE goal tracking for new goals and rebuild this season's tracking cases"
python3 v3/ppt_fetch_all.py $S data/raw/$S
PPT_SEASONS=$S python3 v3/ppt_cases.py

log "Zone model and rows for $S"
python3 v3/extract.py rows $S
python3 v3/territory_extract.py $S

log "Fit: 3-season window (2024-25 to now)"
python3 v3/territory_fit.py pooled3 3e4
cp out/v3/territory_rapm_pooled3.csv out/v3/territory_rapm_pooled3_v8.csv
python3 v3/run_pooled.py 0 600 pooled3
python3 v3/run_pooled.py 1 1000 pooled3

log "Fit: $S alone"
python3 v3/territory_fit.py season 3e4 $S
python3 v3/run_pooled.py 0 600 $S
python3 v3/run_pooled.py 1 1000 $S

log "Site data"
python3 v3/refresh_meta.py
python3 v3/build_views.py cur 2627

log "Save new games and tracking back to the repo"
for f in data/raw/$S/*.json; do
  gz="data/raw_gz/$S/$(basename "$f").gz"; [ -f "$gz" ] || gzip -c -6 "$f" > "$gz"
done
gzip -c -6 data/ppt_compact/$S.jsonl > data/ppt_compact_gz/$S.jsonl.gz
log "Done"
