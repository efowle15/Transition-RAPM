"""Add current_team (NHL current rosters as of the pull; fallback = team in the player's most recent 2026-27 game; else 'none') to rating files."""
import json, sys, pandas as pd
C = json.load(open('/home/claude/v3/current_team.json'))
def cur(pid):
    pid = str(int(pid)); return C['roster'].get(pid) or (C['last_game'].get(pid, 'none') + '*' if pid in C['last_game'] else 'none')
for fn in sys.argv[1:]:
    d = pd.read_csv(fn); d.insert(2 if 'name' in d.columns[:2] else 1, 'current_team', d.player_id.map(cur)) if 'current_team' not in d.columns else None
    d.to_csv(fn, index=False); print(fn, d.current_team.value_counts().head(3).to_dict())
