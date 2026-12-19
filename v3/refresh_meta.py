"""After new 2026-27 games land: update player positions, 2026-27 team order per player, and the site's 'through' date."""
import json, glob, collections, datetime
RAW = 'data/raw/20262027'
pos = json.load(open('v3/positions.json'))
CHR = json.load(open('v3/season_teams_chrono.json'))
first = collections.defaultdict(dict); last_date = ''; n = 0
for f in sorted(glob.glob(RAW + '/*.json')):
    rec = json.load(open(f)); g = rec['pbp']
    if g.get('gameType', 2) != 2: continue
    n += 1; last_date = max(last_date, g.get('gameDate', ''))
    ab = {g['homeTeam']['id']: g['homeTeam']['abbrev'], g['awayTeam']['id']: g['awayTeam']['abbrev']}
    played = {x['playerId'] for x in rec['shifts']}; key = (g.get('gameDate', ''), g['id'])
    for r in g['rosterSpots']:
        pos[str(r['playerId'])] = r['positionCode']
        if r['playerId'] in played:
            t = ab[r['teamId']]; c = first[r['playerId']].get(t)
            if c is None or key < c: first[r['playerId']][t] = key
CHR['20262027'] = {str(p): [t for t, _ in sorted(v.items(), key=lambda kv: kv[1])] for p, v in first.items()}
json.dump(pos, open('v3/positions.json', 'w')); json.dump(CHR, open('v3/season_teams_chrono.json', 'w'))
d = datetime.date.fromisoformat(last_date)
json.dump(dict(through=last_date, through_label=f"{d.strftime('%b.') if d.month not in (5, 6, 7) else d.strftime('%B')} {d.day}, {d.year}".replace('Sep.', 'Sept.'), games=n,
               updated=datetime.datetime.now(datetime.timezone.utc).strftime('%Y-%m-%dT%H:%MZ')), open('site/meta.json', 'w'), indent=1)
print('games', n, 'through', last_date)
