import json, os, sys, time, datetime as dt, requests, collections, glob, pandas as pd
from concurrent.futures import ThreadPoolExecutor
S = requests.Session(); RAW = 'data/raw/20262027'
def get(u, tries=5):
    """JSON from the NHL API, or None. Waits 2, 4, 8, 16 s between tries and logs why a request failed."""
    for k in range(tries):
        why = ''
        try:
            r = S.get(u, timeout=40)
            if r.status_code == 200: return r.json()
            why = f'HTTP {r.status_code}'
            if r.status_code == 429 and r.headers.get('Retry-After', '').isdigit():
                time.sleep(min(int(r.headers['Retry-After']), 60))
        except Exception as e: why = type(e).__name__
        if k < tries - 1: time.sleep(2 ** (k + 1))
    print(f'  request failed after {tries} tries ({why}): {u}', flush=True)
    return None
import re, html as H
def gett(u):
    for k in range(4):
        try:
            r = S.get(u, timeout=40)
            if r.status_code == 200: return r.content.decode('latin-1', 'ignore')
        except Exception: pass
        time.sleep(1 + k)
    return ''
def html_shifts(g, gid):
    out = []
    for side, team in (('TH', g['homeTeam']['id']), ('TV', g['awayTeam']['id'])):
        h = gett(f'https://www.nhl.com/scores/htmlreports/20262027/{side}{str(gid)[4:]}.HTM')
        num2pid = {r['sweaterNumber']: r['playerId'] for r in g['rosterSpots'] if r['teamId'] == team}; cur = None
        for tr in re.findall(r'<tr[^>]*>(.*?)</tr>', h, re.S):
            if 'playerHeading' in tr:
                m = re.search(r'>\s*(\d+)\s+[^<]*,', tr); cur = num2pid.get(int(m.group(1))) if m else None; continue
            tds = [H.unescape(re.sub('<[^>]+>', '', t)).strip() for t in re.findall(r'<td[^>]*>(.*?)</td>', tr, re.S)]
            if cur and len(tds) >= 5 and tds[0].isdigit() and '/' in tds[2]:
                out.append(dict(playerId=cur, teamId=team, period=4 if tds[1] == 'OT' else int(tds[1]), startTime=tds[2].split('/')[0].strip(), endTime=tds[3].split('/')[0].strip(), typeCode=517))
    return out

have = {int(os.path.basename(f)[:10]) for f in glob.glob(f'{RAW}/*.json')}
def one(n):
    gid = 2026020000 + n
    if gid in have: return None
    g = get(f'https://api-web.nhle.com/v1/gamecenter/{gid}/play-by-play')
    if not g or g.get('gameState') not in ('OFF', 'FINAL'): return None
    sh = (get(f'https://api.nhle.com/stats/rest/en/shiftcharts?cayenneExp=gameId={gid}') or {}).get('data', [])
    src = 'api'
    if len(sh) < 300:                      # NHL shiftcharts feed returns nothing for 2026-27 since mid-Dec 2026: use the HTML TOI reports
        sh = html_shifts(g, gid); src = 'html'
    if len(sh) < 300: return ('noshift', gid)
    json.dump(dict(pbp=g, shifts=sh, shift_source=src), open(f'{RAW}/{gid}.json', 'w'))
    rr = (get(f'https://api-web.nhle.com/v1/gamecenter/{gid}/right-rail') or {}).get('gameInfo', {})
    return ('ok', dict(season=20262027, game_id=gid, home_coach=(rr.get('homeTeam', {}).get('headCoach') or {}).get('default'),
                       away_coach=(rr.get('awayTeam', {}).get('headCoach') or {}).get('default'), home_team=g['homeTeam']['abbrev'], away_team=g['awayTeam']['abbrev']))
# only games already played: walk the schedule a week at a time from the season start (Sep 29) to today
# (about 12 requests), instead of asking for all 1,312 game ids every night
played, d, today = set(), dt.date(2026, 9, 27), dt.datetime.now(dt.timezone.utc).date()
while d <= today:
    wk = get(f'https://api-web.nhle.com/v1/schedule/{d.isoformat()}')
    if wk is None:                          # schedule unavailable: fall back to checking every id
        played = set(range(2026020001, 2026021313)); break
    for day in wk.get('gameWeek', []):
        for gm in day.get('games', []):
            if gm.get('gameType') == 2 and gm.get('gameState') in ('OFF', 'FINAL'): played.add(gm['id'])
    d += dt.timedelta(days=7)
todo = sorted(g - 2026020000 for g in played if g not in have)
print('played games', len(played), 'to fetch', len(todo))
with ThreadPoolExecutor(8) as ex: R = [r for r in ex.map(one, todo) if r]
new = [r[1] for r in R if r[0] == 'ok']; print('new games', len(new), 'no shifts', [r[1] for r in R if r[0] == 'noshift'])
if new:
    for fn in ('data/coaches/coaches_by_game_2021-2027.csv', 'data/coaches/coaches_by_game_2026-27.csv'):
        C = pd.read_csv(fn); C = pd.concat([C, pd.DataFrame(new)[C.columns]]).drop_duplicates('game_id', keep='last'); C.to_csv(fn, index=False)
    print('coach missing', sum(r['home_coach'] is None or r['away_coach'] is None for r in new))
# current rosters
# current rosters; if a request fails, keep that part of the last saved rosters instead of stopping
try: prev = json.load(open('v3/current_team.json')).get('roster', {})
except Exception: prev = {}
st = get('https://api-web.nhle.com/v1/standings/now')
if st and st.get('standings'): teams = [t['teamAbbrev']['default'] for t in st['standings']]
else:
    teams = sorted(set(prev.values()))
    print('standings unavailable: using the', len(teams), 'teams in the last saved rosters', flush=True)
roster = {}
for t in teams:
    r = get(f'https://api-web.nhle.com/v1/roster/{t}/current')
    if not r:
        print('roster unavailable for', t, ': keeping the last saved one', flush=True)
        roster.update({p: tm for p, tm in prev.items() if tm == t}); continue
    for grp in ('forwards', 'defensemen', 'goalies'):
        for p in r.get(grp, []): roster[str(p['id'])] = t
last = {}
for f in sorted(glob.glob(f'{RAW}/*.json')):
    g = json.load(open(f))['pbp']; ab = {g['homeTeam']['id']: g['homeTeam']['abbrev'], g['awayTeam']['id']: g['awayTeam']['abbrev']}
    for r in g.get('rosterSpots', []): last[str(r['playerId'])] = ab.get(r['teamId'], '?')
json.dump(dict(roster=roster, last_game=last, pulled='2026-12-14'), open('v3/current_team.json', 'w'))
print('teams', len(teams), 'rostered players', len(roster), 'raw games', len(glob.glob(f'{RAW}/*.json')))
