"""Download EDGE goal tracking for every 5v5 goal in cached games of a season; keep a compact copy:
per goal: frame timestamps, puck x/y (feet, rink-centered), player ids on ice per frame. -> data/ppt_compact/{season}.jsonl"""
import json, glob, os, sys, time, subprocess, tempfile
season, cache = sys.argv[1], sys.argv[2]
os.makedirs('/home/claude/data/ppt_compact', exist_ok=True); out = f'/home/claude/data/ppt_compact/{season}.jsonl'
done = set()
if os.path.exists(out):
    for l in open(out): r = json.loads(l); done.add((r['game'], r['ev']))
fo = open(out, 'a'); n = miss = 0; tmp = tempfile.mktemp(suffix='.json')
for f in sorted(glob.glob(cache + '/*.json')):
    try: g = json.load(open(f))['pbp']
    except Exception: continue
    if g.get('gameType', 2) != 2: continue
    for p in g['plays']:
        if p['typeDescKey'] != 'goal' or p.get('situationCode') != '1551' or p['periodDescriptor'].get('periodType') == 'SO': continue
        key = (int(g['id']), int(p['eventId']))
        if key in done: continue
        url = f"https://wsr.nhle.com/sprites/{season}/{g['id']}/ev{p['eventId']}.json"
        r = subprocess.run(['curl', '-s', '-m', '30', '-o', tmp, '-w', '%{http_code}', '-H', 'Referer: https://www.nhl.com/', '-H', 'User-Agent: Mozilla/5.0', url], capture_output=True, text=True)
        if r.stdout.strip() != '200': miss += 1; continue
        try: fr = json.load(open(tmp))
        except Exception: miss += 1; continue
        def puck(x):
            try: e = x['onIce']['1']; return [round(float(e['x']) / 12 - 100, 2), round(float(e['y']) / 12 - 42.5, 2)]
            except Exception: return None
        def players(x):
            try: return sorted(int(e['playerId']) for e in x.get('onIce', {}).values() if isinstance(e, dict) and str(e.get('playerId', '')).isdigit())
            except Exception: return []
        try:
            ts = [x.get('timeStamp') for x in fr]; pk = [puck(x) for x in fr]; pl = [players(x) for x in fr]
        except Exception: miss += 1; continue
        fo.write(json.dumps(dict(game=key[0], ev=key[1], ts=ts, puck=pk, players=pl)) + '\n'); n += 1
        time.sleep(0.1)
fo.close(); print(season, 'saved', n, 'missing', miss, flush=True)
