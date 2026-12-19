"""Build calibration cases from compact goal tracking: for each tracked second before a 5v5 goal, the gap that contains it
(with line-change observations) and the true zone at the end of that second.
Clock alignment: pbp goal time = clock at the whistle; end of second (tg - back) = frame gi + 15 - 10*back, gi = first frame with the puck in the net."""
import sys, os, json, glob, pickle, collections, numpy as np
sys.argv = ['x', 'rows', '20252026']; sys.path.insert(0, '/home/claude/v3')
import extract as E, zone2
C = {'20232024': 'data/raw/20232024', '20242025': 'data/raw/20242025', '20252026': 'deliver/full2526/raw', '20262027': 'data/raw/20262027'}
ONLY = [x for x in os.environ.get('PPT_SEASONS', '').split(',') if x]
out = pickle.load(open('/home/claude/v3/ppt_cases.pkl', 'rb')) if ONLY and os.path.exists('/home/claude/v3/ppt_cases.pkl') else {}
for s, d in C.items():
    if ONLY and s not in ONLY: continue
    goals = collections.defaultdict(list)
    for l in open(f'/home/claude/data/ppt_compact/{s}.jsonl'):
        r = json.loads(l); goals[r['game']].append(r)
    cases = []; tracked = {}
    for gid, L in goals.items():
        f = f'/home/claude/{d}/{gid}.json'
        if not os.path.exists(f): continue
        rec = json.load(open(f)); g = rec['pbp']; plays = {p['eventId']: p for p in g['plays']}
        segs = E.segments(g); ends = zone2.change_sets(g, rec['shifts'])
        for r in L:
            p = plays.get(r['ev'])
            if p is None: continue
            per = p['periodDescriptor']['number']; tg = E.secs(p['timeInPeriod']); side = p['homeTeamDefendingSide']
            X = np.array([q if q else [np.nan, np.nan] for q in r['puck']], float).reshape(-1, 2)
            if len(X) < 20: continue
            gi = np.where((np.abs(X[:, 0]) >= 88) & (np.abs(X[:, 1]) <= 3.5))[0]
            if not len(gi): continue
            gi = gi[0]; zs = {}
            for back in range(0, 11):
                k = gi + 15 - 10 * back
                if k < 0 or k >= len(X) or np.isnan(X[k, 0]): continue
                x = X[k, 0]; zs[tg - back] = 1 if abs(x) <= 25 else (0 if (x < 0) == (side == 'left') else 2)
            tracked[(gid, per)] = {**tracked.get((gid, per), {}), **zs}
            for sg in segs.get(per, []):
                items = [(t - sg['t0'] - 1, z) for t, z in zs.items() if sg['t0'] < t <= sg['t0'] + sg['g'] and t < tg]
                if not items: continue
                ch = lambda side_: np.array([1 if (sg['t0'] + k + 1) in ends[per][side_] else 0 for k in range(sg['g'])], np.int8)
                cases.append(dict(season=s, game=gid, k0=sg.get('k0'), k1=sg.get('k1'), gap=(gid, per, sg['t0'], sg['g'], sg['typ'], sg['z0'], sg['z1'], ch(0), ch(1)), items=items))
    out[s] = dict(cases=cases, tracked=tracked); print(s, 'goals', sum(len(v) for v in goals.values()), 'cases', len(cases), 'tracked secs', sum(len(c['items']) for c in cases), flush=True)
pickle.dump(out, open('/home/claude/v3/ppt_cases.pkl', 'wb'))
