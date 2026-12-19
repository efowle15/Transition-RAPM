"""Zone posteriors from the line-change HMM (tempered). posteriors(pbp, shifts, H2) -> {period: [xi array per segment]}"""
import collections, numpy as np
def _secs(x): m, y = x.split(':'); return int(m) * 60 + int(y)
def change_sets(g, shd):
    home = g['homeTeam']['id']; tm = {r['playerId']: r['teamId'] for r in g['rosterSpots']}; pos = {r['playerId']: r['positionCode'] for r in g['rosterSpots']}
    stops = collections.defaultdict(set)
    for p in g['plays']:
        if p['typeDescKey'] in ('stoppage', 'goal', 'penalty', 'period-end', 'faceoff') and p['periodDescriptor'].get('periodType') != 'SO':
            stops[p['periodDescriptor']['number']].add(_secs(p['timeInPeriod']))
    ends = collections.defaultdict(lambda: collections.defaultdict(set))
    for s in shd:
        if s.get('typeCode', 517) != 517 or not s.get('endTime') or s['playerId'] not in tm or pos.get(s['playerId']) == 'G': continue
        per = s['period']; te = _secs(s['endTime']); side = 0 if tm[s['playerId']] == home else 1
        if te not in stops[per] and (te - 1) not in stops[per] and (te + 1) not in stops[per]: ends[per][side].add(te)
    return ends
import os as _os, json as _json
RECAL = _os.environ.get('RECAL') == '1'
if RECAL:
    RC = _json.load(open('/home/claude/v3/recal.json')); RC_A = np.array(RC['a']); RC_J = np.array(RC['J']); RC_EX = np.array(RC['EX']); RC_EN = np.array(RC['EN'])
def posteriors(g, shd, H2, segs=None, tracked=None, filt=False):
    """tracked: optional {(period, second): zone} from goal-replay tracking; pins the zone at the end of that second."""
    ends = change_sets(g, shd); out = {}
    for per, L in segs.items():
        tup = []
        for s in L:
            ch = lambda side: np.array([1 if (s['t0'] + k + 1) in ends[per][side] else 0 for k in range(s['g'])], np.int8)
            tup.append((0, per, s['t0'], s['g'], s['typ'], s['z0'], s['z1'], ch(0), ch(1)))
        res = [None] * len(L); grp = collections.defaultdict(list)
        for i, x in enumerate(tup):
            if x[3] >= 1: grp[x[3]].append(i)
        for gl, idx in grp.items():
            masks = None
            if tracked:
                masks = np.ones((len(idx), gl, 3))
                for j, i in enumerate(idx):
                    t0 = tup[i][2]
                    for k in range(gl):
                        zz = tracked.get((per, t0 + k + 1))
                        if zz is not None: masks[j, k] = np.where(np.arange(3) == zz, 0.85, 0.075)   # soft pin: clock alignment is +/-1-2 s
            e0 = [H2.anchor_eps(L[i].get('k0')) for i in idx]; e1 = [H2.anchor_eps(L[i].get('k1')) for i in idx]
            if filt:
                from hmm2 import persistent_crossings
                X, EX, EN = persistent_crossings(H2, [tup[i] for i in idx], gl, masks=masks, eps0=e0, eps1=e1)
            else:
                X, _, _, _ = H2.fb([tup[i] for i in idx], gl, masks=masks, eps0=e0, eps1=e1); EX = EN = None
            if RECAL:      # shrink toward the league-average second by distance to the nearest event (fit on tracking)
                for j, i in enumerate(idx):
                    k = np.arange(gl); d = np.minimum(k + 1, gl - k - 1 if tup[i][4] == 'E' else 999)
                    a = np.array([1.0 if dd < 1 else RC_A[next(n for n, (lo, hi) in enumerate(RC['bins']) if lo <= dd <= hi)] for dd in d])
                    if masks is not None: a = np.where((masks[j] != 1).any(1), 1.0, a)     # tracked seconds: keep as is
                    X[j] = a[:, None, None] * X[j] + (1 - a)[:, None, None] * RC_J
                    if EX is not None: EX[j] = a[:, None] * EX[j] + (1 - a)[:, None] * RC_EX; EN[j] = a[:, None] * EN[j] + (1 - a)[:, None] * RC_EN
            for j, i in enumerate(idx): res[i] = (X[j], EX[j], EN[j]) if filt else X[j]
        out[per] = res
    return out
