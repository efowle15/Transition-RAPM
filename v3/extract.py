"""Transition RAPM v3: per-second 5v5 rows with zone uncertainty handled by a hidden Markov model.
usage: python extract.py stats SEASON        -> v3/gapcounts_SEASON.pkl   (gap summaries for Baum-Welch)
       python extract.py rows SEASON          -> v3/rows_SEASON.npz       (needs v3/hmm_params.json)
Row kinds: 0 = exit (off team has the puck-zone = its own defensive zone; y = puck leaves the zone this second)
           1 = entry (puck in the neutral zone; y = puck enters the def team's defensive zone this second)
Every second of 5v5 live play becomes one or more rows, weighted by the HMM posterior that the puck was in that zone
(and, for y, that it crossed during that second). Seconds right next to a located event get weight ~1;
seconds deep inside long event-free gaps are spread across the zones they could have been in."""
import sys, os, json, glob, pickle, bisect, collections, numpy as np
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0, '/home/claude/v3')
from hmm import HMM
def secs(s): m, x = s.split(':'); return int(m) * 60 + int(x)
CACHE = lambda s: '/home/claude/deliver/full2526/raw' if s == '20252026' else f'/home/claude/data/raw/{s}'
TRUST = {'goalie-stopped-after-sog', 'puck-frozen', 'skater-puck-frozen', 'puck-in-netting', 'net-dislodged-defensive-skater',
         'net-dislodged-by-goaltender', 'goalie-puck-frozen-played-from-beyond-center'}
ANCHOR = {'faceoff', 'shot-on-goal', 'missed-shot', 'blocked-shot', 'goal', 'hit', 'giveaway', 'takeaway'}
STOPK = {'stoppage', 'period-end', 'game-end', 'penalty'}
MODE, SEASON = sys.argv[1], sys.argv[2]
HARD = os.environ.get('HARD') == '1'; NEW = os.environ.get('NEWHMM') == '1'
PPTON = os.environ.get('PPT') == '1'; FILT = os.environ.get('FILT') == '1'
SUF = '_hard' if HARD else (('_v8' if os.environ.get('RECAL') == '1' else '_v6') if (NEW and FILT) else ('_v5' if (NEW and PPTON) else ('_v4' if NEW else '')))
H2 = None
PPT = None
if PPTON:
    import pickle
    PPT = pickle.load(open('/home/claude/v3/ppt_cases.pkl', 'rb')).get(SEASON, {}).get('tracked', {})
if NEW:
    from hmm2 import HMM2
    import zone2
    H2 = HMM2(json.load(open(f'/home/claude/v3/hmm2_params_{SEASON}.json' if SEASON in ('20212022', '20222023', '20232024') else '/home/claude/v3/hmm2_params_20252026.json')))

def zone_of(p, home, away):
    d = p.get('details', {})
    if 'xCoord' not in d or 'homeTeamDefendingSide' not in p: return None
    x = d['xCoord']
    if abs(x) <= 25: return 1
    return 0 if (x < 0) == (p['homeTeamDefendingSide'] == 'left') else 2   # 0 = home D zone, 2 = away D zone

def nearblue(p):
    d = p.get('details', {}); return int('xCoord' in d and abs(abs(d['xCoord']) - 25) <= 5)

def segments(g):
    """Yield per period: (period, list of segments). segment = dict(t0, z0, g, typ, z1, run0, fo) where run0 = time the start
    zone's run began and fo = (t_fo, fo_zone, fo_winner_is_home, post_icing)."""
    home, away = g['homeTeam']['id'], g['awayTeam']['id']
    plays = sorted(g['plays'], key=lambda p: p['sortOrder']); out = collections.defaultdict(list)
    byper = collections.defaultdict(list)
    for p in plays:
        if p['periodDescriptor'].get('periodType') == 'SO': break
        byper[p['periodDescriptor']['number']].append(p)
    for per, pl in byper.items():
        # group into seconds
        sec = collections.OrderedDict()
        for p in pl: sec.setdefault(secs(p['timeInPeriod']), []).append(p)
        live = False; last = None; last_k = None; run0 = None; fo = None; last_stop_reason = None; segs = []
        ts = list(sec)
        for i, t in enumerate(ts):
            evs = sec[t]
            for j, p in enumerate(evs):
                k = p['typeDescKey']
                if k == 'faceoff':
                    z = zone_of(p, home, away)
                    if z is None: continue
                    live = True; last = (t, z); last_k = ('faceoff', nearblue(p)); run0 = t
                    win = p['details'].get('eventOwnerTeamId') == home
                    fo = (t, z, win, last_stop_reason == 'icing')
                    continue
                if not live:
                    if k == 'stoppage': last_stop_reason = p['details'].get('reason')
                    continue
                if k in ANCHOR:
                    z = zone_of(p, home, away)
                    if z is None: continue
                    t0, z0 = last
                    if t > t0: segs.append(dict(t0=t0, z0=z0, g=t - t0, typ='E', z1=z, run0=run0, fo=fo, k0=last_k, k1=(k, nearblue(p))))
                    elif z != z0:   # zone change within the same second as the previous anchor: credit it to that second
                        if segs and segs[-1]['t0'] + segs[-1]['g'] == t0 and segs[-1]['typ'] == 'E':
                            segs[-1]['z1'] = z; segs[-1]['k1'] = (k, nearblue(p))
                        # (if no earlier segment ends here the change is only reflected in the zone going forward)
                    if z != z0: run0 = (t0 + t) / 2 if t > t0 else t
                    last = (t, z); last_k = (k, nearblue(p))
                    if k == 'goal':
                        live = False; last_stop_reason = 'goal'
                    continue
                if k in STOPK:
                    reason = p['details'].get('reason') if k == 'stoppage' else k
                    t0, z0 = last
                    if t > t0:
                        # find the next faceoff's zone
                        nz = None
                        rest = evs[j + 1:] + [q for t2 in ts[i + 1:] for q in sec[t2]]
                        for q in rest:
                            if q['typeDescKey'] == 'faceoff': nz = zone_of(q, home, away); break
                        if reason in TRUST and nz is not None: typ, z1 = 'T', nz
                        elif reason == 'offside': typ, z1 = 'T', 1
                        elif reason == 'icing': typ, z1 = 'T', z0
                        elif k == 'stoppage' and nz in (0, 2): typ, z1 = 'T', nz
                        else: typ, z1 = 'F', -1
                        segs.append(dict(t0=t0, z0=z0, g=t - t0, typ=typ, z1=z1, run0=run0, fo=fo, k0=last_k, k1=None))
                    live = False; last_stop_reason = reason
        out[per] = segs
    return out

def canon(s):
    """map a segment to (canonical key, mirror flag)."""
    z0, z1 = s['z0'], s['z1']; mir = False
    if z0 == 2: mir = True
    elif z0 == 1 and z1 == 2: mir = True
    f = (lambda z: 2 - z if z in (0, 2) else z) if mir else (lambda z: z)
    return (f(z0), (f(z1) if z1 != -1 else -1), s['g'], s['typ']), mir

def stats_game(f):
    try: rec = json.load(open(f))
    except Exception: return collections.Counter()
    c = collections.Counter()
    for per, segs in segments(rec['pbp']).items():
        if per > 3: continue
        for s in segs:
            key, _ = canon(s); c[key] += 1
    return c

H = None
RECORD = None   # set to a list to capture un-aggregated per-second rows (worked example)
POST = None     # set to a list to capture per-second zone posteriors
def rows_game(f):
    try: rec = json.load(open(f))
    except Exception: return None
    g, shd = rec['pbp'], rec['shifts']
    gid = int(g['id']); home, away = g['homeTeam']['id'], g['awayTeam']['id']
    ab = {0: g['homeTeam']['abbrev'], 2: g['awayTeam']['abbrev']}
    tm = {r['playerId']: r['teamId'] for r in g['rosterSpots']}; pos = {r['playerId']: r['positionCode'] for r in g['rosterSpots']}
    names = {r['playerId']: (f"{r['firstName']['default']} {r['lastName']['default']}", r['positionCode']) for r in g['rosterSpots']}
    sh = collections.defaultdict(list)
    for s in shd:
        if s.get('typeCode', 517) == 517 and s.get('startTime') and s.get('endTime') and s['playerId'] in tm:
            sh[s['period']].append((s['playerId'], secs(s['startTime']), secs(s['endTime'])))
    goals = {0: [], 2: []}
    for p in g['plays']:
        if p['typeDescKey'] == 'goal' and p['periodDescriptor'].get('periodType') != 'SO':
            side = 0 if p['details'].get('eventOwnerTeamId') == home else 2
            goals[side].append(p['periodDescriptor']['number'] * 10000 + secs(p['timeInPeriod']))
    for k in goals: goals[k].sort()
    AG = {}  # aggregated rows: key -> [weight, weight*y]
    SEGS = segments(g); POSTS = zone2.posteriors(g, shd, H2, SEGS, tracked={(pp, t): z for (gg, pp), d in PPT.items() if gg == int(g['id']) for t, z in d.items()} if PPT else None, filt=FILT) if NEW else None
    for per, segs in SEGS.items():
        if per > 3 or per not in sh: continue
        L = max(b for _, _, b in sh[per])
        on = [[] for _ in range(L + 2)]
        for pid, a, b in sh[per]:
            for t in range(a + 1, min(b, L) + 1): on[t].append((pid, a))
        for si, s in enumerate(segs):
            key, mir = canon(s)
            EXm = ENm = None
            if NEW:
                X = POSTS[per][si]
                if X is None: continue
                if isinstance(X, tuple): X, EXm, ENm = X
            elif HARD:   # ablation: old carry-forward rule (zone = last located event; crossing credited at the next event)
                X = np.zeros((s['g'], 3, 3)); X[:, s['z0'], s['z0']] = 1
                if s['typ'] == 'E' and s['z1'] != s['z0']: X[-1] = 0; X[-1, s['z0'], s['z1']] = 1
            else:
                X, _ = H.xi(*key)
                if mir: X = X[:, ::-1, ::-1]
            fo_t, fo_z, fo_home_win, post_ic = s['fo']
            for k in range(s['g']):
                t = s['t0'] + k + 1
                if t > L: break
                cur = on[t]
                sk = {0: [], 2: []}; gk = {0: 0, 2: 0}
                for pid, a in cur:
                    side = 0 if tm[pid] == home else 2
                    if pos[pid] == 'G': gk[side] += 1
                    else: sk[side].append((pid, t - a))
                if not (len(sk[0]) == 5 and len(sk[2]) == 5 and gk[0] == 1 and gk[2] == 1): continue
                xi = X[k]
                if POST is not None: POST.append((per, t, s['t0'], s['z0'], s['typ'], s['g'], s['z1'], *np.round(xi.sum(axis=1), 5), *np.round(xi.sum(axis=0), 5)))
                sc_home = bisect.bisect_left(goals[0], per * 10000 + t) - bisect.bisect_left(goals[2], per * 10000 + t)
                since_fo = t - fo_t
                fo_bin = 0 if since_fo <= 3 else 1 if since_fo <= 10 else 2 if since_fo <= 30 else 3 if since_fo <= 60 else 4
                recent = since_fo <= 10
                dur = t - s['run0']
                def add(kind, offs, y, w, zstate):
                    if w < 0.003: return
                    dfs = 2 - offs
                    db = (0 if dur <= 2 else 1 if dur <= 5 else 2 if dur <= 10 else 3 if dur <= 20 else 4) if zstate == s['z0'] else 5
                    flags = 0
                    if recent:
                        if fo_z == offs: flags |= 1                         # last draw in off team's own D zone
                        if fo_z == dfs: flags |= 2                          # last draw in off team's O zone
                        if (fo_home_win and offs == 0) or (not fo_home_win and offs == 2): flags |= 4   # off team won it
                        if post_ic and fo_z == offs: flags |= 8             # off team iced it before the draw
                        if post_ic and fo_z == dfs: flags |= 16             # def team iced it before the draw
                    so = sk[offs]; sd = sk[dfs]
                    fo_ = min(int(sum(e for _, e in so) / 100), 4); fd_ = min(int(sum(e for _, e in sd) / 100), 4)   # avg elapsed shift, 20-s bins (0-20 ... 80+)
                    key = (kind, offs, per, sc_home if offs == 0 else -sc_home, db, fo_bin, flags, fo_, fd_,
                           *sorted(p for p, _ in so), *sorted(p for p, _ in sd))
                    if RECORD is not None: RECORD.append((per, t, kind, offs, y, round(w, 6), sc_home if offs == 0 else -sc_home, db, fo_bin, flags, fo_, fd_, *key[9:]))
                    a = AG.get(key)
                    if a is None: AG[key] = [w, w * y]
                    else: a[0] += w; a[1] += w * y
                if EXm is not None:                         # only crossings that hold for 2+ s (and follow 2+ s on the other side)
                    for a, team, j in ((0, 0, 0), (2, 2, 1)):
                        tot = xi[a].sum()
                        if tot < 0.003: continue
                        y1 = min(EXm[k, j], tot); add(0, team, 1, y1, a); add(0, team, 0, tot - y1, a)
                    for team, Zj, Zs in ((0, 1, 2), (2, 0, 0)):    # home attacks the away D zone (state 2), away attacks state 0
                        expo = xi[1].sum() + xi[2 - Zs, Zs]
                        if expo < 0.003: continue
                        y1 = min(ENm[k, Zj], expo); add(1, team, 1, y1, 1); add(1, team, 0, expo - y1, 1)
                else:
                  for a, team in ((0, 0), (2, 2)):          # puck in team's own D zone -> exit rows for that team
                    tot = xi[a].sum()
                    if tot < 0.003: continue
                    add(0, team, 1, tot - xi[a, a], a); add(0, team, 0, xi[a, a], a)
                    o = 2 - a                               # direct end-to-end: also an entry for the exiting team
                    add(1, team, 1, xi[a, o], a); add(1, 2 - team, 0, xi[a, o], a)
                  tot = xi[1].sum()
                  if tot >= 0.003:
                    add(1, 0, 1, xi[1, 2], 1); add(1, 0, 0, tot - xi[1, 2], 1)
                    add(1, 2, 1, xi[1, 0], 1); add(1, 2, 0, tot - xi[1, 0], 1)
    if not AG: return None
    K = np.array(list(AG.keys()), dtype=np.int64); V = np.array(list(AG.values()), dtype=np.float64)
    A = K[:, :9].astype(np.int8); P = K[:, 9:].astype(np.int32)
    return gid, ab, g['venue']['default'] if 'venue' in g else '?', g['gameDate'], A, V.astype(np.float32), P, names

if __name__ == '__main__':
    fs = sorted(glob.glob(CACHE(SEASON) + '/*.json'))
    if MODE == 'stats':
        c = collections.Counter()
        with ProcessPoolExecutor(2) as ex:
            for r in ex.map(stats_game, fs, chunksize=20): c.update(r)
        pickle.dump(c, open(f'/home/claude/v3/gapcounts_{SEASON}.pkl', 'wb')); print('keys', len(c), 'gaps', sum(c.values()))
    else:
        prm = json.load(open(os.environ.get('HMM_PARAMS', '/home/claude/v3/hmm_params.json')))
        def init():
            global H; H = HMM(**prm)
        H = HMM(**prm)
        out = []; meta = {'games': {}, 'names': {}}
        with ProcessPoolExecutor(2, initializer=init) as ex:
            for r in ex.map(rows_game, fs, chunksize=10):
                if r is None: continue
                gid, ab, venue, date, A, F, P, names = r
                out.append((gid, A, F, P)); meta['games'][gid] = dict(home=ab[0], away=ab[2], venue=venue, date=date)
                meta['names'].update({str(k): v for k, v in names.items()})
        G = np.concatenate([np.full(len(o[1]), o[0], dtype=np.int64) for o in out])
        A = np.vstack([o[1] for o in out]); V = np.vstack([o[2] for o in out]); P = np.vstack([o[3] for o in out])
        np.savez_compressed(f'/home/claude/v3/rows_{SEASON}{SUF}.npz', G=G, A=A, V=V, P=P)
        json.dump(meta, open(f'/home/claude/v3/rows_{SEASON}{SUF}_meta.json', 'w'))
        # A columns: kind, offside(0 home/2 away), period, score_off, dur_bin, fo_bin, flags, fatigue_off_bin, fatigue_def_bin
        for kd in (0, 1):
            k = A[:, 0] == kd
            print(SEASON, 'exit' if kd == 0 else 'entry', 'rows', k.sum(), 'weighted secs', round(V[k, 0].sum()), 'events', round(V[k, 1].sum()), flush=True)
