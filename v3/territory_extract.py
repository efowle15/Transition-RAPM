"""Stint-level territory data (Evolving-Hockey-style rows) with HMM zone occupancy.
A stint = consecutive 5v5 live seconds with the same 10 skaters. For each stint, two rows (one per team on offense):
  target = seconds the puck spent in that team's offensive zone (HMM-expected), exposure = stint seconds.
Start context: 'FO_O/FO_N/FO_D' if the stint began right after a faceoff in that zone (relative to the offense team),
otherwise 'OTF_O/OTF_N/OTF_D' by the most likely puck zone when the stint began (on-the-fly change).
usage: python territory_extract.py SEASON -> v3/terr_SEASON.npz"""
import sys, json, glob, collections, numpy as np
SEASON = sys.argv[1]; sys.argv = ['x', 'rows', SEASON]; sys.path.insert(0, '/home/claude/v3')
import extract as E
from hmm import HMM
from concurrent.futures import ProcessPoolExecutor
H = HMM(**json.load(open('/home/claude/v3/hmm_params_20232024.json' if SEASON == '20232024' else '/home/claude/v3/hmm_params.json')))
import os; NEW = os.environ.get('NEWHMM') == '1'; PPTON = os.environ.get('PPT') == '1'; FILT = os.environ.get('FILT') == '1'; SUF = (('_v8' if os.environ.get('RECAL') == '1' else '_v6') if FILT else ('_v5' if PPTON else '_v4')) if NEW else ''
PPT = None
if PPTON:
    import pickle
    PPT = pickle.load(open('/home/claude/v3/ppt_cases.pkl', 'rb')).get(SEASON, {}).get('tracked', {})
if NEW:
    from hmm2 import HMM2
    import zone2
    H2 = HMM2(json.load(open(f'/home/claude/v3/hmm2_params_{SEASON}.json' if SEASON in ('20212022', '20222023', '20232024') else '/home/claude/v3/hmm2_params_20252026.json')))

def game(f):
    try: rec = json.load(open(f))
    except Exception: return None
    g, shd = rec['pbp'], rec['shifts']; gid = int(g['id']); home = g['homeTeam']['id']
    tm = {r['playerId']: r['teamId'] for r in g['rosterSpots']}; pos = {r['playerId']: r['positionCode'] for r in g['rosterSpots']}
    sh = collections.defaultdict(list)
    for s in shd:
        if s.get('typeCode', 517) == 517 and s.get('startTime') and s.get('endTime') and s['playerId'] in tm:
            sh[s['period']].append((s['playerId'], E.secs(s['startTime']), E.secs(s['endTime'])))
    goals = []
    for p in g['plays']:
        if p['typeDescKey'] == 'goal' and p['periodDescriptor'].get('periodType') != 'SO':
            goals.append((p['periodDescriptor']['number'], E.secs(p['timeInPeriod']), p['details'].get('eventOwnerTeamId') == home))
    out = []; SEGS = E.segments(g); POSTS = zone2.posteriors(g, shd, H2, SEGS, tracked={(pp, t): z for (gg, pp), d in PPT.items() if gg == int(g['id']) for t, z in d.items()} if PPT else None) if NEW else None
    for per, segs in SEGS.items():
        if per > 3 or per not in sh: continue
        L = max(b for _, _, b in sh[per]); on = [[] for _ in range(L + 2)]
        for pid, a, b in sh[per]:
            for t in range(a + 1, min(b, L) + 1): on[t].append((pid, a))
        pz = np.full((L + 2, 3), np.nan); fo_at = {}
        for si, s in enumerate(segs):
            if NEW:
                X = POSTS[per][si]
                if X is None: continue
                if isinstance(X, tuple): X = X[0]
            else:
                key, mir = E.canon(s); X, _ = H.xi(*key)
                if mir: X = X[:, ::-1, ::-1]
            fo_at[s['fo'][0]] = s['fo'][1]
            if s['t0'] == s['fo'][0] and s['t0'] <= L: pz[s['t0']] = np.eye(3)[s['fo'][1]]
            for k in range(s['g']):
                t = s['t0'] + k + 1
                if t <= L: pz[t] = X[k].sum(axis=0)
        cur = None
        def close():
            if cur is None or cur['n'] == 0: return
            hs, as_ = cur['hs'], cur['as']; per_, t0 = per, cur['t0']
            sc = sum(1 if h else -1 for gp, gt, h in goals if (gp, gt) < (per_, t0))
            st = cur['start']
            for offhome in (1, 0):
                rel = {0: 'D', 1: 'N', 2: 'O'} if offhome else {0: 'O', 1: 'N', 2: 'D'}
                stc = f"{st[0]}_{rel[st[1]]}" if st else 'OTF_N'
                oz = cur['z'][2] if offhome else cur['z'][0]
                out.append((gid, per_, offhome, sc if offhome else -sc, ['FO_O', 'FO_N', 'FO_D', 'OTF_O', 'OTF_N', 'OTF_D'].index(stc),
                            cur['n'], oz, cur['z'][1], cur['fat_o' if offhome else 'fat_a'], cur['fat_a' if offhome else 'fat_o'],
                            *(hs if offhome else as_), *(as_ if offhome else hs)))
        for t in range(1, L + 1):
            sk = {True: [], False: []}; gk = {True: 0, False: 0}
            for pid, a in on[t]:
                h = tm[pid] == home
                if pos[pid] == 'G': gk[h] += 1
                else: sk[h].append((pid, a))
            ok = len(sk[True]) == 5 and len(sk[False]) == 5 and gk[True] == 1 and gk[False] == 1 and not np.isnan(pz[t, 0])
            key = (tuple(sorted(p for p, _ in sk[True])), tuple(sorted(p for p, _ in sk[False]))) if ok else None
            if cur is not None and (key is None or key != cur['key']): close(); cur = None
            if key is None: continue
            if cur is None:
                if (t - 1) in fo_at: start = ('FO', fo_at[t - 1])
                else:
                    prev = pz[t - 1] if not np.isnan(pz[t - 1, 0]) else pz[t]
                    start = ('OTF', int(np.argmax(prev)))
                fat_h = min(int(np.mean([t - a for _, a in sk[True]]) // 20), 4); fat_a = min(int(np.mean([t - a for _, a in sk[False]]) // 20), 4)
                cur = dict(key=key, t0=t, n=0, z=np.zeros(3), start=start, hs=sorted(p for p, _ in sk[True]), **{'as': sorted(p for p, _ in sk[False])},
                           fat_o=fat_h, fat_a=fat_a)
            cur['n'] += 1; cur['z'] += pz[t]
        close()
    if not out: return None
    return gid, np.array(out, dtype=np.float64)

if __name__ == '__main__':
    fs = sorted(glob.glob(E.CACHE(SEASON) + '/*.json')); parts = []
    with ProcessPoolExecutor(2) as ex:
        for r in ex.map(game, fs, chunksize=10):
            if r is not None: parts.append(r[1])
    A = np.vstack(parts)
    # columns: gid, period, offhome, score_off, start_code, secs, oz_secs, nz_secs, fat_off, fat_def, 5 off pids, 5 def pids
    np.savez_compressed(f'/home/claude/v3/terr_{SEASON}{SUF}.npz', A=A)
    print(SEASON, 'stint-rows', len(A), 'secs', A[:, 5].sum() / 2, 'OZ share', round(A[:, 6].sum() / A[:, 5].sum(), 3), 'NZ', round(A[:, 7].sum() / A[:, 5].sum(), 3),
          'mean stint', round(A[:, 5].mean(), 1))
