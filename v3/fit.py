"""Ridge logistic fit for transition RAPM v3 (fractional targets from the HMM, aggregated rows).
Every term is categorical, so the linear predictor is a sum of gathered coefficients (no design matrix in memory).
Blocks (penalty multiplier): intercept (0), context controls (0.001), coach off/def (1/9), venue (1/4), players off/def (1)."""
import json, collections, numpy as np, pandas as pd
from scipy.optimize import minimize
V3 = '/home/claude/v3'
import os; SUF = '_hard' if os.environ.get('HARD') == '1' else ((('_v8' if os.environ.get('RECAL') == '1' else '_v6') if os.environ.get('FILT') == '1' else ('_v5' if os.environ.get('PPT') == '1' else '_v4')) if os.environ.get('NEWHMM') == '1' else '')
CO = pd.read_csv('/home/claude/data/coaches/coaches_by_game_2021-2027.csv')
COACH = {}
for r in CO.itertuples():
    COACH[(int(r.game_id), r.home_team)] = r.home_coach; COACH[(int(r.game_id), r.away_team)] = r.away_coach

def team_game_numbers(meta):
    tg = collections.defaultdict(list)
    for gid, m in meta['games'].items():
        for t in (m['home'], m['away']): tg[t].append((m['date'], int(gid)))
    return {(t, gid): i + 1 for t, l in tg.items() for i, (d, gid) in enumerate(sorted(l))}

STRS = []; _SI = {}
def STR(x):
    if x not in _SI: _SI[x] = len(STRS); STRS.append(x)
    return _SI[x]

def load(seasons, decay, kind, parity=None):
    """seasons: list; decay: dict season->weight; kind 0 exit / 1 entry; parity: None or 1/0 (off team's game number odd/even)."""
    parts = []; names = {}; seas = []
    for s in seasons:
        d = np.load(f'{V3}/rows_{s}{SUF}.npz'); meta = json.load(open(f'{V3}/rows_{s}{SUF}_meta.json'))
        A, V, P, G = d['A'], d['V'], d['P'], d['G']
        k = A[:, 0] == kind; A, V, P, G = A[k], V[k], P[k], G[k]
        ug, gi = np.unique(G, return_inverse=True)
        home = np.array([meta['games'][str(g)]['home'] for g in ug]); away = np.array([meta['games'][str(g)]['away'] for g in ug])
        venue = np.array([meta['games'][str(g)]['venue'] for g in ug])
        offhome = A[:, 1] == 0
        if parity is not None:
            num = team_game_numbers(meta)
            ph = np.array([num[(h, int(g))] % 2 == parity for g, h in zip(ug, home)]); pa = np.array([num[(a, int(g))] % 2 == parity for g, a in zip(ug, away)])
            kk = np.where(offhome, ph[gi], pa[gi])
            A, V, P, G, gi, offhome = A[kk], V[kk], P[kk], G[kk], gi[kk], offhome[kk]
        hc = np.array([STR(COACH.get((int(g), h), h + ' coach?')) for g, h in zip(ug, home)], np.int32)
        ac = np.array([STR(COACH.get((int(g), a), a + ' coach?')) for g, a in zip(ug, away)], np.int32)
        vc = np.array([STR(v) for v in venue], np.int32)
        co = np.where(offhome, hc[gi], ac[gi]); cd = np.where(offhome, ac[gi], hc[gi])
        parts.append(dict(A=A, V=V, P=P, G=G, co=co, cd=cd, venue=vc[gi], w=np.full(len(A), decay[s], np.float32),
                          sidx=np.full(len(A), seasons.index(s), np.int8)))
        names.update({int(k): v for k, v in meta['names'].items()})
    D = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    D['names'] = names; D['strings'] = np.array(STRS)
    return D

def build(D):
    A = D['A'].astype(np.int64); n = len(A)
    per, sc = A[:, 2], np.clip(A[:, 3], -3, 3)
    cols = []; blocks = []; off = 0
    def add(idx, size, name, pen, labels=None):
        nonlocal off
        cols.append((idx + off).astype(np.int32)); blocks.append((name, off, size, pen, labels)); off += size
    add(np.zeros(n, np.int64), 1, 'intercept', 0.0)
    add((per - 1) * 7 + sc + 3, 21, 'period_x_score', 1e-3, [f'P{p} score {s:+d}' for p in (1, 2, 3) for s in range(-3, 4)])
    add((A[:, 1] == 0).astype(np.int64), 2, 'home', 1e-3, ['away', 'home'])
    add(A[:, 4], 6, 'zone_duration', 1e-3, ['0-2s', '3-5s', '6-10s', '11-20s', '21s+', 'hidden-state'])
    add(A[:, 5], 5, 'since_faceoff', 1e-3, ['0-3s', '4-10s', '11-30s', '31-60s', '61s+'])
    add(A[:, 6], 32, 'faceoff_flags', 1e-3, [f'flags{i}' for i in range(32)])
    add(A[:, 7], 5, 'fatigue_off', 1e-3, ['0-20', '20-40', '40-60', '60-80', '80+'])
    add(A[:, 8], 5, 'fatigue_def', 1e-3, ['0-20', '20-40', '40-60', '60-80', '80+'])
    coaches, ci = np.unique(np.concatenate([D['co'], D['cd']]), return_inverse=True); nc = len(coaches); coaches = D['strings'][coaches]
    add(ci[:n], nc, 'coach_off', 1 / 9, coaches); add(ci[n:], nc, 'coach_def', 1 / 9, coaches)
    venues, vi = np.unique(D['venue'], return_inverse=True); add(vi, len(venues), 'venue', 1 / 4, D['strings'][venues])
    keys, pi = np.unique(D['P'], return_inverse=True); pi = pi.reshape(D['P'].shape); NP = len(keys)
    o0 = off
    for j in range(5): cols.append((pi[:, j] + o0).astype(np.int32))
    for j in range(5, 10): cols.append((pi[:, j] + o0 + NP).astype(np.int32))
    blocks.append(('player_off', o0, NP, 1.0, keys)); blocks.append(('player_def', o0 + NP, NP, 1.0, keys)); off += 2 * NP
    I = np.stack(cols, 1); del cols
    pen = np.zeros(off)
    for name, o, size, p, _ in blocks: pen[o:o + size] = p
    W = (D['V'][:, 0] * D['w']).astype(np.float64); Y = (D['V'][:, 1] / np.maximum(D['V'][:, 0], 1e-9)).astype(np.float64)
    return I, W, Y, pen, blocks

def fit(I, W, Y, pen, lam, x0=None, maxiter=3000, verbose=False):
    nb = len(pen); ncol = I.shape[1]
    def f(b):
        eta = np.zeros(len(W))
        for j in range(ncol): eta += b[I[:, j]]
        p = 1 / (1 + np.exp(-eta))
        loss = np.sum(W * (np.logaddexp(0, eta) - Y * eta)) + 0.5 * lam * np.sum(pen * b * b)
        r = W * (p - Y); g = lam * pen * b
        for j in range(ncol): g += np.bincount(I[:, j], weights=r, minlength=nb)
        return loss, g
    b0 = np.zeros(nb) if x0 is None else x0.copy()
    if x0 is None:
        p0 = np.sum(W * Y) / np.sum(W); b0[0] = np.log(p0 / (1 - p0))
    res = minimize(f, b0, jac=True, method='L-BFGS-B', options=dict(maxiter=maxiter, maxcor=20, gtol=1e-6, ftol=1e-12))
    if verbose: print('L-BFGS', res.nit, 'iters', res.message, flush=True)
    return res.x

def heldout_deviance(I, W, Y, b):
    eta = np.zeros(len(W))
    for j in range(I.shape[1]): eta += b[I[:, j]]
    return 2 * np.sum(W * (np.logaddexp(0, eta) - Y * eta)) / np.sum(W)

def ratings(D, I, W, Y, b, blocks):
    """Player table: centered (exposure-weighted within F and within D) logit effects + exposure seconds."""
    bl = {x[0]: x for x in blocks}; _, o, NP, _, keys = bl['player_off']; _, o2, _, _, _ = bl['player_def']
    pi_off = I[:, -10:-5] - o; pi_def = I[:, -5:] - o2
    so = sum(np.bincount(pi_off[:, j], weights=W, minlength=NP) for j in range(5))
    sd = sum(np.bincount(pi_def[:, j], weights=W, minlength=NP) for j in range(5))
    raw = D['V'][:, 0].astype(np.float64)
    so_raw = sum(np.bincount(pi_off[:, j], weights=raw, minlength=NP) for j in range(5))
    sd_raw = sum(np.bincount(pi_def[:, j], weights=raw, minlength=NP) for j in range(5))
    names = D['names']; pos = np.array([names.get(int(k), ('?', '?'))[1] for k in keys]); isD = pos == 'D'
    eo = b[o:o + NP].copy(); ed = b[o2:o2 + NP].copy()
    for m in (isD, ~isD):
        eo[m] -= np.average(eo[m], weights=so[m] + 1e-9); ed[m] -= np.average(ed[m], weights=sd[m] + 1e-9)
    return pd.DataFrame({'player_id': keys, 'name': [names.get(int(k), ('?', '?'))[0] for k in keys], 'pos': pos,
                         'grp': np.where(isD, 'D', 'F'), 'off_secs_w': so, 'def_secs_w': sd, 'off_secs': so_raw, 'def_secs': sd_raw,
                         'off_logit': eo, 'def_logit': ed})

def block_table(b, blocks, names_wanted):
    out = []
    for name, o, size, p, labels in blocks:
        if name in names_wanted:
            for i in range(size): out.append((name, labels[i] if labels is not None else i, b[o + i]))
    return pd.DataFrame(out, columns=['block', 'level', 'logit'])

def fit_glm(I, W, Y, pen, lam, family, x0=None, maxiter=3000, verbose=False):
    """family 'poisson': W = exposure seconds, Y = events per second, log link (coef = log rate ratio).
       family 'linear' : W = exposure seconds, Y = target (e.g. events per 60 of zone time), identity link."""
    nb = len(pen); ncol = I.shape[1]
    def f(b):
        eta = np.zeros(len(W))
        for j in range(ncol): eta += b[I[:, j]]
        if family == 'poisson':
            mu = np.exp(eta); loss = np.sum(W * (mu - Y * eta)); r = W * (mu - Y)
        else:
            d = eta - Y; loss = 0.5 * np.sum(W * d * d); r = W * d
        loss += 0.5 * lam * np.sum(pen * b * b); g = lam * pen * b
        for j in range(ncol): g += np.bincount(I[:, j], weights=r, minlength=nb)
        return loss, g
    b0 = np.zeros(nb) if x0 is None else x0.copy()
    if x0 is None:
        m = np.sum(W * Y) / np.sum(W); b0[0] = np.log(m) if family == 'poisson' else m
    res = minimize(f, b0, jac=True, method='L-BFGS-B', options=dict(maxiter=maxiter, maxcor=20, gtol=1e-7, ftol=1e-13))
    if verbose: print('L-BFGS', res.nit, 'iters', res.message, flush=True)
    return res.x

def heldout_glm(I, W, Y, b, family):
    eta = np.zeros(len(W))
    for j in range(I.shape[1]): eta += b[I[:, j]]
    if family == 'poisson': return 2 * np.sum(W * (np.exp(eta) - Y * eta - np.where(Y > 0, Y * np.log(np.maximum(Y, 1e-300)) - Y, 0))) / np.sum(W)
    return np.sum(W * (eta - Y) ** 2) / np.sum(W)
