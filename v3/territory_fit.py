"""Native per-60 territory RAPM (Evolving-Hockey-style weighted linear ridge on stints).
Target: O-zone minutes per 60 minutes of 5v5 (HMM-expected puck time in the offense team's O zone), weight = stint seconds.
Player offense coef = O-zone minutes per 60 his team gains with him on; defense coef = O-zone minutes per 60 the opponent gains.
usage: python territory_fit.py cv LAMBDAS | python territory_fit.py pooled LAMBDA | python territory_fit.py oe LAMBDA"""
import sys, json, numpy as np, pandas as pd
sys.path.insert(0, '/home/claude/v3'); from fit import fit_glm, heldout_glm, COACH
V3 = '/home/claude/v3'; O = '/home/claude/out/v3'
import os; SUF = ((('_v8' if os.environ.get('RECAL') == '1' else '_v6') if os.environ.get('FILT') == '1' else ('_v5' if os.environ.get('PPT') == '1' else '_v4')) if os.environ.get('NEWHMM') == '1' else '')
DEC = {'20232024': 0.125, '20242025': 0.25, '20252026': 0.5, '20262027': 1.0}

def load(seasons, decay, parity=None):
    parts = []
    for s in seasons:
        A = np.load(f'{V3}/terr_{s}{SUF}.npz')['A']; meta = json.load(open(f'{V3}/rows_{s}{SUF}_meta.json'))
        G = A[:, 0].astype(np.int64); offhome = A[:, 2] == 1
        hm = np.array([meta['games'].get(str(g), {}).get('home', '?') for g in G]); aw = np.array([meta['games'].get(str(g), {}).get('away', '?') for g in G])
        ven = np.array([meta['games'].get(str(g), {}).get('venue', '?') for g in G])
        off_t = np.where(offhome, hm, aw); def_t = np.where(offhome, aw, hm)
        if parity is not None:
            from fit import team_game_numbers
            num = team_game_numbers(meta); k = np.array([num.get((t, int(g)), 0) % 2 == parity for t, g in zip(off_t, G)])
            A, G, offhome, off_t, def_t, ven = A[k], G[k], offhome[k], off_t[k], def_t[k], ven[k]
        co = np.array([COACH.get((int(g), t), t + ' coach?') for g, t in zip(G, off_t)]); cd = np.array([COACH.get((int(g), t), t + ' coach?') for g, t in zip(G, def_t)])
        parts.append(dict(A=A, co=co, cd=cd, ven=ven, w=np.full(len(A), decay[s])))
    return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}

def build(D):
    A = D['A']; n = len(A); per = A[:, 1].astype(int); sc = np.clip(A[:, 3], -3, 3).astype(int)
    cols, blocks, off = [], [], 0
    def add(idx, size, name, pen, labels=None):
        nonlocal off
        cols.append((np.asarray(idx) + off).astype(np.int32)); blocks.append((name, off, size, pen, labels)); off += size
    add(np.zeros(n, int), 1, 'intercept', 0)
    add((per - 1) * 7 + sc + 3, 21, 'period_x_score', 1e-3); add(A[:, 2].astype(int), 2, 'home', 1e-3)
    add(A[:, 4].astype(int), 6, 'start', 1e-3, ['FO_O', 'FO_N', 'FO_D', 'OTF_O', 'OTF_N', 'OTF_D'])
    add(A[:, 8].astype(int), 5, 'fatigue_off', 1e-3); add(A[:, 9].astype(int), 5, 'fatigue_def', 1e-3)
    co, ci = np.unique(np.concatenate([D['co'], D['cd']]), return_inverse=True)
    add(ci[:n], len(co), 'coach_off', 1 / 9, co); add(ci[n:], len(co), 'coach_def', 1 / 9, co)
    ve, vi = np.unique(D['ven'], return_inverse=True); add(vi, len(ve), 'venue', 1 / 4, ve)
    P = A[:, 10:20].astype(np.int64); keys, pi = np.unique(P, return_inverse=True); pi = pi.reshape(P.shape); NP = len(keys)
    for j in range(5): cols.append((pi[:, j] + off).astype(np.int32))
    for j in range(5, 10): cols.append((pi[:, j] + off + NP).astype(np.int32))
    blocks += [('player_off', off, NP, 1.0, keys), ('player_def', off + NP, NP, 1.0, keys)]; off += 2 * NP
    pen = np.zeros(off)
    for name, o, size, p, _ in blocks: pen[o:o + size] = p
    W = A[:, 5] * D['w']; Y = 60 * A[:, 6] / A[:, 5]
    return np.stack(cols, 1), W, Y, pen, blocks

def ratings(D, I, W, b, blocks):
    bl = {x[0]: x for x in blocks}; _, o, NP, _, keys = bl['player_off']; o2 = bl['player_def'][1]
    raw = D['A'][:, 5]
    so = sum(np.bincount(I[:, -10 + j] - o, weights=raw, minlength=NP) for j in range(5))
    sw = sum(np.bincount(I[:, -10 + j] - o, weights=W, minlength=NP) for j in range(5))
    names = {}
    for s in ['20212022', '20222023'] + list(DEC):
        fn = f'{V3}/rows_{s}{SUF}_meta.json'
        if not os.path.exists(fn): fn = f'{V3}/rows_{s}_v4_meta.json'
        names.update({int(k): v for k, v in json.load(open(fn))['names'].items()})
    pos = np.array([names.get(int(k), ('?', '?'))[1] for k in keys]); isD = pos == 'D'
    eo, ed = b[o:o + NP].copy(), b[o2:o2 + NP].copy()
    for m in (isD, ~isD):
        eo[m] -= np.average(eo[m], weights=sw[m] + 1e-9); ed[m] -= np.average(ed[m], weights=sw[m] + 1e-9)
    return pd.DataFrame({'player_id': keys, 'name': [names.get(int(k), ('?', '?'))[0] for k in keys], 'grp': np.where(isD, 'D', 'F'),
                         'terr_secs': so, 'terr_secs_w': sw, 'oz_min60_for': eo, 'oz_min60_against': ed, 'oz_min60_net': eo - ed})

if __name__ == '__main__':
    mode = sys.argv[1]
    if mode == 'cv':
        D = load(['20252026'], {'20252026': 1.0}); I, W, Y, pen, blocks = build(D); fold = D['A'][:, 0].astype(np.int64) % 2
        for lam in [float(x) for x in sys.argv[2].split(',')]:
            dev = [heldout_glm(I[fold == f], W[fold == f], Y[fold == f], fit_glm(I[fold != f], W[fold != f], Y[fold != f], pen, lam, 'linear'), 'linear') for f in (0, 1)]
            print('lambda', lam, 'heldout MSE', np.mean(dev), flush=True)
    elif mode == 'pooled':
        lam = float(sys.argv[2]); S = list(DEC); D = load(S, DEC); I, W, Y, pen, blocks = build(D)
        b = fit_glm(I, W, Y, pen, lam, 'linear', verbose=True); R = ratings(D, I, W, b, blocks); R.to_csv(f'{O}/territory_rapm_pooled.csv', index=False)
        ctx = [(n, (l[i] if l is not None else i), b[o + i]) for n, o, s, p, l in blocks if n in ('start', 'home', 'fatigue_off', 'fatigue_def') for i in range(s)]
        pd.DataFrame(ctx, columns=['block', 'level', 'coef']).to_csv(f'{O}/territory_context_pooled.csv', index=False); print('done pooled')
    elif mode == 'pooled3':
        lam = float(sys.argv[2]); D3 = {'20242025': 0.25, '20252026': 0.5, '20262027': 1.0}
        D = load(list(D3), D3); I, W, Y, pen, blocks = build(D)
        b = fit_glm(I, W, Y, pen, lam, 'linear', verbose=True); R = ratings(D, I, W, b, blocks); R.to_csv(f'{O}/territory_rapm_pooled3.csv', index=False); print('done pooled3')
    elif mode == 'w2326':
        lam = float(sys.argv[2]); D3 = {'20232024': 0.25, '20242025': 0.5, '20252026': 1.0}
        D = load(list(D3), D3); I, W, Y, pen, blocks = build(D)
        b = fit_glm(I, W, Y, pen, lam, 'linear', verbose=True); R = ratings(D, I, W, b, blocks); R.to_csv(f'{O}/territory_rapm_w2326.csv', index=False); print('done w2326')
    elif mode == 'season':
        s = sys.argv[3]; lam = float(sys.argv[2]); D = load([s], {s: 1.0}); I, W, Y, pen, blocks = build(D)
        b = fit_glm(I, W, Y, pen, lam, 'linear'); ratings(D, I, W, b, blocks).to_csv(f'{O}/territory_rapm_season_{s}.csv', index=False); print('done season', s, flush=True)
    elif mode == 'prior':
        tgt = sys.argv[3]; lam = float(sys.argv[2]); ALL = ['20212022', '20222023', '20232024', '20242025', '20252026', '20262027']
        i = ALL.index(tgt); pri = ALL[max(0, i - 3):i]; dec = {s: [1.0, 0.5, 0.25][len(pri) - 1 - j] for j, s in enumerate(pri)}
        D = load(pri, dec); I, W, Y, pen, blocks = build(D)
        b = fit_glm(I, W, Y, pen, lam, 'linear'); ratings(D, I, W, b, blocks).to_csv(f'{O}/territory_rapm_prior_{tgt}.csv', index=False); print('done prior', tgt, dec, flush=True)
    elif mode == 'oe':
        lam = float(sys.argv[2])
        for par, tag in ((1, 'odd'), (0, 'even')):
            D = load(['20252026'], {'20252026': 1.0}, parity=par); I, W, Y, pen, blocks = build(D)
            b = fit_glm(I, W, Y, pen, lam, 'linear'); ratings(D, I, W, b, blocks).to_csv(f'{O}/territory_rapm_oe{tag}.csv', index=False); print('done', tag, flush=True)
